"""Operators over an event table, the program executor and the step renderer.

A program is a list of steps {'op', 'stream', 'args'}. 'stream' tags the stream the step reads ('A', 'V' or None);
an argument '$i' (or '$i.start' / '$i.end') refers to the output of step i. execute() runs the steps, renders one
English sentence per step from the table, and returns (answer, trace, outputs). An override {i: {...}} breaks one step
for negatives: {'args': {...}} changes its arguments, {'out': v} replaces its output, {'shown': v} changes only what its
sentence states (the output passed on is unchanged). Steps after a broken one run faithfully on the broken value.

Validity checks raise Invalid(check): the item is discarded and the check is counted.
  absent       the requested occurrence does not exist
  gap          a competing event starts within 2 frame intervals (16 frames per clip) of the one used
  boundary     what is heard/seen changes within half that gap of the queried time
  unique       more than one class / event at the queried time
  empty        nothing labelled at the queried time
  unreliable   the label used is marked unreliable by the source
  link         the sound's source is unknown or ambiguous in the labels
  position     no stable left/centre/right position (near a third boundary, moving, or several blobs)
  open_world   a stream whose labels are not exhaustive was asked about absence
  count_range  count outside 0-5
"""
from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from . import vocab
from .answers import fmt_t
from .schema import OFFSCREEN, Event, Table, pos_bin

FRAMES = 16          # frames sampled per clip by the models we train
POS_MARGIN = 0.04    # centroid must be this far (fraction of width) from a third boundary
MAX_COUNT = 5
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', -1: 'last', -2: 'second-to-last'}


class Invalid(Exception):
    def __init__(self, check: str, detail: str = ''):
        super().__init__(f'{check} {detail}'.strip())
        self.check = check


def min_gap(tb: Table) -> float:
    return 2 * tb.duration / FRAMES


def timed(tb: Table, stream: str, cls: str = '*', src: str | None = None) -> list[Event]:
    evs = [e for e in tb.stream(stream) if e.start is not None and (cls == '*' or e.cls == cls)
           and (src is None or e.src == src)]
    return sorted(evs, key=lambda e: (e.start, e.id))


def active(tb: Table, stream: str, t: float) -> list[Event]:
    return [e for e in tb.stream(stream) if e.start is not None and e.start <= t < e.end]


def classes(tb: Table, stream: str) -> list[str]:
    return sorted({e.cls for e in tb.stream(stream)})


def _probes(tb: Table, t: float, window: str) -> list[float]:
    h = min_gap(tb) / 2
    xs = (t - h, t, t + h) if window == 'around' else (t, t + h)
    return [x for x in xs if 0 <= x < tb.duration] or [t]


# ------------------------------------------------------------------------------------------------ operators
def op_nth(tb: Table, stream: str, cls: str, k: int, src: str | None = None, strict: bool = True) -> Event:
    """The k-th occurrence (1-based; -1 = last) of class cls in a stream ('*' = any class; src filters by source).
    strict: the neighbouring occurrences must start at least 2 frame intervals away (off when order is not asked)."""
    evs = timed(tb, stream, cls, src)
    i = k - 1 if k > 0 else len(evs) + k
    if not evs or not 0 <= i < len(evs):
        raise Invalid('absent', f'{stream} {cls} k={k}')
    e = evs[i]
    if not e.reliable:
        raise Invalid('unreliable', e.id)
    for j in ((i - 1, i + 1) if strict else ()):
        if 0 <= j < len(evs) and abs(evs[j].start - e.start) < min_gap(tb):
            raise Invalid('gap', f'{e.id} vs {evs[j].id}')
    return e


def op_what_at(tb: Table, stream: str, t: float, window: str = 'around') -> str:
    """The single class heard/seen at time t (stable over the probe window)."""
    sets = [frozenset(e.cls for e in active(tb, stream, x)) for x in _probes(tb, t, window)]
    if any(s != sets[0] for s in sets):
        raise Invalid('boundary', f'{stream} t={t}')
    if not sets[0]:
        raise Invalid('empty', f'{stream} t={t}')
    if len(sets[0]) > 1:
        raise Invalid('unique', f'{stream} t={t} {sorted(sets[0])}')
    if any(not e.reliable for e in active(tb, stream, t)):
        raise Invalid('unreliable', f'{stream} t={t}')
    return next(iter(sets[0]))


def op_event_at(tb: Table, stream: str, t: float, window: str = 'around') -> Event:
    """The single event heard/seen at time t (stable over the probe window)."""
    sets = [frozenset(e.id for e in active(tb, stream, x)) for x in _probes(tb, t, window)]
    if any(s != sets[0] for s in sets):
        raise Invalid('boundary', f'{stream} t={t}')
    if not sets[0]:
        raise Invalid('empty', f'{stream} t={t}')
    if len(sets[0]) > 1:
        raise Invalid('unique', f'{stream} t={t}')
    e = tb.get(next(iter(sets[0])))
    if not e.reliable:
        raise Invalid('unreliable', e.id)
    return e


def op_source_of(tb: Table, ev: Event) -> Event | str:
    """The visible source of a sound, or OFFSCREEN."""
    if ev.src is None:
        raise Invalid('link', ev.id)
    return OFFSCREEN if ev.src == OFFSCREEN else tb.get(ev.src)


def op_is_visible(tb: Table, src: Event | str) -> str:
    return 'no' if src == OFFSCREEN else 'yes'


def op_position(tb: Table, ent: Event | str, t: float | None = None) -> str:
    """left / centre / right of a visible entity (at time t for moving ones), or OFFSCREEN."""
    if ent == OFFSCREEN:
        return OFFSCREEN
    if t is None or not ent.track:  # no queried time: the entity's stable position
        if ent.pos is None:
            raise Invalid('position', ent.id)
        return ent.pos
    near = [cx for (ts, cx) in ent.track if abs(ts - t) <= 0.5]
    bins = {pos_bin(cx, POS_MARGIN) if cx is not None else None for cx in near}
    if len(bins) != 1 or None in bins:
        raise Invalid('position', f'{ent.id} t={t}')
    return bins.pop()


def op_next_after(tb: Table, stream: str, t: float, cls: str = '*', min_after: float | None = None,
                  exclude: str | None = None, exclude_src: str | None = None, exclude_cls: str | None = None) -> Event:
    """The first event starting after t (ignoring event `exclude`, the cue, and events from source `exclude_src`). min_after: required gap after t
    (default 2 frame intervals). An event starting within half that gap before t makes "next" ambiguous."""
    g = min_gap(tb)
    min_after = g if min_after is None else min_after
    evs = [e for e in timed(tb, stream, cls) if e.id != exclude and (exclude_src is None or e.src != exclude_src)
           and (exclude_cls is None or e.cls != exclude_cls)]
    if any(t - g / 2 <= e.start <= t for e in evs):
        raise Invalid('gap', f'event starting around t={t}')
    nxt = [e for e in evs if e.start > t]
    if not nxt:
        raise Invalid('absent', f'nothing after t={t}')
    e = nxt[0]
    if e.start - t < min_after or (len(nxt) > 1 and nxt[1].start - e.start < g):
        raise Invalid('gap', e.id)
    if not e.reliable:
        raise Invalid('unreliable', e.id)
    return e


def op_exists(tb: Table, stream: str, cls: str, during: list | None = None) -> str:
    """Is class cls ever in the stream (or during [a, b] if given)?"""
    if not tb.closed.get(stream):
        raise Invalid('open_world', stream)
    evs = [e for e in tb.stream(stream) if e.cls == cls]
    if during is not None:
        evs = [e for e in evs if e.start is not None and e.start < during[1] and during[0] < e.end]
    if any(not e.reliable for e in evs):
        raise Invalid('unreliable', cls)
    return 'yes' if evs else 'no'


def op_heard(tb: Table, unit: str) -> list:
    """unit 'class': the classes heard; unit 'event': the timed sound events."""
    if not tb.closed.get('A'):
        raise Invalid('open_world', 'A')
    if unit == 'class':
        return classes(tb, 'A')
    return timed(tb, 'A')


def op_not_seen(tb: Table, items: list, unit: str) -> list:
    """Of the heard classes, those never seen; of the heard events, those whose source is off-screen."""
    if not tb.closed.get('V'):
        raise Invalid('open_world', 'V')
    if unit == 'class':
        vis = set(classes(tb, 'V'))
        return [c for c in items if c not in vis]
    if any(e.src is None for e in items):
        raise Invalid('link', 'unlinked sound in clip')
    if any(not e.reliable for e in items):
        raise Invalid('unreliable', 'non-identifiable sound in clip')
    return [e for e in items if e.src == OFFSCREEN]


def op_count(tb: Table, items: list) -> int:
    if len(items) > MAX_COUNT:
        raise Invalid('count_range', str(len(items)))
    return len(items)


def op_order(tb: Table, t1: float, t2: float) -> str:
    if abs(t1 - t2) < min_gap(tb):
        raise Invalid('gap', f'{t1} vs {t2}')
    return 'before' if t1 < t2 else 'after'


def op_same(tb: Table, a: Event | str, b: Event | str) -> str:
    if a == OFFSCREEN or b == OFFSCREEN:
        raise Invalid('link', 'off-screen source has no identity')
    if any(x.cls == 'person' and x.pos is None for x in (a, b)):
        raise Invalid('position', 'speaker without a stable position cannot be named in the chain')
    return 'yes' if a.id == b.id else 'no'


def op_start(tb: Table, ev: Event) -> float:
    return ev.start


def op_between(tb: Table, stream: str, t1: float, t2: float, exclude: list | None = None) -> str:
    """The single class (other than those in `exclude`) of the events that start inside (t1, t2) and end before
    t2 plus half the gap. The interval must be >= 2 frame intervals long, and no excluded-class event may hide in it
    being counted."""
    g = min_gap(tb)
    if t2 - t1 < g:
        raise Invalid('gap', f'interval {t1}-{t2} too short')
    inside = [e for e in timed(tb, stream) if e.start > t1 - g / 2 and e.start < t2 and e.end <= t2 + g / 2
              and e.cls not in (exclude or [])]
    crossing = [e for e in timed(tb, stream) if e.cls not in (exclude or []) and e not in inside
                and e.start < t2 and e.end > t1]  # something running across a boundary: ambiguous
    if crossing:
        raise Invalid('boundary', f'{len(crossing)} event(s) cross the interval')
    cls_set = {e.cls for e in inside}
    if not cls_set:
        raise Invalid('empty', f'nothing between {t1} and {t2}')
    if len(cls_set) > 1:
        raise Invalid('unique', f'{sorted(cls_set)} between {t1} and {t2}')
    if any(not e.reliable for e in inside):
        raise Invalid('unreliable', 'between')
    return cls_set.pop()


def op_occurrences(tb: Table, stream: str, cls: str) -> list:
    """All occurrences of a class; consecutive ones must start >= 2 frame intervals apart (else not countable)."""
    evs = timed(tb, stream, cls)
    if not evs:
        raise Invalid('absent', cls)
    if any(b.start - a.start < min_gap(tb) for a, b in zip(evs, evs[1:])):
        raise Invalid('gap', f'{cls} occurrences too close to count')
    return evs


def op_visible_only(tb: Table, items: list) -> list:
    """The sounds whose source is on screen while they are heard."""
    if any(e.src is None for e in items):
        raise Invalid('link', 'unlinked sound')
    return [e for e in items if e.src != OFFSCREEN]


def op_duration(tb: Table, ev: Event) -> float:
    return ev.end - ev.start


def op_entity_at(tb: Table, stream: str, cls: str, t: float) -> Event:
    """The single event of class cls active at t (and at t +- half the gap): one thing of that kind on screen."""
    sets = [frozenset(e.id for e in active(tb, stream, x) if e.cls == cls) for x in _probes(tb, t, 'around')]
    if any(s != sets[0] for s in sets):
        raise Invalid('boundary', f'{cls} t={t}')
    if not sets[0]:
        raise Invalid('empty', f'{cls} t={t}')
    if len(sets[0]) > 1:
        raise Invalid('unique', f'{len(sets[0])} x {cls} at t={t}')
    return tb.get(next(iter(sets[0])))


def op_class_of(tb: Table, ent: Event | str, stream: str = 'V') -> str:
    if ent == OFFSCREEN:
        raise Invalid('link', 'off-screen source has no visible class')
    return ent.cls


OPS = {'nth': op_nth, 'what_at': op_what_at, 'event_at': op_event_at, 'source_of': op_source_of,
       'is_visible': op_is_visible, 'position': op_position, 'next_after': op_next_after, 'exists': op_exists,
       'heard': op_heard, 'not_seen': op_not_seen, 'count': op_count, 'order': op_order, 'same': op_same,
       'start': op_start, 'between': op_between, 'occurrences': op_occurrences, 'visible_only': op_visible_only,
       'class_of': op_class_of, 'duration': op_duration, 'entity_at': op_entity_at}


# ------------------------------------------------------------------------------------------------ rendering
def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _span(e: Event) -> str:
    return f'from {fmt_t(e.start)} to {fmt_t(e.end)} s'


def _where(p: str) -> str:
    return 'in the centre' if p == 'centre' else f'on the {p}'


def _v(subject: str, singular: str, plural_form: str) -> str:
    return plural_form if vocab.plural(subject) else singular


def _list(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


def render(op: str, args: dict, out: Any, tb: Table) -> str:
    """One sentence stating what the step found, using only table facts."""
    if op == 'nth':
        e, k = out, args['k']
        if e.stream == 'A':
            if args.get('src'):
                who = tb.get(args['src'])
                return f'The person {_where(who.pos)} {"first" if k == 1 else ORD[k]} speaks {_span(e)}.'
            if args['cls'] == '*' and e.cls == 'speech':
                return f'The {ORD[k]} speech is {_span(e)}.'
            if args['cls'] == '*':
                return f'The {ORD[k]} sound you hear is {vocab.heard(e.cls)}, {_span(e)}.'
            if k == 1:
                return f'You first hear {vocab.heard(e.cls)} {_span(e)}.'
            return f'You hear {vocab.heard(e.cls)} for the {ORD[k]} time {_span(e)}.'
        what = vocab.seen(e.cls)
        if k == 1:
            return f'{_cap(what)} first {_v(what, "appears", "appear")} on screen at {fmt_t(e.start)} s.'
        return f'{_cap(what)} {_v(what, "appears", "appear")} on screen for the {ORD[k]} time at {fmt_t(e.start)} s.'
    if op == 'what_at':
        if args['stream'] == 'V':
            return f'At {fmt_t(args["t"])} s the screen shows {vocab.seen(out)}.'
        thing = 'an off-screen vehicle' if out == 'vehicle' else vocab.heard(out)
        return f'At {fmt_t(args["t"])} s you hear {thing}.'
    if op == 'event_at':
        thing = 'someone speaking' if out.cls == 'speech' else vocab.heard(out.cls)
        return f'At {fmt_t(args["t"])} s you hear {thing} ({fmt_t(out.start)} to {fmt_t(out.end)} s).'
    if op == 'source_of':
        if out == OFFSCREEN:
            return 'Nothing on screen makes that sound: its source is off-screen.'
        if out.cls == 'person':
            return f'The speaker is the person {_where(out.pos)}.' if out.pos else 'The speaker is a person on screen.'
        if out.start is None:
            return f'It comes from {vocab.seen(out.cls)} on screen.'
        return f'It comes from {vocab.seen(out.cls)} on screen ({fmt_t(out.start)} to {fmt_t(out.end)} s).'
    if op == 'is_visible':
        return 'So its source is visible.' if out == 'yes' else 'So its source is not visible.'
    if op == 'position':
        if out == OFFSCREEN:
            return 'So it is off-screen.'
        ent = args['ent']
        who = 'that person is' if isinstance(ent, Event) and ent.cls == 'person' else 'it is'
        if args.get('t') is not None and isinstance(ent, Event) and ent.track:
            return f'At {fmt_t(args["t"])} s {who} {_where(out)} of the frame.'
        return f'{_cap(who)} {_where(out)} of the frame.'
    if op == 'next_after':
        if args['stream'] == 'V':
            return f'The next thing to appear on screen, at {fmt_t(out.start)} s, is {vocab.seen(out.cls)}.'
        if out.cls == 'speech':
            return f'The next person starts speaking at {fmt_t(out.start)} s.'
        thing = 'an off-screen vehicle' if out.cls == 'vehicle' else vocab.heard(out.cls)
        return f'The next sound starts at {fmt_t(out.start)} s: {thing}.'
    if op == 'exists':
        what = _cap(vocab.seen(args['cls']))
        be = _v(what, 'is', 'are')
        if args.get('during') is not None:
            a, b = (fmt_t(x) for x in args['during'])
            return f'{what} {be} {"not " if out == "no" else ""}on screen between {a} and {b} s.'
        if out == 'no':
            return f'{what} {be} never on screen.'
        evs = timed(tb, 'V', args['cls'])
        return f'{what} {be} on screen {_span(evs[0])}.' if evs else f'{what} {be} visible in the clip.'
    if op == 'heard':
        if args['unit'] == 'class':
            return f'You hear {_list([vocab.heard(c) for c in out])}.' if out else 'You hear none of the labelled sounds.'
        return f'You hear {len(out)} vehicle sound{"s" if len(out) != 1 else ""}' + (
            f', starting at {_list([fmt_t(e.start) for e in out])} s.' if out else '.')
    if op == 'not_seen':
        if args['unit'] == 'class':
            if not out:
                return 'Each of them is also seen on screen.'
            names = [vocab.seen(c) for c in out]
            verb = _v(names[0], 'appears', 'appear') if len(names) == 1 else 'appear'
            return f'Of these, {_list(names)} never {verb} on screen.'
        if not out:
            return 'Every one of them comes from a vehicle on screen.'
        return f'Of these, the one{"s" if len(out) > 1 else ""} starting at {_list([fmt_t(e.start) for e in out])} s ' \
               f'{"are" if len(out) > 1 else "is"} off-screen.'
    if op == 'count':
        return f'That makes {out}.'
    if op == 'order':
        return f'{fmt_t(args["t1"])} s is {out} {fmt_t(args["t2"])} s.'
    if op == 'same':
        noun = 'person' if isinstance(args['a'], Event) and args['a'].cls == 'person' else 'one'
        return f'That is the same {noun}.' if out == 'yes' else f'Those are two different {"people" if noun == "person" else "ones"}.'
    if op == 'start':
        return f'So it starts at {fmt_t(out)} s.'
    if op == 'between':
        a, b = fmt_t(args['t1']), fmt_t(args['t2'])
        if args['stream'] == 'V':
            return f'Between {a} and {b} s the screen shows {vocab.seen(out)}.'
        return f'Between {a} and {b} s you hear {vocab.heard(out)}.'
    if op == 'occurrences':
        n = len(out)
        times = f'{n} time{"s" if n != 1 else ""}, starting at {_list([fmt_t(e.start) for e in out])} s'
        if args['stream'] == 'V':
            what = vocab.seen(args['cls'])
            return f'{_cap(what)} {_v(what, "appears", "appear")} on screen {times}.'
        return f'You hear {vocab.heard(args["cls"])} {times}.'
    if op == 'visible_only':
        its = 'their' if args['items'] and vocab.plural(vocab.heard(args['items'][0].cls)) else 'its'
        if len(out) == len(args['items']):
            return f'Each time, {its} source is on screen.'
        if not out:
            return f'{_cap(its)} source is never on screen while {"they are" if its == "their" else "it is"} heard.'
        return f'{_cap(its)} source is on screen only for the one{"s" if len(out) > 1 else ""} starting at ' \
               f'{_list([fmt_t(e.start) for e in out])} s.'
    if op == 'class_of':
        return f'So it is {vocab.heard(out) if args.get("stream") == "A" else vocab.seen(out)}.'
    if op == 'duration':  # states the interval, so the chain shows where the duration comes from
        ev = args['ev']
        where = 'it is on screen' if ev.stream == 'V' else 'it is heard'
        return f'{_cap(where)} from {fmt_t(ev.start)} to {fmt_t(ev.end)} s, so it lasts {fmt_t(out)} s.'
    if op == 'entity_at':
        what = vocab.seen(out.cls)
        return f'At {fmt_t(args["t"])} s {what} {_v(what, "is", "are")} on screen ({fmt_t(out.start)} to {fmt_t(out.end)} s).'
    raise KeyError(op)


# ------------------------------------------------------------------------------------------------ executor
def _resolve(v: Any, outs: list) -> Any:
    if isinstance(v, str) and v.startswith('$'):
        ref, _, attr = v[1:].partition('.')
        x = outs[int(ref)]
        return getattr(x, attr) if attr else x
    return v


def jsonable(x: Any) -> Any:
    if isinstance(x, Event):
        return {'id': x.id, 'stream': x.stream, 'cls': x.cls, 'start': x.start, 'end': x.end}
    if isinstance(x, (list, tuple)):
        return [jsonable(y) for y in x]
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    return x


def execute(program: list[dict], tb: Table, override: dict | None = None) -> tuple[Any, list[dict], list]:
    outs: list = []
    trace: list[dict] = []
    for i, st in enumerate(program):
        ov = (override or {}).get(i, {})
        args = {k: _resolve(v, outs) for k, v in st['args'].items()}
        if 'args' in ov:
            args.update({k: _resolve(v, outs) for k, v in ov['args'].items()})
        out = ov['out'] if 'out' in ov else OPS[st['op']](tb, **args)
        fact = render(st['op'], args, ov.get('shown', out), tb)
        outs.append(out)
        trace.append({'step': i, 'op': st['op'], 'stream': args.get('stream', st.get('stream')), 'args': jsonable(args),
                      'out': jsonable(out), 'fact': fact, 'broken': bool(ov)})
    return outs[-1], trace, outs


def event_facts(outs: list) -> list[dict]:
    """The table rows a program touched (full event records), in order of first use."""
    seen_ids, facts = set(), []

    def add(x):
        if isinstance(x, Event) and x.id not in seen_ids:
            seen_ids.add(x.id)
            d = asdict(x)
            if d.get('track') and len(d['track']) > 6:
                d['track'] = d['track'][:3] + [['...']] + d['track'][-2:]
            facts.append(d)
        elif isinstance(x, list):
            for y in x:
                add(y)
    for o in outs:
        add(o)
    return facts


def shifted(ev: Event, dur: float, gap: float, rng) -> Event | None:
    """A copy of ev whose stated end time is wrong by at least `gap` (for right-answer-wrong-chain negatives)."""
    if ev.start is None:
        return None
    opts = [x for x in (ev.end + gap + 0.5, ev.end - gap - 0.5) if ev.start + 0.5 <= x <= dur and
            abs(round(x * 2) / 2 - ev.end) >= gap]
    if not opts:
        return None
    return replace(ev, end=round(rng.choice(opts) * 2) / 2)
