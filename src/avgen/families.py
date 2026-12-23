"""The 12 question families (plan-trainset-v3 §3b): each enumerates candidate programs on a clip, has 2-3 English
templates and knows how to break one step of its program for each negative type (§3d).

Sources per family (user decision 2026-12-16): Urbansas only in off-screen / position / count / order families;
AVSBench S4 in none (almost every sounding object is centred; see the full-run report).

depth 1 (grounding): when_heard, seen_at, visible_ever, where_sounding
depth 2: seen_when_heard, heard_when_appears, heard_visible, source_at_t, cross_order
depth 3: next_source_pos, count_heard_not_seen, same_source_first_last, between_events, count_occurrences,
         after_ends (the last three added 2026-12-16 for audio-visual event tables such as UnAV-100)

Negative types made here: wrong_stream, wrong_time, wrong_source, slip. text_prior and right_answer_wrong_chain are
added generically in generate.py.
"""
from __future__ import annotations

import random
import zlib
from dataclasses import dataclass
from typing import Any, Callable

from . import vocab
from .answers import fmt_t
from .ops import ORD, Invalid, _where, active, classes, min_gap, op_position, op_what_at, op_event_at, timed
from .schema import OFFSCREEN, Event, Table


def S(op: str, tag: str | None, **args) -> dict:
    return {"op": op, "stream": tag, "args": args}


@dataclass
class Family:  # templates: {slot} fills a slot; [singular|plural:slot] agrees with that slot (generate.fill)
    name: str
    depth: int
    atype: str                 # answers.py answer type
    answer_stream: str | None  # which phrase to use for class answers ('A' heard, 'V' seen)
    sources: tuple
    templates: dict            # source -> [templates]; 'default' otherwise
    cands: Callable[[Table], list[dict]]                       # -> [{'slots', 'program'}]
    negs: Callable[[Table, dict, list, random.Random], list]   # -> [(type, override)]
    prior: Callable[[Table, dict], Any] | None = None          # text-prior answer for this item (None -> family mode)


SWAP = {'left': 'right', 'right': 'left'}


def swap_pos(p: str, rng: random.Random) -> str:
    if p == OFFSCREEN:
        return rng.choice(['left', 'centre', 'right'])
    return SWAP.get(p) or rng.choice(['left', 'right'])


def _flip(x: str) -> str:
    return {'yes': 'no', 'no': 'yes', 'before': 'after', 'after': 'before'}[x]


def _sound_classes(tb: Table) -> list[str]:
    return [c for c in classes(tb, 'A') if c != 'vehicle' and timed(tb, 'A', c)]


def _ks(n: int) -> list[int]:
    return [1] + ([2] if n >= 2 else []) + ([-1] if n >= 3 else [])


def _total(tb: Table, stream: str) -> dict[str, float]:
    tot: dict[str, float] = {}
    for e in timed(tb, stream):
        tot[e.cls] = tot.get(e.cls, 0.0) + e.end - e.start
    return tot


def _longest_other(tb: Table, stream: str, gold: str) -> str | None:
    tot = sorted(_total(tb, stream).items(), key=lambda x: (-x[1], x[0]))
    return next((c for c, _ in tot if c != gold), None)


def _nearest_other(tb: Table, stream: str, ev: Event) -> Event | None:
    """Nearest event in time of another class (a neighbouring event the model may confuse with the cue)."""
    o = [e for e in timed(tb, stream) if e.cls != ev.cls and e.start >= min_gap(tb)]
    return min(o, key=lambda e: (abs(e.start - ev.start), e.id)) if o else None


def _visible_at(tb: Table, t: float, exclude: Any = None) -> list[Event]:
    return [e for e in active(tb, 'V', t) if not (isinstance(exclude, Event) and e.id == exclude.id)]


def _other_entity(tb: Table, t: float | None, gold_pos: str, not_ent: Any) -> Event | None:
    """A visible entity other than not_ent whose position (at t) differs from gold_pos."""
    pool = _visible_at(tb, t, not_ent) if t is not None else [e for e in tb.stream('V')
                                                             if not (isinstance(not_ent, Event) and e.id == not_ent.id)]
    for e in sorted(pool, key=lambda e: e.id):
        try:
            if op_position(tb, e, t) != gold_pos:
                return e
        except Invalid:
            continue
    return None


# ------------------------------------------------------------------------------------------------ depth 1
def when_heard_cands(tb):
    return [{'slots': {'sound': vocab.heard(c)}, 'key': c,
             'program': [S('nth', 'A', stream='A', cls=c, k=1), S('start', None, ev='$0')]}
            for c in _sound_classes(tb)]


def when_heard_negs(tb, cand, outs, rng):
    c = cand['key']
    ev, t = outs
    n = []
    if timed(tb, 'V', c):
        n.append(('wrong_stream', {0: {'args': {'stream': 'V'}}}))
    if len(timed(tb, 'A', c)) >= 2:
        n.append(('wrong_time', {0: {'args': {'k': 2}}}))
    t2 = t + 2 if t + 2 < tb.duration else t - 2
    if t2 >= 0:
        n.append(('slip', {1: {'out': t2}}))
    return n


def seen_at_cands(tb):
    return [{'slots': {'t': str(t)}, 'key': t, 'program': [S('what_at', 'V', stream='V', t=float(t))]}
            for t in range(1, int(tb.duration))]


def seen_at_negs(tb, cand, outs, rng):
    t, gold = cand['key'], outs[0]
    n = [('wrong_stream', {0: {'args': {'stream': 'A'}}})]
    for t2 in sorted(range(1, int(tb.duration)), key=lambda x: (abs(x - t), x)):
        try:
            if abs(t2 - t) >= 2 and op_what_at(tb, 'V', float(t2)) != gold:
                n.append(('wrong_time', {0: {'args': {'t': float(t2)}}}))
                break
        except Invalid:
            continue
    return n


def visible_ever_cands(tb):
    return [{'slots': {'sound': vocab.heard(c), 'seen': vocab.seen(c)}, 'key': c,
             'program': [S('exists', 'V', stream='V', cls=c)]}
            for c in classes(tb, 'A') if c != 'vehicle']


def visible_ever_negs(tb, cand, outs, rng):
    gold = outs[0]
    # answering "yes" because the thing is heard is the single-stream shortcut; "no" for a visible thing is a slip
    n = [('wrong_stream' if gold == 'no' else 'slip', {0: {'out': _flip(gold)}})]
    if gold == 'yes':  # looking at the wrong time: the longest stretch (>= 2 frame intervals) where it is not on screen
        gap = _longest_absence(tb, cand['key'])
        if gap is not None:
            n.append(('wrong_time', {0: {'args': {'during': gap}}}))
    return n


def _longest_absence(tb, cls) -> list | None:
    evs = timed(tb, 'V', cls)
    if not evs:
        return None
    edges, t = [], 0.0
    for e in evs:
        if e.start > t:
            edges.append([t, e.start])
        t = max(t, e.end)
    if t < tb.duration:
        edges.append([t, tb.duration])
    edges = [g for g in edges if g[1] - g[0] >= min_gap(tb)]
    return max(edges, key=lambda g: (g[1] - g[0], -g[0])) if edges else None


def where_sounding_cands(tb):
    evs = timed(tb, 'A')
    if not evs or len({e.src for e in evs}) != 1:
        return []  # one sounding source (one speaker for AVA) over the whole clip
    return [{'slots': {}, 'key': None,
             'program': [S('nth', 'A', stream='A', cls='*', k=1, strict=False), S('source_of', 'V', ev='$0'),
                         S('position', 'V', ent='$1')]}]


def where_sounding_negs(tb, cand, outs, rng):
    ev, ent, pos = outs
    n = []
    o = _other_entity(tb, None, pos, ent)
    if o is not None:
        n.append(('wrong_source', {1: {'out': o}}))
    n.append(('slip', {2: {'out': swap_pos(pos, rng)}}))
    return n


# ------------------------------------------------------------------------------------------------ depth 2
def seen_when_heard_cands(tb):
    out = []
    for c in _sound_classes(tb):
        for k in _ks(len(timed(tb, 'A', c))):
            out.append({'slots': {'sound': vocab.heard(c), 'ord': vocab_ord(k)}, 'key': (c, k),
                        'program': [S('nth', 'A', stream='A', cls=c, k=k),
                                    S('what_at', 'V', stream='V', t='$0.start', window='after')]})
    return out


def vocab_ord(k: int) -> str:
    return ORD[k]


def seen_when_heard_negs(tb, cand, outs, rng):
    (c, k), (ev, gold) = cand['key'], outs
    n = []
    for k2 in _ks(len(timed(tb, 'A', c))):
        if k2 != k:
            n.append(('wrong_time', {0: {'args': {'k': k2}}}))
            break
    o = _nearest_other(tb, 'A', ev)
    if o is not None:
        n.append(('wrong_time', {0: {'out': o}}))
    c2 = _longest_other(tb, 'V', gold)
    if c2 is not None:
        n.append(('wrong_stream', {1: {'out': c2}}))
    return n


def seen_when_heard_prior(tb, cand):
    c = cand['key'][0]
    return c if c in classes(tb, 'V') else None  # "the dog you hear is what you see"


def heard_when_appears_cands(tb):
    out = []
    for y in classes(tb, 'V'):
        evs = timed(tb, 'V', y)
        if evs and evs[0].start >= min_gap(tb):  # appears after the clip starts
            out.append({'slots': {'seen': vocab.seen(y)}, 'key': y,
                        'program': [S('nth', 'V', stream='V', cls=y, k=1),
                                    S('what_at', 'A', stream='A', t='$0.start', window='after')]})
    return out


def heard_when_appears_negs(tb, cand, outs, rng):
    ev, gold = outs
    n = []
    o = _nearest_other(tb, 'V', ev)
    if o is not None:
        n.append(('wrong_time', {0: {'out': o}}))
    if len(timed(tb, 'V', cand['key'])) >= 2:
        n.append(('wrong_time', {0: {'args': {'k': 2}}}))
    c2 = _longest_other(tb, 'A', gold)
    if c2 is not None:
        n.append(('wrong_stream', {1: {'out': c2}}))
    return n


def heard_when_appears_prior(tb, cand):
    y = cand['key']
    return y if y in classes(tb, 'A') else None


def heard_visible_cands(tb):
    out = []
    pool = ['*'] if tb.source == 'urbansas' else _sound_classes(tb)
    for c in pool:
        for k in _ks(len(timed(tb, 'A', c))):
            slots = {'ord': vocab_ord(k)} if c == '*' else {'sound': vocab.heard(c), 'ord': vocab_ord(k)}
            out.append({'slots': slots, 'key': (c, k),
                        'program': [S('nth', 'A', stream='A', cls=c, k=k), S('source_of', 'V', ev='$0'),
                                    S('is_visible', 'V', src='$1')]})
    return out


def heard_visible_negs(tb, cand, outs, rng):
    (c, k), (ev, src, yn) = cand['key'], outs
    n = []
    for k2 in _ks(len(timed(tb, 'A', c))):
        if k2 != k:
            n.append(('wrong_time', {0: {'args': {'k': k2}}}))
            break
    if src == OFFSCREEN:  # attribute the off-screen sound to something on screen at that time (or anywhere)
        cand_v = [e for e in tb.stream('V') if e.start is not None and e.start < ev.end and ev.start < e.end]
        cand_v = cand_v or [e for e in tb.stream('V') if e.cls == ev.cls] or tb.stream('V')
        if cand_v:
            n.append(('wrong_source', {1: {'out': sorted(cand_v, key=lambda e: e.id)[0]}}))
    else:
        n.append(('wrong_source', {1: {'out': OFFSCREEN}}))
    n.append(('slip', {2: {'out': _flip(yn)}}))
    return n


def source_at_t_cands(tb):
    if tb.source == 'ava':
        ts = sorted({round((e.start + e.end) / 2 * 2) / 2 for e in timed(tb, 'A') if e.end - e.start >= 1.0})
    elif tb.source == 'avsbench_ms3':
        v = tb.stream('V')
        ts = [k + 0.5 for k in range(int(tb.duration))] if v and v[0].pos is None else []
    else:
        ts = [float(t) for t in range(1, int(tb.duration))]
    return [{'slots': {'t': fmt_t(t)}, 'key': t,
             'program': [S('event_at', 'A', stream='A', t=t), S('source_of', 'V', ev='$0'),
                         S('position', 'V', ent='$1', t=t)]} for t in ts]


def source_at_t_negs(tb, cand, outs, rng):
    t, (ev, ent, pos) = cand['key'], outs
    n = []
    o = _other_entity(tb, t, pos, ent)
    if o is not None:
        n.append(('wrong_source', {1: {'out': o}}))
    elif ent != OFFSCREEN and tb.source == 'urbansas':
        n.append(('wrong_source', {1: {'out': OFFSCREEN}}))
    for t2 in sorted({round(x * 2) / 2 for e in timed(tb, 'A') for x in ((e.start + e.end) / 2,)},
                     key=lambda x: (abs(x - t), x)):
        if abs(t2 - t) < min_gap(tb):
            continue
        try:
            e2 = op_event_at(tb, 'A', t2)
        except Invalid:
            continue
        if e2.src != ev.src:
            n.append(('wrong_time', {0: {'args': {'t': t2}}}))
            break
    n.append(('slip', {2: {'out': swap_pos(pos, rng)}}))
    return n


def cross_order_cands(tb):
    out = []
    for x in _sound_classes(tb):
        for y in classes(tb, 'V'):
            if tb.source == 'unav100' and (x == y or not _keep_orientation(tb.clip, x, y)):
                continue  # A and V events coincide: (x, y) and (y, x) mirror each other, keep one per pair
            if timed(tb, 'V', y):
                out.append({'slots': {'sound_x': vocab.heard(x), 'seen_y': vocab.seen(y)}, 'key': (x, y),
                            'program': [S('nth', 'A', stream='A', cls=x, k=1), S('nth', 'V', stream='V', cls=y, k=1),
                                        S('order', None, t1='$0.start', t2='$1.start')]})
    return out


def _keep_orientation(clip: str, x: str, y: str) -> bool:
    """Deterministic coin flip per unordered pair, so that kept orientations (and answers) are about half each way."""
    a, b = sorted((x, y))
    flip = zlib.crc32(f'{clip}|{a}|{b}'.encode()) & 1
    return (x == a) == bool(flip)


def cross_order_negs(tb, cand, outs, rng):
    (x, y), (ex, ey, o) = cand['key'], outs
    n = []
    if x != y and timed(tb, 'V', x):
        n.append(('wrong_stream', {0: {'args': {'stream': 'V'}}}))
    elif x != y and timed(tb, 'A', y):
        n.append(('wrong_stream', {1: {'args': {'stream': 'A'}}}))
    elif x == y and timed(tb, 'A', y):
        n.append(('wrong_stream', {1: {'args': {'stream': 'A'}}}))
    if len(timed(tb, 'A', x)) >= 2:
        n.append(('wrong_time', {0: {'args': {'k': -1}}}))
    n.append(('slip', {2: {'out': _flip(o)}}))
    return n


# ------------------------------------------------------------------------------------------------ depth 3
def next_source_pos_cands(tb):
    out = []
    if tb.source == 'ava':
        for p in tb.stream('V'):
            if p.pos is not None and timed(tb, 'A', 'speech', p.id):
                out.append({'slots': {'p': _where(p.pos)}, 'key': p.id,
                            'program': [S('nth', 'A', stream='A', cls='speech', k=1, src=p.id),
                                        S('next_after', 'A', stream='A', t='$0.end', min_after=0, exclude='$0.id',
                                          exclude_src='$0.src'),
                                        S('source_of', 'V', ev='$1'), S('position', 'V', ent='$2', t='$1.start')]})
    else:
        for c in _sound_classes(tb):
            out.append({'slots': {'sound': vocab.heard(c)}, 'key': c,
                        'program': [S('nth', 'A', stream='A', cls=c, k=1),
                                    S('next_after', 'A', stream='A', t='$0.start', exclude='$0.id'),
                                    S('source_of', 'V', ev='$1'), S('position', 'V', ent='$2', t='$1.start')]})
    return out


def next_source_pos_negs(tb, cand, outs, rng):
    cue, nxt, src, pos = outs
    n = []
    later = [e for e in timed(tb, 'A') if e.start > nxt.start and e.id != cue.id and e.src != nxt.src]
    if later:
        n.append(('wrong_time', {1: {'out': later[0]}}))
    elif cue.src != nxt.src:
        n.append(('wrong_time', {1: {'out': cue}}))  # takes the cue's own source as the next one
    o = _other_entity(tb, nxt.start, pos, src)
    if o is not None:
        n.append(('wrong_source', {2: {'out': o}}))
    elif src != OFFSCREEN and tb.source == 'urbansas':
        n.append(('wrong_source', {2: {'out': OFFSCREEN}}))
    n.append(('slip', {3: {'out': swap_pos(pos, rng)}}))
    return n


def count_cands(tb):
    if not timed(tb, 'A') and not tb.stream('A'):
        return []
    unit = 'event' if tb.source == 'urbansas' else 'class'
    return [{'slots': {}, 'key': unit,
             'program': [S('heard', 'A', unit=unit), S('not_seen', 'V', items='$0', unit=unit),
                         S('count', None, items='$1')]}]


def count_negs(tb, cand, outs, rng):
    h, ns, k = outs
    n = []
    if len(h) != k:
        n.append(('wrong_stream', {1: {'out': h}}))  # counts every sound, ignoring what is seen
    n.append(('slip', {2: {'out': k + 1 if k == 0 else k + rng.choice([-1, 1])}}))
    return n


def same_source_cands(tb):
    if len(timed(tb, 'A')) < 2:
        return []
    return [{'slots': {}, 'key': None,
             'program': [S('nth', 'A', stream='A', cls='*', k=1), S('source_of', 'V', ev='$0'),
                         S('nth', 'A', stream='A', cls='*', k=-1), S('source_of', 'V', ev='$2'),
                         S('same', None, a='$1', b='$3')]}]


def same_source_negs(tb, cand, outs, rng):
    e1, s1, e2, s2, yn = outs
    n = []
    if len(timed(tb, 'A')) >= 3:
        n.append(('wrong_time', {2: {'args': {'k': -2}}}))
    if yn == 'no':
        n.append(('wrong_source', {3: {'out': s1}}))  # last sound attributed to the first source
    else:
        others = [e for e in tb.stream('V') if e.id != s2.id and e.cls == s2.cls]
        if others:
            n.append(('wrong_source', {3: {'out': sorted(others, key=lambda e: e.id)[0]}}))
    n.append(('slip', {4: {'out': _flip(yn)}}))
    return n


def between_cands(tb):
    out = []
    firsts = {c: timed(tb, 'A', c)[0] for c in _sound_classes(tb)}
    for x, ex in firsts.items():
        for y, ey in firsts.items():
            if x != y and ey.start - ex.end >= min_gap(tb):
                out.append({'slots': {'sound_x': vocab.heard(x), 'sound_y': vocab.heard(y)}, 'key': (x, y),
                            'program': [S('nth', 'A', stream='A', cls=x, k=1), S('nth', 'A', stream='A', cls=y, k=1),
                                        S('between', 'V', stream='V', t1='$0.end', t2='$1.start', exclude=[x, y])]})
    return out


def between_negs(tb, cand, outs, rng):
    ex, ey, gold = outs
    n = []
    outside = [e for e in timed(tb, 'V') if e.cls not in (gold, *cand['key']) and (e.end <= ex.end or e.start >= ey.start)]
    if outside:  # an event from before the first sound or after the second one
        o = min(outside, key=lambda e: (min(abs(e.end - ex.end), abs(e.start - ey.start)), e.id))
        n.append(('wrong_time', {2: {'out': o.cls}}))
    n.append(('wrong_stream', {2: {'args': {'stream': 'A'}}}))
    c2 = _longest_other(tb, 'V', gold)
    if c2 is not None and c2 not in cand['key']:
        n.append(('wrong_stream', {2: {'out': c2}}))  # the most visible thing overall, ignoring the interval
    return n


def count_occ_cands(tb):
    return [{'slots': {'sound': vocab.heard(c), 'seen': vocab.seen(c)}, 'key': c,
             'program': [S('occurrences', 'A', stream='A', cls=c), S('visible_only', 'V', items='$0'),
                         S('count', None, items='$1')]} for c in _sound_classes(tb)]


def count_occ_negs(tb, cand, outs, rng):
    occ, vis, k = outs
    n = []
    if len(occ) != k:
        n.append(('wrong_stream', {1: {'out': occ}}))  # counts every time it is heard, seen or not
    first_half = [e for e in occ if e.start < tb.duration / 2]
    if 0 < len(first_half) < len(occ):
        n.append(('wrong_time', {0: {'out': first_half}}))  # stops watching half-way
    n.append(('slip', {2: {'out': k + 1 if k <= 1 else k + rng.choice([-1, 1])}}))
    return n


def after_ends_cands(tb):
    return [{'slots': {'sound': vocab.heard(c)}, 'key': c,
             'program': [S('nth', 'A', stream='A', cls=c, k=1),
                         S('next_after', 'A', stream='A', t='$0.end', min_after=0, exclude='$0.id', exclude_cls=c),
                         S('source_of', 'V', ev='$1'), S('class_of', 'V', ent='$2')]} for c in _sound_classes(tb)]


def after_ends_negs(tb, cand, outs, rng):
    cue, nxt, src, gold = outs
    n = []
    later = [e for e in timed(tb, 'A') if e.start > nxt.start and e.cls not in (gold, cue.cls)]
    if later:
        n.append(('wrong_time', {1: {'out': later[0]}}))  # skips the next event
    earlier = [e for e in timed(tb, 'A') if e.end <= cue.start and e.cls not in (gold, cue.cls)]
    if earlier:
        n.append(('wrong_time', {1: {'out': earlier[-1]}}))  # the event before the cue instead of after it
    vis = [e for e in active(tb, 'V', nxt.start) if e.cls not in (gold, cue.cls)]
    if vis:
        n.append(('wrong_source', {2: {'out': sorted(vis, key=lambda e: e.id)[0]}}))  # something else on screen then
    return n


# ------------------------------------------------------------------------------------------------ registry
FAMILIES: list[Family] = [
    Family('when_heard', 1, 'time', None, ('llp', 'ava', 'unav100'), {
        'default': ['When do you first hear {sound}?', 'At what time [is|are:sound] {sound} first heard?',
                    'How many seconds into the clip do you first hear {sound}?'],
        'ava': ['When does a person on screen first start speaking?',
                'At what time does someone on screen first speak?'],
        'unav100': ['When [does|do:sound] {sound} first begin in the video?', 'At what time do you first hear {sound}?']},
        when_heard_cands, when_heard_negs),
    Family('seen_at', 1, 'class', 'V', ('llp', 'unav100'), {
        'default': ['What is on screen at {t} s?', 'At {t} s, what can you see in the video?'],
        'unav100': ['At {t} s, what on screen is making a sound?', 'What can you both see and hear at {t} s?']},
        seen_at_cands, seen_at_negs),
    Family('visible_ever', 1, 'yesno', None, ('llp', 'vggsounder'), {
        'default': ['You can hear {sound} in this clip. [Is|Are:seen] {seen} ever shown on screen?',
                    '[Does|Do:seen] {seen} appear on screen at any point in the clip?']},
        visible_ever_cands, visible_ever_negs),
    Family('where_sounding', 1, 'position', None, ('avsbench_ms3', 'ava'), {
        'default': ['Where in the frame is the thing making the sound: left, centre or right?',
                    'Which part of the frame does the sound come from: left, centre or right?'],
        'ava': ['Who is speaking in this clip: the person on the left, in the centre or on the right?',
                'Where is the person who is talking: left, centre or right?']},
        where_sounding_cands, where_sounding_negs),
    Family('seen_when_heard', 2, 'class', 'V', ('llp', 'unav100'), {
        'default': ['What is on screen when you hear {sound} for the {ord} time?',
                    'When {sound} [is|are:sound] heard for the {ord} time, what can you see?']},
        seen_when_heard_cands, seen_when_heard_negs, seen_when_heard_prior),
    Family('heard_when_appears', 2, 'class', 'A', ('llp', 'unav100'), {
        'default': ['What do you hear when {seen} first [appears|appear:seen] on screen?',
                    'At the moment {seen} first [comes|come:seen] into view, what sound can you hear?']},
        heard_when_appears_cands, heard_when_appears_negs, heard_when_appears_prior),
    Family('heard_visible', 2, 'yesno', None, ('llp', 'urbansas'), {
        'default': ['When you hear {sound} for the {ord} time, is [its|their:sound] source visible on screen?',
                    'The {ord} time you hear {sound}, can you see what is making the sound?'],
        'urbansas': ['Is the {ord} vehicle you hear visible on screen while you hear it?',
                     'Can you see the {ord} vehicle that you hear while it is heard?']},
        heard_visible_cands, heard_visible_negs),
    Family('source_at_t', 2, 'position', None, ('ava', 'avsbench_ms3', 'urbansas'), {
        'default': ['At {t} s, where in the frame is the thing making the sound: left, centre or right?'],
        'ava': ['Who is speaking at {t} s: the person on the left, in the centre or on the right?',
                'At {t} s, where is the person who is talking: left, centre or right?'],
        'urbansas': ['At {t} s, where is the vehicle you hear: left, centre, right, or off-screen?',
                     'Where is the vehicle making the sound at {t} s: left, centre, right, or off-screen?']},
        source_at_t_cands, source_at_t_negs),
    Family('cross_order', 2, 'order', None, ('llp', 'urbansas', 'unav100'), {
        'default': ['Do you first hear {sound_x} before or after {seen_y} first [appears|appear:seen_y] on screen?',
                    'Relative to when {seen_y} first [appears|appear:seen_y] on screen, [is|are:sound_x] {sound_x} first heard '
                    'before or after?']},
        cross_order_cands, cross_order_negs),
    Family('next_source_pos', 3, 'position', None, ('ava', 'urbansas'), {
        'ava': ['After the person {p} first stops talking, which other person is the next to start talking: the '
                'person on the left, in the centre or on the right?',
                'Once the person {p} finishes speaking for the first time, where is the next other person to '
                'speak: left, centre or right?'],
        'urbansas': ['After you first hear {sound}, where is the vehicle that makes the next sound you hear: '
                     'left, centre, right, or off-screen?',
                     'You first hear {sound}. Where is the source of the next vehicle sound: left, centre, right, '
                     'or off-screen?']},
        next_source_pos_cands, next_source_pos_negs),
    Family('count_heard_not_seen', 3, 'count', None, ('llp', 'urbansas', 'vggsounder'), {
        'default': ['How many different kinds of sound do you hear whose source never appears on screen?',
                    'Count the kinds of sound in this clip that are heard but never seen. How many are there?'],
        'urbansas': ['How many of the vehicle sounds you hear come from vehicles that are not on screen?',
                     'How many times do you hear a vehicle that you cannot see while you hear it?']},
        count_cands, count_negs),
    Family('same_source_first_last', 3, 'yesno', None, ('ava',), {
        'ava': ['Is the person who speaks first also the person who speaks last?',
                'Does the same person speak both first and last in this clip?']},
        same_source_cands, same_source_negs),
    Family('between_events', 3, 'class', 'V', ('llp', 'unav100'), {
        'default': ['After {sound_x} [stops|stop:sound_x] and before {sound_y} [starts|start:sound_y], what is shown on screen?',
                    'What can you see between the end of {sound_x} and the start of {sound_y}?'],
        'unav100': ['Between the end of {sound_x} and the start of {sound_y}, what other event can you see and hear?',
                    'What happens on screen after {sound_x} [stops|stop:sound_x] and before {sound_y} '
                    '[begins|begin:sound_y]?']},
        between_cands, between_negs),
    Family('count_occurrences', 3, 'count', None, ('llp', 'unav100'), {
        'default': ['How many separate times do you hear {sound} while [its|their:sound] source is on screen?',
                    'Count the times {sound} [is|are:sound] both heard and seen in this clip.']},
        count_occ_cands, count_occ_negs),
    Family('after_ends', 3, 'class', 'V', ('llp', 'unav100'), {
        'default': ['When {sound} first [stops|stop:sound], what do you see making the next sound?',
                    'Right after {sound} first [ends|end:sound], what is the next thing you both hear and see?']},
        after_ends_cands, after_ends_negs),
]
BY_NAME = {f.name: f for f in FAMILIES}
