"""Single-stream baseline sets (plan-finetune-v3b, decisions 2026-12-17): the same clips and event tables as v3b,
but questions, chains and answers that use only what is heard (audio-only, input = audio) or only what is seen
(vision-only, input = video frames). Their union is the "both perceptions, no joining" set (input = audio + video).

Every program runs on a stream-stripped copy of the clip's table (strip()), so it cannot read the other stream: the
audio-only table keeps only heard events (links to visible sources removed; Urbansas 'off-screen' sounds become a plain
'vehicle sound', because off-screen is a visual fact), the vision-only table only seen events.

Families (prefix a_ = audio-only, v_ = vision-only):
  depth 1: a_when, a_what_at, a_duration | v_when, v_what_at, v_duration
  depth 2: a_count, a_order, a_next     | v_where, v_count, v_order, v_next
  depth 3: a_between                     | v_between
"""
from __future__ import annotations

import random
from dataclasses import replace

from . import vocab
from .families import (Family, S, _flip, _keep_orientation, _ks, swap_pos, vocab_ord)  # noqa: F401
from .ops import Invalid, active, classes, min_gap, op_position, op_what_at, timed
from .schema import Table

SOURCES_A = ('llp', 'unav100', 'urbansas', 'ava')
SOURCES_V = ('llp', 'unav100', 'urbansas', 'ava')
INPUT = {'audio_only': 'a', 'vision_only': 'v', 'perception_union': 'av', 'text_only': 'none'}


def strip(tb: Table, stream: str) -> Table | None:
    """A copy of the table with only one stream's timed events (None if it has none)."""
    evs = []
    for e in tb.events:
        if e.stream != stream or e.start is None:
            continue
        if stream == 'A':
            e = replace(e, src=None, cls='vehicle sound' if e.cls == 'vehicle' else e.cls)
        evs.append(e)
    if not evs:
        return None
    return replace(tb, events=evs, closed={'A': tb.closed.get('A', False) if stream == 'A' else False,
                                           'V': tb.closed.get('V', False) if stream == 'V' else False},
                   meta={**tb.meta, 'stripped_to': stream})


def _classes(tb, st):
    return [c for c in classes(tb, st) if timed(tb, st, c)]


def _the(phrase: str) -> str:
    for a in ('a ', 'an '):
        if phrase.startswith(a):
            return 'the ' + phrase[len(a):]
    return phrase


def _phr(st: str, c: str) -> str:
    return vocab.heard(c) if st == 'A' else vocab.seen(c)


# ------------------------------------------------------------------------------------------------ builders
def when_cands(st):
    def f(tb):
        return [{'slots': {'sound': _phr(st, c), 'seen': _phr(st, c)}, 'key': c,
                 'program': [S('nth', st, stream=st, cls=c, k=1), S('start', None, ev='$0')]} for c in _classes(tb, st)]
    return f


def when_negs(st):
    def f(tb, cand, outs, rng):
        ev, t = outs
        n = []
        if len(timed(tb, st, cand['key'])) >= 2:
            n.append(('wrong_time', {0: {'args': {'k': 2}}}))
        t2 = t + 2 if t + 2 < tb.duration else t - 2
        if t2 >= 0:
            n.append(('slip', {1: {'out': t2}}))
        return n
    return f


def duration_cands(st):
    def f(tb):
        return [{'slots': {'sound': _phr(st, c), 'seen': _phr(st, c)}, 'key': c,
                 'program': [S('nth', st, stream=st, cls=c, k=1, strict=False), S('duration', None, ev='$0')]}
                for c in _classes(tb, st)]
    return f


def duration_negs(st):
    def f(tb, cand, outs, rng):
        ev, d = outs
        n = []
        evs = timed(tb, st, cand['key'])
        if len(evs) >= 2 and abs((evs[1].end - evs[1].start) - d) > 1:
            n.append(('wrong_time', {0: {'args': {'k': 2}}}))
        n.append(('slip', {1: {'out': d + 2 if d + 2 <= tb.duration else max(0.5, d - 2)}}))
        return n
    return f


def what_at_cands(st):
    def f(tb):
        return [{'slots': {'t': str(t)}, 'key': t, 'program': [S('what_at', st, stream=st, t=float(t))]}
                for t in range(1, int(tb.duration))]
    return f


def what_at_negs(st):
    def f(tb, cand, outs, rng):
        t, gold = cand['key'], outs[0]
        for t2 in sorted(range(1, int(tb.duration)), key=lambda x: (abs(x - t), x)):
            try:
                if abs(t2 - t) >= 2 and op_what_at(tb, st, float(t2)) != gold:
                    return [('wrong_time', {0: {'args': {'t': float(t2)}}})]
            except Invalid:
                continue
        return []
    return f


def count_cands(st):
    def f(tb):
        return [{'slots': {'sound': _phr(st, c), 'seen': _phr(st, c)}, 'key': c,
                 'program': [S('occurrences', st, stream=st, cls=c), S('count', None, items='$0')]}
                for c in _classes(tb, st)]
    return f


def count_negs(st):
    def f(tb, cand, outs, rng):
        occ, k = outs
        n = []
        first_half = [e for e in occ if e.start < tb.duration / 2]
        if 0 < len(first_half) < len(occ):
            n.append(('wrong_time', {0: {'out': first_half}}))  # stops paying attention half-way
        n.append(('slip', {1: {'out': k + 1 if k <= 1 else k + rng.choice([-1, 1])}}))
        return n
    return f


def order_cands(st):
    def f(tb):
        out = []
        cs = _classes(tb, st)
        for x in cs:
            for y in cs:
                if x != y and _keep_orientation(tb.clip + st, x, y):
                    out.append({'slots': {'sound_x': _phr(st, x), 'sound_y': _phr(st, y), 'seen_x': _phr(st, x),
                                          'seen_y': _phr(st, y)}, 'key': (x, y),
                                'program': [S('nth', st, stream=st, cls=x, k=1), S('nth', st, stream=st, cls=y, k=1),
                                            S('order', None, t1='$0.start', t2='$1.start')]})
        return out
    return f


def order_negs(st):
    def f(tb, cand, outs, rng):
        (x, y), (ex, ey, o) = cand['key'], outs
        n = []
        if len(timed(tb, st, x)) >= 2:
            n.append(('wrong_time', {0: {'args': {'k': -1}}}))
        n.append(('slip', {2: {'out': _flip(o)}}))
        return n
    return f


def next_cands(st):
    def f(tb):
        return [{'slots': {'sound': _phr(st, c), 'seen': _phr(st, c)}, 'key': c,
                 'program': [S('nth', st, stream=st, cls=c, k=1),
                             S('next_after', st, stream=st, t='$0.end', min_after=0, exclude='$0.id', exclude_cls=c),
                             S('class_of', None, ent='$1', stream=st)]} for c in _classes(tb, st)]
    return f


def next_negs(st):
    def f(tb, cand, outs, rng):
        cue, nxt, gold = outs
        n = []
        later = [e for e in timed(tb, st) if e.start > nxt.start and e.cls not in (gold, cue.cls)]
        if later:
            n.append(('wrong_time', {1: {'out': later[0]}}))
        earlier = [e for e in timed(tb, st) if e.end <= cue.start and e.cls not in (gold, cue.cls)]
        if earlier:
            n.append(('wrong_time', {1: {'out': earlier[-1]}}))
        return n
    return f


def between_cands(st):
    def f(tb):
        out = []
        firsts = {c: timed(tb, st, c)[0] for c in _classes(tb, st)}
        for x, ex in firsts.items():
            for y, ey in firsts.items():
                if x != y and ey.start - ex.end >= min_gap(tb):
                    out.append({'slots': {'sound_x': _phr(st, x), 'sound_y': _phr(st, y), 'seen_x': _phr(st, x),
                                          'seen_y': _phr(st, y)}, 'key': (x, y),
                                'program': [S('nth', st, stream=st, cls=x, k=1), S('nth', st, stream=st, cls=y, k=1),
                                            S('between', st, stream=st, t1='$0.end', t2='$1.start', exclude=[x, y])]})
        return out
    return f


def between_negs(st):
    def f(tb, cand, outs, rng):
        ex, ey, gold = outs
        outside = [e for e in timed(tb, st) if e.cls not in (gold, *cand['key']) and (e.end <= ex.end or e.start >= ey.start)]
        if not outside:
            return []
        o = min(outside, key=lambda e: (min(abs(e.end - ex.end), abs(e.start - ey.start)), e.id))
        return [('wrong_time', {2: {'out': o.cls}})]
    return f


def where_cands(tb):
    out = []
    for c in _classes(tb, 'V'):
        for t in range(1, int(tb.duration)):
            out.append({'slots': {'t': str(t), 'seen_the': _the(vocab.seen(c))}, 'key': (c, float(t)),
                        'program': [S('entity_at', 'V', stream='V', cls=c, t=float(t)),
                                    S('position', 'V', ent='$0', t=float(t))]})
    return out


def where_negs(tb, cand, outs, rng):
    (c, t), (ent, pos) = cand['key'], outs
    n = []
    for e in sorted(active(tb, 'V', t), key=lambda e: e.id):
        if e.id == ent.id:
            continue
        try:
            if op_position(tb, e, t) != pos:
                n.append(('wrong_source', {0: {'out': e}}))  # another thing on screen
                break
        except Invalid:
            continue
    n.append(('slip', {1: {'out': swap_pos(pos, rng)}}))
    return n


A_T = {  # templates; [singular|plural:slot] agrees with the slot (generate.fill)
    'when': ['When do you first hear {sound}?', 'At what time [is|are:sound] {sound} first heard?'],
    'what_at': ['What do you hear at {t} s?', 'Which sound can you hear at {t} s?'],
    'duration': ['For how long do you hear {sound} the first time?',
                 'The first time you hear {sound}, how many seconds [does|do:sound] it last?'],
    'count': ['How many separate times do you hear {sound}?', 'Count how many times {sound} [is|are:sound] heard.'],
    'order': ['Do you first hear {sound_x} before or after you first hear {sound_y}?',
              'Relative to when you first hear {sound_y}, [is|are:sound_x] {sound_x} first heard before or after?'],
    'next': ['After {sound} first [stops|stop:sound], what is the next sound you hear?',
             'Just after {sound} first [ends|end:sound], which sound comes next?'],
    'between': ['What do you hear between the end of {sound_x} and the start of {sound_y}?',
                'After {sound_x} [stops|stop:sound_x] and before {sound_y} [starts|start:sound_y], which other sound '
                'do you hear?'],
}
V_T = {
    'when': ['When [does|do:seen] {seen} first appear on screen?', 'At what time [is|are:seen] {seen} first visible?'],
    'what_at': ['What is on screen at {t} s?', 'At {t} s, what can you see?'],
    'duration': ['For how long [is|are:seen] {seen} on screen the first time?',
                 'How many seconds [does|do:seen] {seen} stay on screen the first time?'],
    'count': ['How many separate times [does|do:seen] {seen} appear on screen?',
              'Count how many times {seen} [comes|come:seen] into view.'],
    'order': ['[Does|Do:seen_x] {seen_x} first appear on screen before or after {seen_y} first [appears|appear:seen_y]?',
              'Relative to when {seen_y} first [appears|appear:seen_y], [does|do:seen_x] {seen_x} first appear before '
              'or after?'],
    'next': ['After {seen} first [leaves|leave:seen] the screen, what appears next?',
             'Once {seen} [is|are:seen] first gone from the screen, what is the next thing to appear?'],
    'between': ['What is shown between the moment {seen_x} [leaves|leave:seen_x] the screen and the moment {seen_y} '
                'first [appears|appear:seen_y]?',
                'After {seen_x} [disappears|disappear:seen_x] and before {seen_y} first [appears|appear:seen_y], what '
                'can you see?'],
    'where': ['At {t} s, where is {seen_the} on screen: left, centre or right?',
              'Where in the frame is {seen_the} at {t} s: left, centre or right?'],
}

AUDIO_FAMILIES = [
    Family('a_when', 1, 'time', None, SOURCES_A, {'default': A_T['when']}, when_cands('A'), when_negs('A')),
    Family('a_what_at', 1, 'class', 'A', ('llp', 'unav100'), {'default': A_T['what_at']}, what_at_cands('A'),
           what_at_negs('A')),
    Family('a_duration', 1, 'time', None, SOURCES_A, {'default': A_T['duration']}, duration_cands('A'),
           duration_negs('A')),
    Family('a_count', 2, 'count', None, SOURCES_A, {'default': A_T['count']}, count_cands('A'), count_negs('A')),
    Family('a_order', 2, 'order', None, ('llp', 'unav100', 'urbansas'), {'default': A_T['order']}, order_cands('A'),
           order_negs('A')),
    Family('a_next', 2, 'class', 'A', ('llp', 'unav100', 'urbansas'), {'default': A_T['next']}, next_cands('A'),
           next_negs('A')),
    Family('a_between', 3, 'class', 'A', ('llp', 'unav100'), {'default': A_T['between']}, between_cands('A'),
           between_negs('A')),
]
VISION_FAMILIES = [
    Family('v_when', 1, 'time', None, ('llp', 'unav100', 'urbansas'), {'default': V_T['when']}, when_cands('V'),
           when_negs('V')),
    Family('v_what_at', 1, 'class', 'V', ('llp', 'unav100', 'urbansas'), {'default': V_T['what_at']},
           what_at_cands('V'), what_at_negs('V')),
    Family('v_duration', 1, 'time', None, ('llp', 'unav100', 'urbansas'), {'default': V_T['duration']},
           duration_cands('V'), duration_negs('V')),
    Family('v_where', 2, 'position', None, ('urbansas', 'ava'), {'default': V_T['where']}, where_cands, where_negs),
    Family('v_count', 2, 'count', None, ('llp', 'unav100', 'urbansas'), {'default': V_T['count']}, count_cands('V'),
           count_negs('V')),
    Family('v_order', 2, 'order', None, ('llp', 'unav100', 'urbansas'), {'default': V_T['order']}, order_cands('V'),
           order_negs('V')),
    Family('v_next', 2, 'class', 'V', ('llp', 'unav100', 'urbansas'), {'default': V_T['next']}, next_cands('V'),
           next_negs('V')),
    Family('v_between', 3, 'class', 'V', ('llp', 'unav100'), {'default': V_T['between']}, between_cands('V'),
           between_negs('V')),
]
SINGLE_BY_NAME = {f.name: f for f in AUDIO_FAMILIES + VISION_FAMILIES}


def sample_train(items: list[dict], target: int, seed: int) -> dict:
    """Keep at most `target` kept train items (uniform random, seed); held-out items are left as they are."""
    rng = random.Random(seed)
    train = sorted((it for it in items if it['kept'] and it['split'] == 'train'), key=lambda x: x['id'])
    keep = set(it['id'] for it in (train if len(train) <= target else rng.sample(train, target)))
    for it in train:
        if it['id'] not in keep:
            it['kept'], it['discard_reason'] = False, 'size_sample'
    return {'train_pool': len(train), 'train_kept': len(keep), 'target': target, 'short': len(train) < target}
