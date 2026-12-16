"""Short closed-form answers: rendering, accepted answers and the scorer (normalised exact match, +-1 s for times).

Answer types:
  time      seconds; shown '3 s'; correct if |pred - gold| <= TIME_TOL
  class     a class phrase; correct if the normalised prediction equals a normalised synonym of the class
  position  left / centre / right / off-screen
  yesno     yes / no
  count     a small integer 0-5 (digits or words)
  order     before / after
"""
from __future__ import annotations

import re

from . import vocab
from .schema import OFFSCREEN

TIME_TOL = 1.0
NUM_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
ARTICLES = {'a', 'an', 'the'}
POS_WORDS = {'left': 'left', 'right': 'right', 'centre': 'centre', 'center': 'centre', 'middle': 'centre',
             'offscreen': OFFSCREEN, 'off-screen': OFFSCREEN, 'off screen': OFFSCREEN, 'not visible': OFFSCREEN,
             'not on screen': OFFSCREEN}


def fmt_t(t: float) -> str:
    """Seconds rounded to 0.5 s: 3 -> '3', 3.5 -> '3.5'."""
    t = round(t * 2) / 2
    return str(int(t)) if t == int(t) else f'{t:.1f}'


def render(atype: str, value, stream: str | None = None) -> str:
    """Canonical answer string for a value of the given type. stream picks the class phrase (heard / seen)."""
    if atype == 'time':
        return f'{fmt_t(value)} s'
    if atype == 'class':
        if value == 'vehicle' and stream == 'A':
            return 'an off-screen vehicle'
        return vocab.heard(value) if stream == 'A' else vocab.seen(value)
    if atype == 'count':
        return str(int(value))
    return str(value)  # position, yesno, order


def accepted(atype: str, value, stream: str | None = None) -> list[str]:
    """Answers the scorer accepts (shown in the item; the scorer itself is type-aware)."""
    if atype == 'time':
        return [fmt_t(value), f'{fmt_t(value)} s', f'{fmt_t(value)} seconds']
    if atype == 'class':
        out = [render(atype, value, stream)] + vocab.synonyms(value)
        if value == 'vehicle':
            out += ['off-screen vehicle', 'vehicle off screen', 'unseen vehicle']
        return list(dict.fromkeys(out))
    if atype == 'count':
        v = int(value)
        return [str(v)] + ([NUM_WORDS[v]] if v < len(NUM_WORDS) else [])
    if atype == 'position':
        if value == OFFSCREEN:
            return [OFFSCREEN, 'offscreen', 'off screen', 'not visible', 'not on screen']
        if value == 'centre':
            return ['centre', 'in the centre', 'center', 'middle']
        return [value, f'on the {value}', f'{value} side']
    return [str(value)]


def normalize(s: str) -> str:
    s = s.strip().lower()
    m = list(re.finditer(r'answer\s*[:\-]\s*', s))
    if m:  # take what follows the last "Answer:" (chains end with it)
        s = s[m[-1].end():]
    s = s.split('\n')[0]
    s = re.sub(r'[^\w\s\-\.]', ' ', s)
    s = re.sub(r'\.(?!\d)', ' ', s)  # drop full stops, keep decimal points
    words = [w for w in s.split() if w not in ARTICLES]
    return ' '.join(words)


def _number(s: str) -> float | None:
    m = re.search(r'-?\d+(?:\.\d+)?', s)
    if m:
        return float(m.group())
    for i, w in enumerate(NUM_WORDS):
        if re.search(rf'\b{w}\b', s):
            return float(i)
    return None


def _position(s: str) -> str | None:
    hits = {v for k, v in POS_WORDS.items() if re.search(rf'(?<![\w-]){re.escape(k)}(?![\w-])', s)}
    if OFFSCREEN in hits:
        return OFFSCREEN
    return hits.pop() if len(hits) == 1 else None


def score(pred: str, atype: str, gold, gold_accepted: list[str] | None = None) -> bool:
    """True if `pred` is a correct answer. gold is the raw value (time float, count int, class id or string)."""
    p = normalize(pred)
    if atype == 'time':
        x = _number(p)
        return x is not None and abs(x - float(gold)) <= TIME_TOL
    if atype == 'count':
        x = _number(p)
        return x is not None and int(x) == int(gold) and x == int(x)
    if atype == 'position':
        return _position(p) == gold
    if atype == 'yesno':
        w = p.split()
        return bool(w) and w[0] in ('yes', 'no') and w[0] == gold
    if atype == 'order':
        hits = {w for w in ('before', 'after') if re.search(rf'\b{w}\b', p)}
        return hits == {gold}
    acc = gold_accepted or accepted(atype, gold)
    return p in {normalize(a) for a in acc}
