"""Parse a short generated answer into an option slot (multiple choice) or yes / no.

Multiple choice, in this order (first rule that fires wins):
  1. the whole reply is one letter, optionally wrapped or punctuated: "B", "b", "B.", "(B)", "**B**", "[B]", "B)"
  2. the reply starts with an upper-case letter followed by a delimiter: "B. text", "B) text", "(B) text", "B: text",
     "B, text", "B\n..." (not "A red ball": an upper-case letter followed by a space and a word is not taken)
  3. an explicit answer phrase: "The answer is B", "Answer: (C)", "option D", "choice: A"
  4. the reply is, or starts with, an option's text, compared case- and punctuation-insensitively ("red" -> the slot
     showing "red"; the longest such option); a reply naming two options ("red or blue") is not parsed
Letters beyond the k shown options are rejected. Anything else (refusals such as "I cannot hear the audio") is
unparsed, scored as wrong, and logged.

Yes / no: exactly one of the two words appears in the reply, ignoring case, punctuation and markdown ("yes or no" is
unparsed)."""
from __future__ import annotations

import re

LETTERS = "ABCDEFGH"
_WRAP = r"[\s\*\(\[\"'`]*"
_TAIL = r"[\s\*\)\]\.\:,;!\"'`]*"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.casefold()).strip()


def parse_mc(text: str, shown: list[str]) -> int | None:
    """The slot (0-based) the reply picks among the k shown option texts, or None."""
    k = len(shown)
    letters = LETTERS[:k]
    t = text.strip()
    m = re.fullmatch(_WRAP + r"([A-Ha-h])" + _TAIL, t)
    if m:
        L = m.group(1).upper()
        return letters.index(L) if L in letters else None
    m = re.match(_WRAP + r"([A-H])(?:[\)\]\.\:,;]|\*\*|\s*\n|$)", t)
    if m:
        return letters.index(m.group(1)) if m.group(1) in letters else None
    # keyword case-insensitive, letter upper-case only ("the answer is a red ball" is not A)
    m = re.search(r"(?i:\b(?:answer|option|choice)\b(?:\s+is)?)\s*[:\-]?\s*" + _WRAP + r"([A-H])\b", t)
    if m:
        return letters.index(m.group(1)) if m.group(1) in letters else None
    nt = _norm(t)
    if not nt:
        return None
    opts = [_norm(o) for o in shown]
    named = [j for j, o in enumerate(opts) if o and f" {o} " in f" {nt} "]
    if len(named) > 1 and not any(all(opts[j] in opts[i] for j in named) for i in named):
        return None  # names several options ("red or blue")
    exact = [j for j, o in enumerate(opts) if o and nt == o]
    if len(exact) == 1:
        return exact[0]
    starts = [j for j, o in enumerate(opts) if o and (nt + " ").startswith(o + " ")]
    # several options can start the reply when one extends another ("take celery" / "take celery stick"): the longest
    return max(starts, key=lambda j: len(opts[j])) if starts else None


def parse_yn(text: str) -> str | None:
    """'yes', 'no' or None."""
    found = {w for w in _norm(text).split() if w in ("yes", "no")}
    return found.pop() if len(found) == 1 else None
