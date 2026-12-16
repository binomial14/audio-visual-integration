"""Event-table schema: what is heard and what is seen in one clip, with times, positions and sound-to-source links.

One table per clip. Built from labels only (converters.py); question programs (ops.py, families.py) read nothing else.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

OFFSCREEN = 'off-screen'  # Event.src value: the sound's source is not on screen while it is heard
POSITIONS = ('left', 'centre', 'right')


@dataclass
class Event:
    id: str                   # unique within the table, e.g. 'a3' (heard) or 'v1' (seen)
    stream: str               # 'A' = heard, 'V' = seen
    cls: str                  # normalised class id (vocab.py)
    start: float | None       # seconds from clip start; None for clip-level labels (VGGSounder)
    end: float | None
    src: str | None = None    # A only: id of the visible source event, OFFSCREEN, or None (unknown / ambiguous)
    pos: str | None = None    # V only: 'left' | 'centre' | 'right' when stable over the whole event, else None
    track: list | None = None  # V only: [[t, cx]] samples, cx in 0..1 (None when ambiguous at t)
    reliable: bool = True     # False when the source marks the label as unreliable (e.g. Urbansas non-identifiable)
    note: str | None = None


@dataclass
class Table:
    id: str                   # '<source>/<clip>'
    source: str               # llp | ava | avsbench_s4 | avsbench_ms3 | urbansas | vggsounder
    split: str                # 'train' (train pool) | 'test' (held-out pool)
    src_split: str            # the dataset's own split name
    clip: str
    media: dict               # {'video': path, 'audio': path or None}
    duration: float
    events: list[Event]
    closed: dict              # {'A': bool, 'V': bool}: labels exhaustive over the source vocabulary for that stream
    meta: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> 'Table':
        d = dict(d)
        d['events'] = [Event(**e) for e in d['events']]
        return cls(**d)

    def stream(self, s: str) -> list[Event]:
        return [e for e in self.events if e.stream == s]

    def get(self, eid: str) -> Event:
        for e in self.events:
            if e.id == eid:
                return e
        raise KeyError(eid)


def pos_bin(cx: float, margin: float = 0.0) -> str | None:
    """Thirds of the frame width. Returns None when cx lies within `margin` of a boundary."""
    if cx < 1 / 3 - margin:
        return 'left'
    if cx > 2 / 3 + margin:
        return 'right'
    if 1 / 3 + margin < cx < 2 / 3 - margin:
        return 'centre'
    return None
