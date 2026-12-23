"""Our own held-out split (user decision 2026-12-16, evening): every labelled clip of every source goes into one pool,
and about `frac` of it is held out by group, so that clips from one video, movie or location never sit on both sides.

Groups:
  YouTube-based sources (LLP, VGGSounder, AVSBench, UnAV-100): the 11-character YouTube id, shared across sources
      (UnAV-100 videos are untrimmed VGGSound videos, so the same video can appear in several sources).
      Held out if crc32('<seed>:<id>') / 2^32 < frac: the same decision for that video in every source.
  AVA-ActiveSpeaker: the movie; Urbansas: the recording location. Few, large groups, so they are shuffled with
      random.Random(seed) per source and held out until >= frac of that source's clips are.
The dataset's own split stays in Table.src_split.
"""
from __future__ import annotations

import random
import zlib
from collections import defaultdict

from .schema import Table

YOUTUBE_SOURCES = ('llp', 'vggsounder', 'avsbench_s4', 'avsbench_ms3', 'unav100')


def group_key(tb: Table) -> str:
    if tb.source in YOUTUBE_SOURCES:
        return 'yt:' + tb.clip[:11]
    if tb.source == 'ava':
        return 'ava:' + tb.meta['movie']
    if tb.source == 'urbansas':
        return 'urbansas:' + tb.meta['location_id']
    raise KeyError(tb.source)


def assign(tables: list[Table], frac: float = 0.2, seed: int = 0) -> dict:
    """Sets tb.split to 'train' or 'test' in place; returns {'groups': {key: split}, 'stats': per-source counts}."""
    groups: dict[str, str] = {}
    by_source = defaultdict(list)
    for tb in tables:
        by_source[tb.source].append(tb)
    for src, tabs in sorted(by_source.items()):
        if src in YOUTUBE_SOURCES:
            for tb in tabs:
                k = group_key(tb)
                groups[k] = 'test' if zlib.crc32(f'{seed}:{k}'.encode()) / 2 ** 32 < frac else 'train'
        else:
            size = defaultdict(int)
            for tb in tabs:
                size[group_key(tb)] += 1
            keys = sorted(size)
            random.Random(seed).shuffle(keys)
            held = 0
            for k in keys:
                groups[k] = 'test' if held < frac * len(tabs) else 'train'
                held += size[k] if groups[k] == 'test' else 0
    stats = {}
    for src, tabs in sorted(by_source.items()):
        for tb in tabs:
            tb.split = groups[group_key(tb)]
        n_test = sum(tb.split == 'test' for tb in tabs)
        stats[src] = {'clips': len(tabs), 'test': n_test, 'test_frac': round(n_test / len(tabs), 3),
                      'groups': len({group_key(tb) for tb in tabs})}
    return {'frac': frac, 'seed': seed, 'stats': stats, 'groups': dict(sorted(groups.items()))}
