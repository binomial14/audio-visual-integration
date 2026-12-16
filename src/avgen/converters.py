"""Labels -> event tables, one converter per source. Paths come from the data root (AV_DATA_ROOT).

The LLP, AVSBench S4 and AVA logic follows this project's earlier converter (trials/annot_reason/timelines.py, original
code for the av-integration project), extended with positions, links and splits.

Source    | heard (A)                         | seen (V)                                | link A -> V             | split
LLP       | per-second audio events, 25 cls   | per-second visual events, 25 cls        | same class, >=80% overlap; none -> off-screen | val -> train, test -> test
AVA-AS    | speech runs of each face (SPEAKING_AUDIBLE, >= 0.5 s) | faces (>= 60% of the window), stable left/centre/right | the speaking face | train movies -> train, val movies -> test
AVSBench S4 | the category, whole clip        | the sounding object's mask: position (train: frame 1 only) | the object | train -> train, test -> test (val unused)
AVSBench MS3 | 'a sound', whole clip (class not labelled) | binary mask per second: position when one blob | the mask | train -> train, test -> test (val unused)
Urbansas  | vehicle events incl. off-screen   | vehicle tracks (2 fps boxes), position per frame | same class, unique overlapping track (heuristic) | held-out locations -> test (split_urbansas)
VGGSounder | labels with modality A or AV (no times) | labels with modality V or AV        | AV -> same label; A -> off-screen | test only
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

from . import vocab
from .schema import OFFSCREEN, Event, Table, pos_bin

POS_MARGIN = 0.04


def _runs(secs: list[int]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s in sorted(set(secs)):
        if out and out[-1][1] == s:
            out[-1][1] = s + 1
        else:
            out.append([s, s + 1])
    return [tuple(r) for r in out]


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _sample(ids: list, n: int | None, rng: random.Random) -> list:
    ids = sorted(ids)
    if n is None or n >= len(ids):
        return ids
    return sorted(rng.sample(ids, n))


# ------------------------------------------------------------------------------------------------ LLP
def llp(root: Path, n_per_split: int | None = None, seed: int = 0) -> list[Table]:
    d = root / 'llp' / 'hf'
    split = {}
    for name, sp in (('AVVP_val_pd.csv', 'val'), ('AVVP_test_pd.csv', 'test')):
        for r in csv.DictReader(open(d / name), delimiter='\t'):
            split[r['filename']] = sp
    ev = {'A': defaultdict(lambda: defaultdict(list)), 'V': defaultdict(lambda: defaultdict(list))}
    for name, m in (('AVVP_eval_audio.csv', 'A'), ('AVVP_eval_visual.csv', 'V')):
        for r in csv.DictReader(open(d / name), delimiter='\t'):
            for lab in r['event_labels'].split(','):
                ev[m][r['filename']][vocab.llp_class(lab)] += list(range(int(r['onset']), int(r['offset'])))
    rng = random.Random(seed)
    out = []
    for sp in ('val', 'test'):
        fns = [f for f, s in split.items() if s == sp and (d / 'videos' / f'{f[:11]}.mp4').exists()]
        for fn in _sample(fns, n_per_split, rng):
            V = [Event(f'v{i}', 'V', c, float(a), float(b)) for i, (c, a, b) in enumerate(
                sorted(((c, a, b) for c, secs in ev['V'][fn].items() for a, b in _runs(secs)), key=lambda x: (x[1], x[0])))]
            A = []
            for i, (c, a, b) in enumerate(sorted(((c, a, b) for c, secs in ev['A'][fn].items() for a, b in _runs(secs)),
                                                 key=lambda x: (x[1], x[0]))):
                ov = [(_overlap(a, b, v.start, v.end), v.id) for v in V if v.cls == c]
                best = max(ov, default=(0.0, None))
                src = best[1] if best[0] >= 0.8 * (b - a) else (OFFSCREEN if best[0] == 0 else None)
                A.append(Event(f'a{i}', 'A', c, float(a), float(b), src=src))
            out.append(Table(f'llp/{fn}', 'llp', 'train' if sp == 'val' else 'test', sp, fn,
                             {'video': str(d / 'videos' / f'{fn[:11]}.mp4'), 'audio': None}, 10.0, A + V,
                             {'A': True, 'V': True}, {'vocab': 'LLP 25 classes'}))
    return out


# ------------------------------------------------------------------------------------------------ AVA-ActiveSpeaker
def ava(root: Path, n_per_split: int | None = None, seed: int = 0, win: float = 10.0, present: float = 0.6) -> list[Table]:
    """Windows = the clips already cut to <root>/ava_activespeaker/clips/<movie>_<start>.mp4 (10 s)."""
    d = root / 'ava_activespeaker'
    movie_split = {}
    for sub, sp in (('ava_activespeaker_train_v1.0', 'train'), ('ava_activespeaker_test_v1.0', 'val')):
        for c in (d / 'ann' / sub).glob('*-activespeaker.csv'):
            movie_split[c.name.replace('-activespeaker.csv', '')] = (sp, c)
    wins = defaultdict(list)
    for p in (d / 'clips').glob('*.mp4'):
        mid, _, st = p.stem.rpartition('_')
        if mid in movie_split:
            wins[movie_split[mid][0]].append((mid, float(st), p))
    rng = random.Random(seed)
    out = []
    for sp in ('train', 'val'):
        chosen = _sample(wins[sp], n_per_split, rng)
        by_movie = defaultdict(list)
        for w in chosen:
            by_movie[w[0]].append(w)
        for mid, ws in sorted(by_movie.items()):
            rows = defaultdict(list)
            for r in csv.reader(open(movie_split[mid][1])):
                rows[r[7]].append((float(r[1]), *map(float, r[2:6]), r[6]))
            for _, w0, path in ws:
                t = _ava_window(mid, w0, win, rows, present)
                if t is not None:
                    t.split, t.src_split = ('train' if sp == 'train' else 'test'), sp
                    t.media = {'video': str(path), 'audio': None}
                    out.append(t)
    return out


def _ava_window(mid, w0, win, rows, present) -> Table | None:
    grid = sorted({x[0] for v in rows.values() for x in v if w0 <= x[0] < w0 + win})
    if not grid:
        return None
    V, A, notes = [], [], []
    ents = sorted((e, [x for x in v if w0 <= x[0] < w0 + win]) for e, v in rows.items())
    ents = [(e, vv) for e, vv in ents if vv]
    j = 0
    for e, vv in ents:
        if len(vv) < present * len(grid):
            if any(x[5] == 'SPEAKING_AUDIBLE' for x in vv):
                notes.append(f'speech from a face visible < {present:.0%} of the window dropped ({e})')
            continue
        cxs = [(x[1] + x[3]) / 2 for x in vv]
        bins = [pos_bin(c, POS_MARGIN) for c in cxs]
        top = max(set(bins), key=bins.count)
        pos = top if top is not None and bins.count(top) >= 0.9 * len(bins) else None
        vid = f'v{j}'
        j += 1
        V.append(Event(vid, 'V', 'person', round(vv[0][0] - w0, 2), round(vv[-1][0] - w0, 2), pos=pos,
                       track=[[round(x[0] - w0, 2), round(c, 3)] for x, c in zip(vv[::6], cxs[::6])], note=e))
        cur = None
        segs = []
        for x in vv:
            if x[5] == 'SPEAKING_AUDIBLE':
                if cur and x[0] - cur[1] <= 0.2:
                    cur[1] = x[0]
                else:
                    if cur:
                        segs.append(cur)
                    cur = [x[0], x[0]]
        if cur:
            segs.append(cur)
        for s0, s1 in segs:
            if s1 - s0 >= 0.5:
                A.append((round(s0 - w0, 2), round(s1 - w0, 2), vid))
    A = [Event(f'a{i}', 'A', 'speech', a, b, src=v) for i, (a, b, v) in enumerate(sorted(A))]
    if len(V) < 1:
        return None
    # off-screen speech is not annotated, so A is never closed; speech_complete = no on-screen speaker was dropped
    meta = {'movie': mid, 'window': [w0, w0 + win], 'speech_complete': not notes}
    if notes:
        meta['notes'] = notes
    return Table(f'ava/{mid}_{w0:.2f}', 'ava', '', '', f'{mid}_{w0:.2f}', {}, win, A + V,
                 {'A': False, 'V': False}, meta)


# ------------------------------------------------------------------------------------------------ AVSBench
def _mask_info(png: Path) -> dict | None:
    """Centroid and number of blobs (connected components covering >= 1% of the frame)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    m = np.asarray(Image.open(png).convert('L')) > 127
    if not m.any():
        return None
    lab, n = ndimage.label(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1)) / m.size
    ys, xs = np.nonzero(m)
    return {'cx': float(xs.mean()) / m.shape[1], 'area': float(m.mean()), 'blobs': int((sizes >= 0.01).sum())}


def avsbench_s4(root: Path, n_per_split: int | None = None, seed: int = 0) -> list[Table]:
    base = root / 'avsbench' / 'ex' / 's4_data' / 's4_data'
    meta = list(csv.DictReader(open(root / 'avsbench' / 'hf_unfazed' / 's4_meta_data.csv')))
    rng = random.Random(seed)
    out = []
    for sp in ('train', 'test'):
        rows = [r for r in meta if r['split'] == sp and (base / 'raw_videos' / sp / r['category'] / f"{r['name']}.mp4").exists()]
        for r in _sample([tuple(sorted(x.items())) for x in rows], n_per_split, rng):
            r = dict(r)
            name, cat = r['name'], r['category']
            infos = []
            for k in range(1, 6):
                png = base / 'gt_masks' / sp / cat / name / f'{name}_{k}.png'
                if png.exists():
                    infos.append((k - 1, _mask_info(png)))
            infos = [(k, i) for k, i in infos if i]
            if not infos:
                continue
            c = vocab.s4_class(cat)
            bins = {pos_bin(i['cx'], POS_MARGIN) if i['blobs'] == 1 else None for _, i in infos}
            pos = bins.pop() if len(bins) == 1 else None
            v = Event('v0', 'V', c, 0.0, 5.0, pos=pos, track=[[k + 0.5, round(i['cx'], 3)] for k, i in infos],
                      note=f'{len(infos)} annotated frame(s)')
            a = Event('a0', 'A', c, 0.0, 5.0, src='v0')
            out.append(Table(f'avsbench_s4/{name}', 'avsbench_s4', sp, sp, name,
                             {'video': str(base / 'raw_videos' / sp / cat / f'{name}.mp4'),
                              'audio': str(base / 'audio_wav' / sp / cat / f'{name}.wav')}, 5.0, [a, v],
                             {'A': False, 'V': False}, {'category': cat, 'masked_frames': len(infos)}))
    return out


def avsbench_ms3(root: Path, n_per_split: int | None = None, seed: int = 0) -> list[Table]:
    base = root / 'avsbench' / 'ex' / 'Multi-sources' / 'Multi-sources'
    meta = list(csv.DictReader(open(base / 'ms3_meta_data.csv')))
    rng = random.Random(seed)
    out = []
    for sp in ('train', 'test'):
        vids = [r['video_id'] for r in meta if r['split'] == sp and (base / 'ms3_data' / 'raw_videos' / f"{r['video_id']}.mp4").exists()]
        for vid in _sample(vids, n_per_split, rng):
            track = []
            for k in range(1, 6):
                png = base / 'ms3_data' / 'gt_masks' / sp / vid / f'{vid}_{k}.png'
                i = _mask_info(png) if png.exists() else None
                track.append([k - 0.5, round(i['cx'], 3) if i and i['blobs'] == 1 else None])
            bins = {pos_bin(cx, POS_MARGIN) if cx is not None else None for _, cx in track}
            pos = bins.pop() if len(bins) == 1 else None
            v = Event('v0', 'V', 'sounding object', 0.0, 5.0, pos=pos, track=track,
                      note='binary mask of all sounding objects; None where several blobs or empty')
            a = Event('a0', 'A', 'sounding object', 0.0, 5.0, src='v0')
            out.append(Table(f'avsbench_ms3/{vid}', 'avsbench_ms3', sp, sp, vid,
                             {'video': str(base / 'ms3_data' / 'raw_videos' / f'{vid}.mp4'),
                              'audio': str(base / 'ms3_data' / 'audio_wav' / sp / f'{vid}.wav')}, 5.0, [a, v],
                             {'A': False, 'V': False}, {}))
    return out


# ------------------------------------------------------------------------------------------------ Urbansas
def split_urbansas(rows: list[dict], test_frac: float = 0.2, seed: int = 0) -> dict[str, str]:
    """Held-out locations: within each subset (TAU, MAVD), shuffle locations with random.Random(seed) and move whole
    locations to test until >= test_frac of that subset's clips are held out. Returns location_id -> split."""
    clips = defaultdict(set)
    subset = {}
    for r in rows:
        clips[r['location_id']].add(r['filename'])
        subset[r['location_id']] = r['subset']
    rng = random.Random(seed)
    out = {}
    for sub in sorted(set(subset.values())):
        locs = sorted(l for l in clips if subset[l] == sub)
        rng.shuffle(locs)
        total = sum(len(clips[l]) for l in locs)
        held = 0
        for l in locs:
            if held < test_frac * total:
                out[l] = 'test'
                held += len(clips[l])
            else:
                out[l] = 'train'
    return out


def urbansas(root: Path, n_per_split: int | None = None, seed: int = 0) -> tuple[list[Table], dict]:
    d = root / 'urbansas' / 'extracted'
    vrows = list(csv.DictReader(open(d / 'annotations' / 'video_annotations.csv')))
    arows = list(csv.DictReader(open(d / 'annotations' / 'audio_annotations.csv')))
    loc_split = split_urbansas(vrows, seed=seed)
    clip_loc = {r['filename']: r['location_id'] for r in vrows}
    clip_meta = {r['filename']: {k: r[k] for k in ('city', 'location_id', 'night', 'subset')} for r in vrows}
    vby, aby = defaultdict(list), defaultdict(list)
    for r in vrows:
        if int(r['class_id']) >= 0:
            vby[r['filename']].append(r)
    for r in arows:
        aby[r['filename']].append(r)
    videos = {p.stem: p for p in d.glob('video_24fps_*/*.mp4') if not p.name.startswith('._')}
    rng = random.Random(seed)
    out = []
    for sp in ('train', 'test'):
        fns = [f for f in clip_loc if loc_split[clip_loc[f]] == sp and f in videos]
        for fn in _sample(fns, n_per_split, rng):
            tracks = defaultdict(list)
            for r in vby[fn]:
                tracks[int(r['track_id'])].append(r)
            V = []
            for tid, rs in sorted(tracks.items()):
                rs.sort(key=lambda r: float(r['time']))
                labs = [r['label'] for r in rs]
                c = vocab.URBANSAS[max(set(labs), key=labs.count)]
                tr = [[float(r['time']), round((float(r['x']) + float(r['w']) / 2) / 1280, 3)] for r in rs]
                V.append(Event(f'v{tid}', 'V', c, float(rs[0]['time']), float(rs[-1]['time']) + 0.5, track=tr,
                               note=f'occluded in {sum(1 for r in rs if float(r["visibility"]) == 0)}/{len(rs)} frames'))
            A = []
            for i, r in enumerate(sorted((r for r in aby[fn] if int(r['class_id']) >= 0),
                                         key=lambda r: (float(r['start']), r['label']))):
                c = vocab.URBANSAS[r['label']]
                a, b = float(r['start']), float(r['end'])
                if c == 'vehicle':
                    src = OFFSCREEN
                else:  # heuristic link: the unique track of the same class covering >= 50% of the sound
                    m = [v for v in V if v.cls == c and _overlap(a, b, v.start, v.end) >= 0.5 * max(b - a, 0.5)]
                    src = m[0].id if len(m) == 1 else None
                A.append(Event(f'a{i}', 'A', c, a, b, src=src, reliable=r['non_identifiable_vehicle_sound'] in ('0', 'False'),
                               note='non-identifiable vehicle sound' if r['non_identifiable_vehicle_sound'] not in ('0', 'False') else None))
            out.append(Table(f'urbansas/{fn}', 'urbansas', sp, f'location:{clip_loc[fn]}', fn,
                             {'video': str(videos[fn]), 'audio': str(d / 'audio' / f'{fn}.wav')}, 10.0, A + V,
                             {'A': True, 'V': True}, {**clip_meta[fn], 'link': 'heuristic: unique same-class track overlapping >= 50%'}))
    return out, loc_split


# ------------------------------------------------------------------------------------------------ VGGSounder
def vggsounder(root: Path, n: int | None = None, seed: int = 0) -> list[Table]:
    labels = defaultdict(list)
    flags = {}
    for r in csv.DictReader(open(root / 'vggsounder' / 'repo' / 'vggsounder' / 'data' / 'vggsounder.csv')):
        labels[r['video_id']].append((r['label'].strip().lower(), r['modality']))
        flags[r['video_id']] = {k: r[k] == 'True' for k in ('background_music', 'static_image', 'voice_over')}
    vdir = root / 'vggsound' / 'raw' / 'video'
    ids = [v for v in labels if (vdir / f'{v}.mp4').exists()]
    out = []
    for vid in _sample(ids, n, random.Random(seed)):
        V = [Event(f'v{i}', 'V', c, None, None) for i, (c, m) in enumerate(sorted(labels[vid])) if 'V' in m]
        vmap = {v.cls: v.id for v in V}
        A = [Event(f'a{i}', 'A', c, None, None, src=vmap.get(c, OFFSCREEN))
             for i, (c, m) in enumerate(sorted(labels[vid])) if 'A' in m]
        out.append(Table(f'vggsounder/{vid}', 'vggsounder', 'test', 'vggsound_test', vid,
                         {'video': str(vdir / f'{vid}.mp4'), 'audio': None}, 10.0, A + V,
                         {'A': True, 'V': True}, flags[vid]))
    return out
