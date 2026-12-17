"""Labels -> event tables, one converter per source. Paths come from the data root (AV_DATA_ROOT).

The LLP, AVSBench S4 and AVA logic follows this project's earlier converter (trials/annot_reason/timelines.py, original
code for the av-integration project), extended with positions, links and splits.

Source    | heard (A)                         | seen (V)                                | link A -> V             | split
LLP       | per-second audio events, 25 cls   | per-second visual events, 25 cls        | same class, >=80% overlap; none -> off-screen | val -> train, test -> test
AVA-AS    | speech runs of each face (SPEAKING_AUDIBLE, >= 0.5 s) | faces (>= 60% of a 15 s window; every speaking face >= 80%), name position if >= 70% of frames in one third, track for position at t | the speaking face | train movies -> train, val movies -> test
AVSBench S4 | the category, whole clip        | the sounding object's mask: position (train: frame 1 only) | the object | train -> train, test -> test (val unused)
AVSBench MS3 | 'a sound', whole clip (class not labelled) | binary mask per second; clips kept only if every mask is one blob | the mask | train -> train, test -> test (val unused)
Urbansas  | vehicle events incl. off-screen   | vehicle tracks (2 fps boxes), position per frame | unique same-class track visible at the sound start (heuristic) | held-out locations -> test (split_urbansas)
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
SKIPPED: dict = {}  # per-source counts of clips/windows skipped by a converter filter (written to config_tables.json)


def _ava_movies(root: Path) -> dict[str, tuple[str, Path, Path]]:
    """movie id -> (split, annotation csv, source video)."""
    d = root / 'ava_activespeaker'
    vids = {p.name.split('.')[0]: p for p in (d / 'videos').iterdir() if not p.name.endswith('.part')}
    out = {}
    for sub, sp in (('ava_activespeaker_train_v1.0', 'train'), ('ava_activespeaker_test_v1.0', 'val')):
        for c in (d / 'ann' / sub).glob('*-activespeaker.csv'):
            mid = c.name.replace('-activespeaker.csv', '')
            if mid in vids:
                out[mid] = (sp, c, vids[mid])
    return out


def _ava_rows(csv_path: Path) -> dict[str, list]:
    rows = defaultdict(list)  # entity -> [(t, x1, y1, x2, y2, label)]
    for r in csv.reader(open(csv_path)):
        rows[r[7]].append((float(r[1]), *map(float, r[2:6]), r[6]))
    return rows


def ava_windows(root: Path, win: float = 15.0, present: float = 0.6, speaker_present: float = 0.8) -> list[Table]:
    """Non-overlapping windows of `win` s over each movie's annotated span, kept only if every face that speaks
    (SPEAKING_AUDIBLE) in the window is visible in >= speaker_present of the window's annotated frames, and there is
    at least one speech run >= 0.5 s. Faces visible >= `present` of the window (speaking or not) are V entities.
    Media paths are filled in by ava()."""
    out, skipped = [], defaultdict(int)
    for mid, (sp, c, video) in sorted(_ava_movies(root).items()):
        rows = _ava_rows(c)
        ts_all = sorted({x[0] for v in rows.values() for x in v})
        if not ts_all:
            continue
        w = ts_all[0]
        while w + win <= ts_all[-1] + 0.05:
            t = _ava_window(mid, w, win, rows, present, speaker_present, skipped)
            if t is not None:
                t.split, t.src_split = ('train' if sp == 'train' else 'test'), sp
                t.meta['src_video'] = str(video)
                out.append(t)
            w = round(w + win, 2)
    SKIPPED['ava_windows'] = dict(skipped)
    return out


def ava(root: Path, n_per_split: int | None = None, seed: int = 0, clips_dir: Path | None = None,
        win: float = 15.0, speaker_present: float = 0.8) -> list[Table]:
    """Windows from ava_windows() whose clip has been cut to clips_dir/<clip>.mp4 (build.py cut-ava)."""
    if clips_dir is None:
        raise ValueError('ava needs --ava-clips (cut the windows first with build.py cut-ava)')
    tabs = ava_windows(root, win, speaker_present=speaker_present)
    have = [t for t in tabs if (Path(clips_dir) / f'{t.clip}.mp4').exists()]
    SKIPPED['ava_no_clip'] = len(tabs) - len(have)
    rng = random.Random(seed)
    out = []
    for sp in ('train', 'test'):
        pool = {t.clip: t for t in have if t.split == sp}
        for clip in _sample(list(pool), n_per_split, rng):
            t = pool[clip]
            t.media = {'video': str(Path(clips_dir) / f'{clip}.mp4'), 'audio': None}
            out.append(t)
    return out


def _ava_window(mid, w0, win, rows, present, speaker_present, skipped) -> Table | None:
    grid = sorted({x[0] for v in rows.values() for x in v if w0 <= x[0] < w0 + win})
    if not grid:
        skipped['no_faces'] += 1
        return None
    ents = sorted((e, [x for x in v if w0 <= x[0] < w0 + win]) for e, v in rows.items())
    ents = [(e, vv) for e, vv in ents if vv]
    for e, vv in ents:
        if any(x[5] == 'SPEAKING_AUDIBLE' for x in vv) and len(vv) < speaker_present * len(grid):
            skipped['speaker_not_present'] += 1
            return None
    V, A = [], []
    j = 0
    for e, vv in ents:
        if len(vv) < present * len(grid):
            continue
        cxs = [(x[1] + x[3]) / 2 for x in vv]
        bins = [pos_bin(c, POS_MARGIN) for c in cxs]
        top = max(set(bins), key=bins.count)
        pos = top if top is not None and bins.count(top) >= 0.7 * len(bins) else None  # used to name the person
        vid = f'v{j}'
        j += 1
        V.append(Event(vid, 'V', 'person', round(vv[0][0] - w0, 2), round(vv[-1][0] - w0, 2), pos=pos,
                       track=[[round(x[0] - w0, 2), round(c, 3)] for x, c in zip(vv[::3], cxs[::3])], note=e))
        cur, segs = None, []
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
        A += [(round(s0 - w0, 2), round(s1 - w0, 2), vid) for s0, s1 in segs if s1 - s0 >= 0.5]
    if not A:
        skipped['no_speech_run'] += 1
        return None
    A = [Event(f'a{i}', 'A', 'speech', a, b, src=v) for i, (a, b, v) in enumerate(sorted(A))]
    unique_names(V)
    # off-screen speech is not annotated, so A is never closed; every on-screen speaker is present by construction
    clip = f'{mid}_{w0:.2f}_w{win:g}'
    return Table(f'ava/{clip}', 'ava', '', '', clip, {}, win, A + V, {'A': False, 'V': False},
                 {'movie': mid, 'window': [w0, round(w0 + win, 2)], 'speech_complete': True})


def unique_names(persons: list[Event]) -> None:
    """A person is named by position ('the person on the left'); two faces with the same position cannot be told
    apart, so neither keeps a name (position at a queried time still comes from the track)."""
    count = defaultdict(int)
    for p in persons:
        if p.pos is not None:
            count[p.pos] += 1
    for p in persons:
        if p.pos is not None and count[p.pos] > 1:
            p.pos = None


def cut_ava(tables: list[Table], clips_dir: Path, ffmpeg: str, workers: int = 8) -> dict:
    """Cut each window's clip from its source movie (360p, 25 fps, H.264; 16 kHz mono AAC). Existing clips are
    skipped, so a rerun resumes."""
    from concurrent.futures import ProcessPoolExecutor
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(t.meta['src_video'], t.meta['window'][0], t.duration, str(clips_dir / f'{t.clip}.mp4'), ffmpeg)
            for t in tables]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_cut_one, jobs, chunksize=4))
    return {'ok': res.count('ok'), 'skip': res.count('skip'), 'fail': sum(r.startswith('fail') for r in res),
            'fail_examples': [r for r in res if r.startswith('fail')][:5]}


def _cut_one(job) -> str:
    import subprocess
    src, start, dur, dst, ffmpeg = job
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return 'skip'
    tmp = dst.with_suffix('.tmp.mp4')
    cmd = [ffmpeg, '-v', 'error', '-y', '-ss', f'{start:.3f}', '-i', src, '-t', f'{dur:.3f}', '-vf', 'scale=-2:360',
           '-r', '25', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-c:a', 'aac', '-ar', '16000', '-ac', '1',
           str(tmp)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return f'fail {dst.name}: {p.stderr[-200:]}'
    tmp.rename(dst)
    return 'ok'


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
            track, infos = [], []
            for k in range(1, 6):
                png = base / 'ms3_data' / 'gt_masks' / sp / vid / f'{vid}_{k}.png'
                i = _mask_info(png) if png.exists() else None
                infos.append(i)
                track.append([k - 0.5, round(i['cx'], 3) if i and i['blobs'] == 1 else None])
            if any(i is None or i['blobs'] != 1 for i in infos):  # only clips whose every mask is a single blob
                SKIPPED['avsbench_ms3_not_single_blob'] = SKIPPED.get('avsbench_ms3_not_single_blob', 0) + 1
                continue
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


def urbansas_offscreen_src(a: float, b: float, tracks: list[Event]) -> str | None:
    """An Urbansas 'offscreen' sound counts as off-screen only if no vehicle track (any class: 'vehicle' covers car,
    bus, motorbike, truck) is visible at any time during [a, b]; otherwise its source is ambiguous (None).
    Example: magallanes0308_04_18, off-screen sound 8.0-10 s while car track 3 is on screen 8-9.5 s."""
    if any(v.start < b and a < v.end for v in tracks):
        SKIPPED['urbansas_offscreen_with_visible_vehicle'] = SKIPPED.get('urbansas_offscreen_with_visible_vehicle', 0) + 1
        return None
    return OFFSCREEN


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
                if c == 'vehicle':  # labelled off-screen: trust it only if no vehicle track is on screen meanwhile
                    src = urbansas_offscreen_src(a, b, V)
                else:  # heuristic link: the unique track of the same class that is visible when the sound starts
                    m = [v for v in V if v.cls == c and v.start <= a < v.end]
                    src = m[0].id if len(m) == 1 else None
                A.append(Event(f'a{i}', 'A', c, a, b, src=src, reliable=r['non_identifiable_vehicle_sound'] in ('0', 'False'),
                               note='non-identifiable vehicle sound' if r['non_identifiable_vehicle_sound'] not in ('0', 'False') else None))
            out.append(Table(f'urbansas/{fn}', 'urbansas', sp, f'location:{clip_loc[fn]}', fn,
                             {'video': str(videos[fn]), 'audio': str(d / 'audio' / f'{fn}.wav')}, 10.0, A + V,
                             {'A': True, 'V': True}, {**clip_meta[fn], 'link': 'heuristic: unique same-class track visible at the sound start'}))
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


# ------------------------------------------------------------------------------------------------ UnAV-100
def unav100(root: Path, n_per_split: int | None = None, seed: int = 0) -> list[Table]:
    """UnAV-100 (Geng et al., CVPR 2023): untrimmed VGGSound videos with dense audio-visual events (class, start, end).
    Each labelled event is heard AND seen over its interval, so it becomes an A event linked to a V event of the same
    class and interval. Sounds that are only heard or things only seen are not labelled: both streams are open-world
    (no absence questions), and there are no positions. Videos missing on disk are counted in SKIPPED."""
    import pandas as pd
    d = root / 'unav100'
    vids = {}
    for p in (d / 'extracted').rglob('*'):
        if p.suffix.lower() in ('.mp4', '.mkv', '.webm') and not p.name.startswith('._'):
            vids[p.stem] = p
    rng = random.Random(seed)
    out, missing = [], 0
    for sp, fn in (('train', 'train'), ('val', 'validation'), ('test', 'test')):
        df = pd.read_parquet(d / 'raw' / 'hf' / 'data' / f'{fn}.parquet')
        groups = {k: g for k, g in df.groupby('video_id')}
        have = [k for k in groups if k in vids]
        missing += len(groups) - len(have)
        for vid in _sample(have, n_per_split, rng):
            g = groups[vid].sort_values(['timestamp'], key=lambda c: c.map(lambda x: x[0]))
            ev = []
            for i, r in enumerate(g.itertuples()):
                a, b = float(r.timestamp[0]), float(r.timestamp[1])
                c = r.event_label.strip().lower()
                ev.append(Event(f'v{i}', 'V', c, a, b))
                ev.append(Event(f'a{i}', 'A', c, a, b, src=f'v{i}'))
            out.append(Table(f'unav100/{vid}', 'unav100', sp, sp, vid, {'video': str(vids[vid]), 'audio': None},
                             float(g.duration.iloc[0]), ev, {'A': False, 'V': False},
                             {'labels': 'audio-visual events only (heard and seen together)'}))
    SKIPPED['unav100_missing_video'] = missing
    return out

