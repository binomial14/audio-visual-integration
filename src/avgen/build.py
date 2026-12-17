"""AV reasoning-data generator: command line.

  python -I src/avgen/build.py cut-ava --output_dir OUT --ava-clips DIR [--workers 16] [--ffmpeg PATH]
      -> cuts every AVA window (ava_windows, 15 s) to DIR/<movie>_<start>.mp4; skips existing clips (resumable)
  python -I src/avgen/build.py tables --output_dir OUT --ava-clips DIR [--sources llp,ava,...] [--n-per-split 100]
      -> OUT/tables/<source>.jsonl (one event table per line), OUT/tables/split.json (our held-out split by
         video / movie / location, splits.py; the dataset's own split is kept in each table's src_split)
  python -I src/avgen/build.py items --output_dir OUT [--seed 0] [--mc-share 0.15]
      -> OUT/items_all.jsonl (every valid item, with kept / discard_reason), OUT/items.jsonl (kept only),
         OUT/gen_stats.json (candidates, failures per check, balance report, timings)
  python -I src/avgen/build.py report --output_dir OUT [--samples-per 3]
      -> OUT/stats.md, OUT/stats.json, OUT/samples.md
Each step writes OUT/config_<step>.json. Data root: --data-root or $AV_DATA_ROOT.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avgen import converters, generate, report, splits  # noqa: E402
from avgen.schema import Table  # noqa: E402

SOURCES = ['llp', 'ava', 'avsbench_ms3', 'urbansas', 'vggsounder', 'unav100']  # avsbench_s4: converter, no family


def _git_rev() -> str:
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(['git', '-C', str(here), 'rev-parse', '--short', 'HEAD'], capture_output=True,
                             text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(here), 'status', '--porcelain', '--', '.'], capture_output=True,
                               text=True).stdout.strip()
        return rev + ('-dirty' if dirty else '')
    except OSError:
        return 'unknown'


def cmd_tables(a) -> None:
    root = Path(a.data_root)
    out = Path(a.output_dir) / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    timing, per = {}, {}
    for s in a.sources.split(','):
        t0 = time.time()
        if s == 'ava':
            tabs = converters.ava(root, a.n_per_split, a.seed, clips_dir=a.ava_clips, win=a.ava_win,
                                  speaker_present=a.ava_speaker_present)
        elif s == 'urbansas':
            tabs, _ = converters.urbansas(root, a.n_per_split, a.seed)
        elif s == 'vggsounder':
            tabs = converters.vggsounder(root, a.n_vggsounder, a.seed)
        else:
            tabs = getattr(converters, s)(root, a.n_per_split, a.seed)
        per[s] = tabs
        timing[s] = round(time.time() - t0, 2)
    # our own held-out split over the pooled clips (splits.py); the dataset's split stays in src_split
    sp = splits.assign([t for tabs in per.values() for t in tabs], frac=a.test_frac, seed=a.seed)
    json.dump(sp, open(out / 'split.json', 'w'), indent=1)
    for s, tabs in per.items():
        with open(out / f'{s}.jsonl', 'w') as f:
            for t in tabs:
                f.write(json.dumps(t.to_json()) + '\n')
        by = {}
        for t in tabs:
            by[f'{t.src_split.split(":")[0]}->{t.split}'] = by.get(f'{t.src_split.split(":")[0]}->{t.split}', 0) + 1
        print(f'{s}: {len(tabs)} tables {by} in {timing[s]} s', flush=True)
    json.dump({**vars(a), 'git_rev': _git_rev(), 'seconds': timing, 'skipped': converters.SKIPPED,
               'split_stats': sp['stats']}, open(Path(a.output_dir) / 'config_tables.json', 'w'), indent=1)
    print('held-out split:', json.dumps(sp['stats']), flush=True)
    print('skipped by converter filters:', json.dumps(converters.SKIPPED), flush=True)


def cmd_cut_ava(a) -> None:
    t0 = time.time()
    tabs = converters.ava_windows(Path(a.data_root), a.ava_win, speaker_present=a.ava_speaker_present)
    by = {}
    for t in tabs:
        by[t.split] = by.get(t.split, 0) + 1
    print(f'{len(tabs)} AVA windows {by}; skipped {json.dumps(converters.SKIPPED)}', flush=True)
    res = converters.cut_ava(tabs, Path(a.ava_clips), a.ffmpeg, a.workers)
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), 'git_rev': _git_rev(), 'n_windows': len(tabs), 'by_split': by, 'skipped': converters.SKIPPED,
               'result': res, 'seconds': round(time.time() - t0, 1)},
              open(Path(a.output_dir) / 'config_cut_ava.json', 'w'), indent=1)
    print(f'cut: {res} in {time.time() - t0:.0f} s', flush=True)


def load_tables(d: Path) -> list[Table]:
    tabs = []
    for p in sorted((d / 'tables').glob('*.jsonl')):
        tabs += [Table.from_json(json.loads(line)) for line in open(p)]
    return tabs


def cmd_items(a) -> None:
    d = Path(a.output_dir)
    tabs = load_tables(d)
    t0 = time.time()
    items, st = generate.generate(tabs, seed=a.seed, per_clip=a.per_clip, max_neg=a.max_neg)
    t1 = time.time()
    st['balance'] = generate.balance(items, seed=a.seed, min_n=a.min_n, ratio=a.ratio, max_discard=a.max_discard,
                                     cue_cap=not a.no_cue_cap, min_frac=a.min_frac, big_group=a.big_group,
                                     max_discard_big=a.max_discard_big)
    st['family_cap'] = generate.family_cap(items, share=a.family_cap, seed=a.seed) if a.family_cap < 1 else None
    generate.add_mc(items, share=a.mc_share, seed=a.seed)
    t2 = time.time()
    st['seconds'] = {'generate': round(t1 - t0, 2), 'balance_mc': round(t2 - t1, 2), 'n_tables': len(tabs)}
    for it in items:
        it.pop('_slots', None)
        it.pop('_key', None)
    with open(d / 'items_all.jsonl', 'w') as f, open(d / 'items.jsonl', 'w') as g:
        for it in items:
            line = json.dumps(it) + '\n'
            f.write(line)
            if it['kept']:
                g.write(line)
    json.dump(st, open(d / 'gen_stats.json', 'w'), indent=1)
    json.dump({**vars(a), 'git_rev': _git_rev()}, open(d / 'config_items.json', 'w'), indent=1)
    print(f'{len(tabs)} tables -> {len(items)} items, {sum(1 for i in items if i["kept"])} kept; '
          f'generate {st["seconds"]["generate"]} s, balance+mc {st["seconds"]["balance_mc"]} s', flush=True)


def cmd_report(a) -> None:
    report.write(Path(a.output_dir), samples_per=a.samples_per, seed=a.seed)
    print(f'wrote {a.output_dir}/stats.md, stats.json, samples.md', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('cut-ava', 'tables', 'items', 'report'):
        p = sub.add_parser(name)
        p.add_argument('--output_dir', required=True)
        p.add_argument('--seed', type=int, default=0)
        if name in ('tables', 'cut-ava'):
            p.add_argument('--data-root', default=os.environ.get('AV_DATA_ROOT'))
            p.add_argument('--ava-clips', default=None, help='folder of the cut AVA windows')
            p.add_argument('--ava-win', type=float, default=15.0, help='AVA window length (s)')
            p.add_argument('--ava-speaker-present', type=float, default=0.8,
                           help='every speaking face must be visible in this share of the window')
        if name == 'cut-ava':
            p.add_argument('--workers', type=int, default=8)
            p.add_argument('--ffmpeg', default='ffmpeg')
        if name == 'tables':
            p.add_argument('--sources', default=','.join(SOURCES))
            p.add_argument('--n-per-split', type=int, default=None, help='clips sampled per split and source (all if unset)')
            p.add_argument('--n-vggsounder', type=int, default=None, help='VGGSounder clips')
            p.add_argument('--test-frac', type=float, default=0.2, help='held-out share per source (by group)')
        if name == 'items':
            p.add_argument('--per-clip', type=int, default=2, help='max items per family per clip')
            p.add_argument('--max-neg', type=int, default=4, help='max negatives per item (plus right-answer-wrong-chain)')
            p.add_argument('--min-n', type=int, default=3, help='balance: drop answer values with fewer items')
            p.add_argument('--ratio', type=float, default=1.5, help='balance: cap per value = ratio x rarest value')
            p.add_argument('--max-discard', type=float, default=0.85, help='balance: drop the group above this')
            p.add_argument('--min-frac', type=float, default=0.01,
                           help='balance: a value needs >= max(min_n, min_frac x group size) items')
            p.add_argument('--big-group', type=int, default=500, help='balance: groups this large use --max-discard-big')
            p.add_argument('--max-discard-big', type=float, default=0.95)
            p.add_argument('--no-cue-cap', action='store_true', help='do not cap cue-equals-answer items')
            p.add_argument('--family-cap', type=float, default=0.2,
                           help='max share of one family in the train pool (1 = off)')
            p.add_argument('--mc-share', type=float, default=0.15)
        if name == 'report':
            p.add_argument('--samples-per', type=int, default=3)
    a = ap.parse_args()
    if a.cmd in ('tables', 'cut-ava') and not a.data_root:
        ap.error('set --data-root or AV_DATA_ROOT')
    if a.cmd == 'cut-ava' and not a.ava_clips:
        ap.error('--ava-clips is required')
    {'cut-ava': cmd_cut_ava, 'tables': cmd_tables, 'items': cmd_items, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
