"""Score a file of multiple-choice probe items with one of the 7B probes (models/qwen25_probes.py), under every cyclic
ordering of the choices. Used for AVQA val and the synthetic families (synthetic/build_items.py).

Items: <AV_DATA_ROOT>/probe_items/<family>.jsonl, one {"item_id", "video", "question", "choices", "answer", ...} per
line. Output: <AV_DATA_ROOT>/probe_results/<family>/<probe>.csv, one row per item:
  item_id, probe, k, n_correct, p_gold_mean, p_gold_min, pred_orig, probs_orig
Rows are appended, so an interrupted run resumes where it stopped.

Usage: python -I src/probing/items.py <probe> <family> [--limit N] [--out-name NAME] [--workers W]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media import decode_audio, decode_frames, duration  # noqa: E402
from models.qwen25_probes import PROBES, Probe  # noqa: E402
from paths import data_root  # noqa: E402

N_FRAMES, MAX_AUDIO_S = 8, 30.0
FIELDS = ["item_id", "probe", "k", "n_correct", "p_gold_mean", "p_gold_min", "pred_orig", "probs_orig"]


class Items(Dataset):
    """Decodes only the media the probe uses."""

    def __init__(self, items: list[dict], use_video: bool, use_audio: bool):
        self.items, self.use_video, self.use_audio = items, use_video, use_audio

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        out = {"item": it}
        if self.use_video:
            dur = duration(it["video"])
            out["frames"], out["fps"] = decode_frames(it["video"], N_FRAMES, dur), N_FRAMES / dur
        if self.use_audio:
            out["audio"] = decode_audio(it["video"], MAX_AUDIO_S)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("probe", choices=list(PROBES))
    ap.add_argument("family")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = data_root()
    with open(root / "probe_items" / f"{args.family}.jsonl") as f:
        items = [json.loads(line) for line in f]
    out = root / "probe_results" / args.family / f"{args.out_name or args.probe}.csv"
    done = set()
    if out.exists():
        with open(out) as f:
            done = {r["item_id"] for r in csv.DictReader(f)}
    items = [it for it in items if it["item_id"] not in done]
    if args.limit:
        items = items[: args.limit]
    print(f"{args.probe} on {args.family}: {len(items):,} items to score ({len(done):,} already done)", flush=True)
    if not items:
        return
    probe = Probe(args.probe)
    loader = DataLoader(Items(items, probe.use_video, probe.use_audio), batch_size=None, num_workers=args.workers,
                        collate_fn=lambda x: x, prefetch_factor=4 if args.workers else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n, sample in enumerate(loader):
            w.writerow(probe.score(sample))
            if n % 500 == 0:
                f.flush()
                print(f"  {n}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
