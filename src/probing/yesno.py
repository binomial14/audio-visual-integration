"""Modality probe for AVHBench's yes/no tasks: how much of each task does a single input already solve?

Every question is asked to Qwen3-Omni-30B-A3B under the four input conditions (ablations/inputs.py); p_yes is read
from the next-token yes / no probabilities. Frames: 8 spread over the clip; audio: the first 30 s.

Output in <AV_DATA_ROOT>/avhbench/: probe.csv (per question: p_yes per condition) and probe_summary.json
(scoring.yesno_summary: accuracy at p_yes >= 0.5, yes rate, AUC, needs-both count per task).

Usage: python -I src/probing/yesno.py [--limit N] [--out-name probe]
  --limit N    only the first N videos (sorted by id), for checking a change against a full run
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ablations.inputs import CONDITIONS, PREFACE, media  # noqa: E402
from benchmarks import avhbench  # noqa: E402
from media import decode  # noqa: E402
from models import qwen_omni  # noqa: E402
from paths import dataset_dir  # noqa: E402
from probing.scoring import yesno_summary  # noqa: E402

N_FRAMES, MAX_AUDIO_S = 8, 30.0
SEED = 0
CHUNK = 256  # videos decoded and scored per step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="probe")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    items = [it for it in avhbench.load() if it["video"] is not None]
    videos = sorted({it["video_id"] for it in items})
    if args.limit:
        videos = videos[: args.limit]
        items = [it for it in items if it["video_id"] in set(videos)]
    print(f"questions {len(items):,}, videos {len(videos):,}", flush=True)

    llm = qwen_omni.load(max_model_len=8192, max_num_seqs=64, seed=SEED)
    sp = qwen_omni.sampling()
    by_video = defaultdict(list)
    for it in items:
        by_video[it["video_id"]].append(it)
    path = {it["video_id"]: it["video"] for it in items}
    rows = {it["id"]: {"idx": it["id"], "video_id": it["video_id"], "task": it["type"],
                       "label": it["label"], "text": it["question"]} for it in items}
    with Pool(args.workers) as pool:
        for s in range(0, len(videos), CHUNK):
            vids = videos[s:s + CHUNK]
            decoded = pool.map(partial(decode, n_frames=N_FRAMES, max_audio_s=MAX_AUDIO_S), [path[v] for v in vids])
            reqs, keys = [], []
            for v, (frames, audio) in zip(vids, decoded):
                for it in by_video[v]:
                    for c in CONDITIONS:
                        text = f"{PREFACE[c]}{it['question']} Answer yes or no."
                        reqs.append(qwen_omni.request(text, media(c, frames, audio)))
                        keys.append((it["id"], c))
            for (i, c), o in zip(keys, llm.generate(reqs, sp, use_tqdm=False)):
                rows[i][f"p_yes_{c}"] = round(qwen_omni.yes_prob(o), 4)
            print(f"{min(s + CHUNK, len(videos)):,}/{len(videos):,} videos", flush=True)

    rows = sorted(rows.values(), key=lambda r: int(r["idx"]))
    out_dir = dataset_dir(avhbench.NAME)
    with open(out_dir / f"{args.out_name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = yesno_summary(rows, CONDITIONS)
    with open(out_dir / f"{args.out_name}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
