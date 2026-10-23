"""Modality probe for multiple-choice benchmarks (Daily-Omni, WorldSense): which questions does one input solve?

Every question is asked to Qwen3-Omni-30B-A3B under the four input conditions (ablations/inputs.py) and all k cyclic
orderings of its choices; the answer is the most probable choice letter. Frames: 16 spread over the clip; audio: the
full clip up to 120 s.

Output in <AV_DATA_ROOT>/<benchmark>/: probe.csv (per question: <cond>_n_correct over the k orderings and <cond>_pred,
the pick in the original order) and probe_summary.json (scoring.mcq_summary).

Usage: python -I src/probing/mcq.py dailyomni|worldsense [--limit N] [--out-name probe]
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
from benchmarks import dailyomni, worldsense  # noqa: E402
from media import decode  # noqa: E402
from models import qwen_omni  # noqa: E402
from paths import dataset_dir  # noqa: E402
from probing.scoring import mcq_summary  # noqa: E402

BENCHMARKS = {"dailyomni": dailyomni, "worldsense": worldsense}
N_FRAMES, MAX_AUDIO_S = 16, 120.0
SEED = 0
CHUNK = 64  # videos decoded and scored per step


def user_text(condition: str, question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{qwen_omni.LETTERS[j]}. {c}" for j, c in enumerate(choices))
    return (f"{PREFACE[condition]}Question: {question}\nOptions:\n{opts}\n"
            "Answer with the letter of the correct option only.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark", choices=list(BENCHMARKS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-name", default="probe")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    items = BENCHMARKS[args.benchmark].load()
    missing = sorted({it["video_id"] for it in items if it["video"] is None})
    items = [it for it in items if it["video"] is not None]
    videos = sorted({it["video_id"] for it in items})
    if args.limit:
        videos = videos[: args.limit]
        items = [it for it in items if it["video_id"] in set(videos)]
    print(f"{args.benchmark}: questions {len(items):,}, videos {len(videos):,}, missing videos {len(missing)}", flush=True)

    llm = qwen_omni.load(max_model_len=16384, max_num_seqs=32, seed=SEED)
    sp = qwen_omni.sampling()
    by_video = defaultdict(list)
    for it in items:
        by_video[it["video_id"]].append(it)
    path = {it["video_id"]: it["video"] for it in items}
    rows = {it["id"]: {"id": it["id"], "video_id": it["video_id"], "type": it["type"], "k": len(it["choices"]),
                       **{f"{c}_n_correct": 0 for c in CONDITIONS}, **{f"{c}_pred": -1 for c in CONDITIONS}}
            for it in items}
    with Pool(args.workers) as pool:
        for s in range(0, len(videos), CHUNK):
            vids = videos[s:s + CHUNK]
            decoded = pool.map(partial(decode, n_frames=N_FRAMES, max_audio_s=MAX_AUDIO_S), [path[v] for v in vids])
            reqs, keys = [], []
            for v, (frames, audio) in zip(vids, decoded):
                for it in by_video[v]:
                    k = len(it["choices"])
                    for c in CONDITIONS:
                        m = media(c, frames, audio)
                        for r in range(k):
                            rot = [(r + j) % k for j in range(k)]
                            reqs.append(qwen_omni.request(user_text(c, it["question"], [it["choices"][i] for i in rot]), m))
                            keys.append((it, c, rot))
            for (it, c, rot), o in zip(keys, llm.generate(reqs, sp, use_tqdm=False)):
                probs = qwen_omni.letter_probs(o, len(rot))
                best = max(range(len(rot)), key=lambda j: probs[j])
                rows[it["id"]][f"{c}_n_correct"] += int(rot[best] == it["answer"])
                if rot[0] == 0:
                    rows[it["id"]][f"{c}_pred"] = rot[best]
            print(f"{min(s + CHUNK, len(videos)):,}/{len(videos):,} videos", flush=True)

    rows = list(rows.values())
    out_dir = dataset_dir(args.benchmark)
    with open(out_dir / f"{args.out_name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = mcq_summary(rows, CONDITIONS)
    with open(out_dir / f"{args.out_name}_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary["ALL"], indent=1))


if __name__ == "__main__":
    main()
