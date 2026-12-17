"""Evaluate a fine-tuned adapter (or the base model) on avgen held-out items: greedy generation, avgen scorer.

The validation slice: --n items drawn with random.Random(--seed) from the held-out pool (every split except train),
written once to --ids-file and read from it afterwards, so every checkpoint and model sees the same items. Each item is
asked in every --settings input (default: av and none, the model's own input and text-only; av / a / v / none), with
the training prompt (data.prompt), greedy decoding up to --max-new tokens; the answer after the last "Answer:" is
scored with the avgen scorer (cv_final_avgen src/avgen/answers.py score(), imported read-only from --avgen-src).
acc_loose also scores replies without an "Answer:" line by their first line (for the base model, which does not use
the trained format); checkpoints are picked by acc (strict).

Output in --output_dir: rows.jsonl (item, setting, generation, extracted answer, correct; appended per item and
skipped on restart), metrics.json (accuracy per setting, overall and by depth, uses_both and family; rate of replies
with an "Answer:" line).

Usage (inside the four-ball handoff container): python3 -I src/avgen_train/eval_sft.py --items <items.jsonl>
    --output_dir <dir> [--adapter <ckpt dir>] [--settings av,none] [--n 1000] [--ids-file <val_ids.txt>]"""
from __future__ import annotations

import argparse
import json
import os
import random
import site
import sys
from collections import defaultdict
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from avgen_train import data  # noqa: E402


def val_ids(items: list[dict], path: Path, n: int, seed: int) -> list[str]:
    """The fixed validation ids: read from path, or drawn (seeded) from the held-out items and written there."""
    if path.exists():
        return [x for x in path.read_text().split("\n") if x]
    ids = sorted(it["id"] for it in items)
    pick = sorted(random.Random(seed).sample(ids, min(n, len(ids))))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(pick) + "\n")
    return pick


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--adapter", default="", help="LoRA adapter dir (empty = base model)")
    ap.add_argument("--settings", default="av,none")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids-file", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N validation items (smoke)")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--avgen-src", default=os.environ.get("AVGEN_SRC"), help="dir containing the avgen package")
    ap.add_argument("--packages", default=os.environ.get("OMNI_PACKAGES"))
    ap.add_argument("--pydeps", default=os.environ.get("SFT_PYDEPS"))
    args = ap.parse_args()
    for d in (args.packages, args.pydeps):
        if d:
            site.addsitedir(d)
    if args.packages:
        sys.path[:] = [args.packages] + [p for p in sys.path if p != args.packages]
    sys.path.append(args.avgen_src)
    from avgen.answers import score

    held = data.load(args.items, "heldout")
    ids = val_ids(held, args.ids_file, args.n, args.seed)
    by = {it["id"]: it for it in held}
    todo = [by[i] for i in ids][: args.limit or None][args.shard::args.nshards]
    settings = [s for s in args.settings.split(",") if s]
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / f"rows_s{args.shard}of{args.nshards}.jsonl"
    done = set()
    for f in out.glob("rows_*.jsonl"):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["id"], r["input"]))

    from modality_probe.qwen_omni_hf import QwenOmniHF
    be = QwenOmniHF("qwen25", "gpu")
    if args.adapter:
        from peft import PeftModel
        be.model = PeftModel.from_pretrained(be.model, args.adapter).merge_and_unload()
    fh = rows_path.open("a")
    for it in todo:
        need = [s for s in settings if (it["id"], s) not in done]
        if not need:
            continue
        media = data.decode(it) if any(s != "none" for s in need) else None
        for streams in need:
            setting = data.SETTING[streams]
            res, grp = be.run_group([data.prompt(it, setting)], setting, None if setting == "t" else media, 0,
                                    args.max_new, False, 1)
            gen = res[0]["gen"]
            pred = data.extract_answer(gen)
            loose = pred if pred is not None else (gen.strip().split("\n")[0].strip().rstrip(".") or None)
            fh.write(json.dumps({"id": it["id"], "input": streams, "gen": gen, "pred": pred,
                                 "correct": data.is_correct(it, pred, score), "pred_loose": loose,
                                 "correct_loose": data.is_correct(it, loose, score), "depth": it.get("depth"),
                                 "family": it.get("family"), "uses_both": it.get("uses_both"),
                                 "mc": bool(it.get("mc")), "n_tok": grp["n_tok"], "hit_max": res[0]["hit_max"],
                                 "adapter": args.adapter}) + "\n")
            fh.flush()
    fh.close()
    rows = [json.loads(line) for f in sorted(out.glob("rows_*.jsonl")) for line in f.read_text().splitlines()]
    m = {"adapter": args.adapter, "n_ids": len(ids)}
    for s in settings:
        rs = [r for r in rows if r["input"] == s]
        if not rs:
            continue
        m[f"acc/{s}"] = round(sum(r["correct"] for r in rs) / len(rs), 4)
        m[f"acc_loose/{s}"] = round(sum(r.get("correct_loose", r["correct"]) for r in rs) / len(rs), 4)
        m[f"answer_rate/{s}"] = round(sum(r["pred"] is not None for r in rs) / len(rs), 4)
        m[f"n/{s}"] = len(rs)
        for key in ("depth", "uses_both", "family"):
            g = defaultdict(list)
            for r in rs:
                g[r[key]].append(r["correct"])
            for v, cs in sorted(g.items(), key=lambda kv: str(kv[0])):
                m[f"acc/{s}/{key}={v}"] = round(sum(cs) / len(cs), 4)
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps({k: v for k, v in m.items() if k.count("/") <= 1}, indent=1), flush=True)
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
