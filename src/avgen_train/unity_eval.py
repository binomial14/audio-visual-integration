"""Summarize the plain evaluation of base and fine-tuned models on the Unity sets (four-ball, animated binding set).

Not the modality probe: every model is evaluated with its own training input only (one setting), with the probe's
runner (modality_probe/run.py, --settings <one> --adapter) used for generation and parsing. Orders as run: all 24
(v1), or the dataset's own order only (--orders identity, v2; then items solved = correct in that one order, and the
family score uses single-order correctness).

Per model and benchmark (rows from run.py output dirs, one per model):
  acc           share of (item, order) answers that pick the gold option (unparsed = wrong)
  item_solved   share of items whose gold option is picked in >= 2/3 of the orders (16 of 24)
  item_mean     mean over items of the per-item share of orders that pick gold
  parse_rate    share of replies parsed to an option
  four-ball: the same by bark slot 1-4 (which of the four landings coincides with the bark; handoff qa.jsonl
    evidence.audio_event_slot + 1)
  animated set: by task/direction; family score = groups (same video + direction over its 4 soundtracks) whose 4 items
    are all solved, overall and by task/direction.

Usage: python -I src/avgen_train/unity_eval.py --runs <dir> [<dir> ...] --out <dir> [--fourball-qa <qa.jsonl>]
       [--data-root <AV_DATA_ROOT>] [--mode <run.py mode, default all|reuse>]"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modality_probe.labels import is_solved  # noqa: E402

FRAC = Fraction(2, 3)


def load(dirs: list[Path], mode: str) -> list[dict]:
    rows, seen = [], set()
    for d in dirs:
        for f in sorted(d.glob("*/rows_*.jsonl")):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r["mode"] != mode:
                    continue
                key = (r["model"], r["bench"], r["item_id"], r["setting"], r["order_idx"])
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
    return rows


def items_of(rows: list[dict]) -> dict[tuple, list[dict]]:
    """(model, bench, item) -> its rows (complete groups only)."""
    g = defaultdict(list)
    for r in rows:
        g[(r["model"], r["bench"], r["item_id"])].append(r)
    return {k: v for k, v in g.items() if len(v) == v[0]["n_orders"]}


def cell(groups: list[list[dict]]) -> dict:
    rs = [r for g in groups for r in g]
    if not rs:
        return {}
    shares = [sum(r["correct"] for r in g) / len(g) for g in groups]
    return {"items": len(groups), "acc": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "item_solved": round(sum(is_solved(sum(r["correct"] for r in g), len(g), FRAC) for g in groups)
                                 / len(groups), 4),
            "item_mean": round(sum(shares) / len(shares), 4),
            "parse_rate": round(sum(r["parsed_slot"] is not None for r in rs) / len(rs), 4),
            "orders": groups[0][0]["n_orders"], "setting": groups[0][0]["setting"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="all|reuse")
    ap.add_argument("--fourball-qa", type=Path,
                    default=Path(os.environ.get("FOURBALL_DIR", "/nonexistent")) / "qa.jsonl")
    ap.add_argument("--data-root", default=os.environ.get("AV_DATA_ROOT"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    G = items_of(load(args.runs, args.mode))
    slot = {}
    if args.fourball_qa.exists():
        for line in args.fourball_qa.read_text().splitlines():
            it = json.loads(line)
            slot[it["id"]] = it["evidence"]["audio_event_slot"] + 1
    group = {}
    if args.data_root and any(k[1] == "avbind_diverse" for k in G):
        from modality_probe.items import avbind_diverse
        for it in avbind_diverse(Path(args.data_root) / "av_binding_diverse_v1"):
            group[it["id"]] = it["group"]
    out_rows, lines = [], []
    by_mb = defaultdict(list)
    for (m, b, i), g in G.items():
        by_mb[(m, b)].append((i, g))
    for (m, b), its in sorted(by_mb.items()):
        c = cell([g for _, g in its])
        out_rows.append({"model": m, "bench": b, "split": "all", **c})
        lines.append(f"{m:22s} {b:15s} [{c['setting']}, {c['orders']} orders] n={c['items']} acc {c['acc']:.3f} "
                     f"solved {c['item_solved']:.3f} item_mean {c['item_mean']:.3f} parse {c['parse_rate']:.3f}")
        sub = defaultdict(list)
        for i, g in its:
            if b in ("fourball", "fourball_w2") and i in slot:
                sub[f"slot{slot[i]}"].append(g)
            sub[g[0]["task_type"]].append(g)
        for k, gs in sorted(sub.items()):
            c2 = cell(gs)
            out_rows.append({"model": m, "bench": b, "split": k, **c2})
            lines.append(f"    {k:28s} n={c2['items']:4d} acc {c2['acc']:.3f} solved {c2['item_solved']:.3f}")
        if b == "avbind_diverse" and group:
            fam = defaultdict(list)
            for i, g in its:
                fam[(g[0]["task_type"], group[i])].append(is_solved(sum(r["correct"] for r in g), len(g), FRAC))
            tot = [all(v) for v in fam.values() if len(v) == 4]
            lines.append(f"    family score (all 4 soundtracks solved): {sum(tot)}/{len(tot)}")
            out_rows.append({"model": m, "bench": b, "split": "family_all4", "items": len(tot),
                             "item_solved": round(sum(tot) / len(tot), 4) if tot else None})
            for tt in sorted({k[0] for k in fam}):
                t = [all(v) for k, v in fam.items() if k[0] == tt and len(v) == 4]
                lines.append(f"      {tt:26s} {sum(t)}/{len(t)}")
                out_rows.append({"model": m, "bench": b, "split": f"family_all4/{tt}", "items": len(t),
                                 "item_solved": round(sum(t) / len(t), 4) if t else None})
    cols = ["model", "bench", "split", "setting", "orders", "items", "acc", "item_solved", "item_mean", "parse_rate"]
    with open(args.out / "unity_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    (args.out / "unity_eval.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
