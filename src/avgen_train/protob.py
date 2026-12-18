"""Protocol B summary (the 2026-12-09 letter-probability protocol) for the Unity sets, one table for all models.

Per item: the option letter probabilities in each of the 4 cyclic option orders, mapped back to the options' original
order. acc = the argmax of the order-averaged probabilities is the gold option; solved = the gold option wins in >= 3
of the 4 orders (trials/annot_reason score.solved for k = 4). Four-ball also by bark slot 1-4; the animated set by
task/direction, and the family score: groups (same video + direction over its 4 soundtracks) whose 4 items are all
solved.

Inputs:
  --fourball <model>=<dir>   trials/annot_reason/eval.py letter rows (rows_*.jsonl with p_by_order, slot, gold)
  --avbind <model>=<dir>     modality_probe/run.py output dir (avbind_diverse/rows_*.jsonl, cyclic orders; letter_p
                             is the first-step probability per shown slot; order maps slot -> original option)

Usage: python -I src/avgen_train/protob.py --fourball base=<dir> ... --avbind base=<dir> ... --out <dir>
       [--data-root <AV_DATA_ROOT>] (for the animated set's groups)"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def solved_rule(n_correct: int, k: int) -> bool:
    return n_correct >= (3 if k == 4 else k)


def fourball_items(d: Path) -> dict[str, dict]:
    """item -> {p (order-averaged, original option order), gold, n_correct, k, slot, cond}."""
    out = {}
    for f in sorted(d.glob("rows_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("style") != "letter" or "p_by_order" not in r:
                continue
            k = r["k"]
            pm = [sum(p[i] for p in r["p_by_order"]) / len(r["p_by_order"]) for i in range(k)]
            out.setdefault(r["id"], {"p": pm, "gold": r["gold"], "n_correct": r["n_correct"], "k": k,
                                     "slot": r["slot"] + 1, "cond": r["cond"], "group": None,
                                     "task_type": "bark_binding", "orders": len(r["p_by_order"])})
    return out


def avbind_items(d: Path, groups: dict[str, str]) -> dict[str, dict]:
    rows = defaultdict(list)
    for f in sorted((d / "avbind_diverse").glob("rows_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["mode"].startswith("cyclic"):
                rows[r["item_id"]].append(r)
    out = {}
    for i, rs in rows.items():
        rs = {r["order_idx"]: r for r in rs}
        rs = [rs[j] for j in sorted(rs)]
        if not rs or len(rs) != rs[0]["n_orders"]:
            continue
        k = rs[0]["k"]
        p_orig = []
        n_corr = 0
        for r in rs:
            p = [0.0] * k
            for slot, opt in enumerate(r["order"]):
                p[opt] = r["letter_p"][slot]
            p_orig.append(p)
            n_corr += max(range(k), key=lambda j: r["letter_p"][j]) == r["gold_slot"]
        pm = [sum(p[j] for p in p_orig) / len(p_orig) for j in range(k)]
        out[i] = {"p": pm, "gold": rs[0]["gold"], "n_correct": n_corr, "k": k, "slot": None,
                  "cond": rs[0]["setting"], "group": groups.get(i), "task_type": rs[0]["task_type"],
                  "orders": len(rs)}
    return out


def cell(its: list[dict]) -> dict:
    n = len(its)
    return {"items": n,
            "acc": round(sum(max(range(x["k"]), key=lambda j: x["p"][j]) == x["gold"] for x in its) / n, 4),
            "solved": round(sum(solved_rule(x["n_correct"], x["k"]) for x in its) / n, 4),
            "p_gold_mean": round(sum(x["p"][x["gold"]] for x in its) / n, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fourball", nargs="*", default=[])
    ap.add_argument("--avbind", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", default=os.environ.get("AV_DATA_ROOT"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {}
    if args.avbind:
        from modality_probe.items import avbind_diverse
        groups = {it["id"]: it["group"] for it in avbind_diverse(Path(args.data_root) / "av_binding_diverse_v1")}
    rows, lines = [], []
    for bench, specs in (("fourball_w2", args.fourball), ("avbind_diverse", args.avbind)):
        lines.append(f"\n## {bench} (protocol B: 4 cyclic orders, letter probabilities)")
        for spec in specs:
            m, d = spec.split("=", 1)
            its = fourball_items(Path(d)) if bench == "fourball_w2" else avbind_items(Path(d), groups)
            vals = list(its.values())
            if not vals:
                lines.append(f"{m:14s} no rows in {d}")
                continue
            c = cell(vals)
            cond = vals[0]["cond"]
            rows.append({"bench": bench, "model": m, "input": cond, "split": "all", **c})
            line = (f"{m:14s} [{cond:2s}] n={c['items']:4d} acc {c['acc']:.3f} solved {c['solved']:.3f} "
                    f"p_gold {c['p_gold_mean']:.3f}")
            sub = defaultdict(list)
            for x in vals:
                sub[f"slot{x['slot']}" if x["slot"] else x["task_type"]].append(x)
            parts = []
            for k2, xs in sorted(sub.items()):
                c2 = cell(xs)
                rows.append({"bench": bench, "model": m, "input": cond, "split": k2, **c2})
                parts.append(f"{k2} {c2['acc']:.3f}/{c2['solved']:.3f}")
            line += " | acc/solved by " + ("slot: " if bench == "fourball_w2" else "task: ") + ", ".join(parts)
            if bench == "avbind_diverse":
                fam = defaultdict(list)
                for x in vals:
                    fam[(x["task_type"], x["group"])].append(solved_rule(x["n_correct"], x["k"]))
                full = {k3: all(v) for k3, v in fam.items() if len(v) == 4}
                tot = sum(full.values())
                line += f" | family {tot}/{len(full)}"
                rows.append({"bench": bench, "model": m, "input": cond, "split": "family_all4", "items": len(full),
                             "solved": round(tot / len(full), 4) if full else None})
                per = defaultdict(list)
                for (tt, _), ok in full.items():
                    per[tt].append(ok)
                line += " (" + ", ".join(f"{tt} {sum(v)}/{len(v)}" for tt, v in sorted(per.items())) + ")"
                for tt, v in sorted(per.items()):
                    rows.append({"bench": bench, "model": m, "input": cond, "split": f"family_all4/{tt}",
                                 "items": len(v), "solved": round(sum(v) / len(v), 4)})
            lines.append(line)
    with open(args.out / "protoB.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["bench", "model", "input", "split", "items", "acc", "solved", "p_gold_mean"])
        w.writeheader()
        w.writerows(rows)
    (args.out / "protoB.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
