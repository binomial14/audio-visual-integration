"""Protocol B summary for the Unity sets (four-ball W2, animated binding set): one table for all models and styles.

Protocol B is the 2026-12-09 evaluation (trials/annot_reason/eval.py): option letter probabilities in each of the 4
cyclic option orders, mapped back to the options' original order.
  letter style  the probabilities at the answer position of "... Reply with only one letter" (base, answer-only models)
  cot style     the model writes its own chain once (order 0); for every cyclic order the prompt with that order plus
                the same chain up to its "Answer:" is scored, and the probabilities after "Answer:" are read
                (chain-trained models)
Per item: acc = the gold option has the highest order-averaged probability; solved = the gold option wins in >= 3 of
the 4 orders. Four-ball also by bark slot 1-4; the animated set by task/direction and the family score (groups of the
same video + direction over its 4 soundtracks whose 4 items are all solved). letter_mass = the probability on the
option letters (with or without a leading space) at the scored position, median over item-orders: near 0 means the
model wanted to write something other than a letter there and the scored probabilities are noise.

Inputs (--spec, repeatable): <bench>|<model>|<style>|<reader>|<dir>
  bench   fourball_w2 or avbind_diverse        style   letter or cot (recorded in the table)
  reader  evalpy  eval.py rows (rows_*.jsonl with p_by_order; slot for four-ball; type / family for avbind;
                  mass_by_order and answer_marker when stored)
          runner  modality_probe/run.py output dir (<bench>/rows_*.jsonl, cyclic orders, first-step letter_p)
Usage: python -I src/avgen_train/protob.py --spec 'fourball_w2|base|letter|evalpy|<dir>' ... --out <dir>
       [--data-root <AV_DATA_ROOT>] [--name protoB]"""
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


def evalpy_items(d: Path, avbind_groups: dict[str, str]) -> dict[str, dict]:
    """eval.py rows (letter or cot style) -> item records."""
    out = {}
    for f in sorted(d.glob("rows_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "p_by_order" not in r or r["id"] in out:
                continue
            k = r["k"]
            pm = [sum(p[i] for p in r["p_by_order"]) / len(r["p_by_order"]) for i in range(k)]
            slot = r.get("slot")
            out[r["id"]] = {"p": pm, "gold": r["gold"], "n_correct": r["n_correct"], "k": k, "cond": r["cond"],
                            "slot": slot + 1 if isinstance(slot, int) else None,
                            "task_type": r.get("type") or "bark_binding",
                            "group": r.get("family") or avbind_groups.get(r["id"]),
                            "mass": r.get("mass_by_order"), "marker": r.get("answer_marker"),
                            "gen": r.get("gen"), "order": r.get("order"), "choices": r.get("choices")}
    return out


def runner_items(d: Path, bench: str, avbind_groups: dict[str, str]) -> dict[str, dict]:
    """modality_probe runner rows (cyclic orders, first-step letter probabilities) -> item records."""
    rows = defaultdict(list)
    for f in sorted((d / bench).glob("rows_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["mode"].startswith("cyclic"):
                rows[r["item_id"]].append(r)
    out = {}
    for i, rs in rows.items():
        by = {r["order_idx"]: r for r in rs}
        rs = [by[j] for j in sorted(by)]
        if not rs or len(rs) != rs[0]["n_orders"]:
            continue
        k = rs[0]["k"]
        p_orig, n_corr = [], 0
        for r in rs:
            p = [0.0] * k
            for slot, opt in enumerate(r["order"]):
                p[opt] = r["letter_p"][slot]
            p_orig.append(p)
            n_corr += max(range(k), key=lambda j: r["letter_p"][j]) == r["gold_slot"]
        out[i] = {"p": [sum(p[j] for p in p_orig) / len(p_orig) for j in range(k)], "gold": rs[0]["gold"],
                  "n_correct": n_corr, "k": k, "cond": rs[0]["setting"], "slot": None,
                  "task_type": rs[0]["task_type"], "group": avbind_groups.get(i),
                  "mass": [r["letter_mass"] for r in rs], "marker": None, "gen": None}
    return out


def median(xs: list[float]) -> float | None:
    xs = sorted(xs)
    return round(xs[len(xs) // 2], 4) if xs else None


def cell(its: list[dict]) -> dict:
    n = len(its)
    masses = [m for x in its for m in (x["mass"] or [])]
    markers = [x["marker"] for x in its if x["marker"] is not None]
    return {"items": n,
            "acc": round(sum(max(range(x["k"]), key=lambda j: x["p"][j]) == x["gold"] for x in its) / n, 4),
            "solved": round(sum(solved_rule(x["n_correct"], x["k"]) for x in its) / n, 4),
            "p_gold_mean": round(sum(x["p"][x["gold"]] for x in its) / n, 4),
            "letter_mass_median": median(masses),
            "answer_marker_rate": round(sum(markers) / len(markers), 4) if markers else None}


COLS = ["bench", "model", "style", "input", "split", "items", "acc", "solved", "p_gold_mean", "letter_mass_median",
        "answer_marker_rate"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default="protoB")
    ap.add_argument("--data-root", default=os.environ.get("AV_DATA_ROOT"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    groups = {}
    if any(s.startswith("avbind_diverse|") for s in args.spec):
        from modality_probe.items import avbind_diverse
        groups = {it["id"]: it["group"] for it in avbind_diverse(Path(args.data_root) / "av_binding_diverse_v1")}
    rows, lines = [], []
    current = None
    for spec in args.spec:
        bench, model, style, reader, d = spec.split("|", 4)
        if bench != current:
            lines.append(f"\n## {bench} (protocol B: 4 cyclic orders; acc / solved; letter mass = median probability "
                         f"on letters at the scored position)")
            current = bench
        its = evalpy_items(Path(d), groups) if reader == "evalpy" else runner_items(Path(d), bench, groups)
        vals = list(its.values())
        if not vals:
            lines.append(f"{model:14s} {style:6s} no rows in {d}")
            continue
        cond = vals[0]["cond"]
        c = cell(vals)
        rows.append({"bench": bench, "model": model, "style": style, "input": cond, "split": "all", **c})
        mk = f" marker {c['answer_marker_rate']:.3f}" if c["answer_marker_rate"] is not None else ""
        line = (f"{model:14s} {style:6s} [{cond:2s}] n={c['items']:4d} acc {c['acc']:.3f} solved {c['solved']:.3f} "
                f"mass {c['letter_mass_median']}{mk}")
        sub = defaultdict(list)
        for x in vals:
            sub[f"slot{x['slot']}" if x["slot"] else x["task_type"]].append(x)
        parts = []
        for k2, xs in sorted(sub.items()):
            c2 = cell(xs)
            rows.append({"bench": bench, "model": model, "style": style, "input": cond, "split": k2, **c2})
            parts.append(f"{k2} {c2['acc']:.3f}/{c2['solved']:.3f}")
        line += " | " + ", ".join(parts)
        if bench == "avbind_diverse":
            fam = defaultdict(list)
            for x in vals:
                fam[(x["task_type"], x["group"])].append(solved_rule(x["n_correct"], x["k"]))
            full = {key: all(v) for key, v in fam.items() if len(v) == 4}
            tot = sum(full.values())
            line += f" | family {tot}/{len(full)}"
            rows.append({"bench": bench, "model": model, "style": style, "input": cond, "split": "family_all4",
                         "items": len(full), "solved": round(tot / len(full), 4) if full else None})
            per = defaultdict(list)
            for (tt, _), ok in full.items():
                per[tt].append(ok)
            for tt, v in sorted(per.items()):
                rows.append({"bench": bench, "model": model, "style": style, "input": cond,
                             "split": f"family_all4/{tt}", "items": len(v), "solved": round(sum(v) / len(v), 4)})
            if any(v for v in per.values()):
                line += " (" + ", ".join(f"{tt} {sum(v)}/{len(v)}" for tt, v in sorted(per.items())) + ")"
        lines.append(line)
    with open(args.out / f"{args.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (args.out / f"{args.name}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
