"""Summarize modality-probe rows: labels, parse rates, letter-probability agreement, order-set agreement, timing.

Usage: python -I src/modality_probe/summarize.py --runs <model_dir> [<model_dir> ...] --out <dir>
         [--threshold 2/3] [--sensitivity 1/2,2/3,3/4,1] [--n-boot 2000] [--seed 0] [--wandb <run name>]
<model_dir> is a run.py output_dir (one model; <bench>/rows_*.jsonl below it).

Writes to --out:
  labels.csv        per bench, item and model (+ "either" = any model): n_correct per setting, solved flags, label
  label_shares.csv  per bench, task type ("all" included), model: label shares with bootstrap 95% CIs, at --threshold
                    and at every --sensitivity threshold (row field threshold), plus the luck floor
  per_setting.csv   per bench, model, setting: accuracy over orders, parse rate, letter-p agreement, token counts,
                    seconds per item-setting
  unparsed.csv      every unparsed reply (bench, model, setting, item, order, text)
  metrics.json      flat summary (also the cyclic-4 vs all-orders label agreement, reuse check, GPU-h estimates)
  summary.txt       the same, readable
Only rows of the main pass (mode "<orders>|reuse" or "<orders>|noreuse" given by --mode, default the most common)
are labelled; "cyclic|noreuse" rows from --check-noreuse are compared against the matching reuse rows."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modality_probe.labels import (LABELS, bootstrap, combine, is_solved, label, luck_floor,  # noqa: E402
                                   parse_frac)
from modality_probe.orders import cyclic_indices  # noqa: E402
from modality_probe.parse import parse_mc, parse_yn  # noqa: E402

SETTINGS = ("t", "a", "v", "av")
EXPECT_TOKENS = {"t": (False, False), "a": (True, False), "v": (False, True), "av": (True, True)}  # (audio, video)


def load_rows(dirs: list[Path]) -> list[dict]:
    rows, seen = [], set()
    for d in dirs:
        for f in sorted(d.glob("*/rows_*.jsonl")):
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = (r["model"], r["bench"], r["item_id"], r["setting"], r["mode"], r["order_idx"])
                if key not in seen:  # a group rerun after a requeue: keep the first copy
                    seen.add(key)
                    rows.append(r)
    return rows


def groups(rows: list[dict]) -> dict[tuple, list[dict]]:
    g = defaultdict(list)
    for r in rows:
        g[(r["bench"], r["model"], r["item_id"], r["setting"])].append(r)
    for v in g.values():
        v.sort(key=lambda r: r["order_idx"])
    return {k: v for k, v in g.items() if len(v) == v[0]["n_orders"]}


def item_labels(G: dict, frac: Fraction, subset: str) -> dict[tuple, dict]:
    """(bench, model, item) -> {"n": {setting: n_correct}, "m": orders used, "solved": {...}, "label"} for items with
    all four settings. subset "all" uses every order run, "cyclic" only the cyclic shifts among them."""
    by_item = defaultdict(dict)
    for (b, m, i, s), rs in G.items():
        by_item[(b, m, i)][s] = rs
    out = {}
    for key, per in by_item.items():
        if set(per) != set(SETTINGS):
            continue
        n, solved, used = {}, {}, None
        for s, rs in per.items():
            if subset == "cyclic" and rs[0]["k"]:  # yes / no items have one order; nothing to subset
                r0 = rs[0]
                idx = cyclic_indices([tuple(r["order"]) for r in rs], r0["k"], r0["n_fixed"])
                rs = [rs[j] for j in idx]
            n[s] = sum(r["correct"] for r in rs)
            used = len(rs)
            solved[s] = is_solved(n[s], len(rs), frac)
        out[key] = {"n": n, "m": used, "solved": solved, "label": label(solved), "k": per["av"][0]["k"] or 2,
                    "task_type": per["av"][0]["task_type"], "cluster": per["av"][0].get("cluster")}
    return out


def with_either(L: dict) -> dict:
    """Adds model "either": per setting solved if any model solves it (items run by every model only)."""
    models = sorted({m for _, m, _ in L})
    by = defaultdict(dict)
    for (b, m, i), v in L.items():
        by[(b, i)][m] = v
    out = dict(L)
    if len(models) > 1:
        for (b, i), per in by.items():
            if len(per) == len(models):
                s = combine([per[m]["solved"] for m in models])
                out[(b, "either", i)] = {"n": {}, "m": None, "solved": s, "label": label(s), "k": per[models[0]]["k"],
                                         "task_type": per[models[0]]["task_type"],
                                         "cluster": per[models[0]].get("cluster")}
    return out


def load_items(dirs: list[Path]) -> dict[tuple[str, str], dict]:
    """(bench, item id) -> item, from the run dirs' <bench>/items*.jsonl."""
    out = {}
    for d in dirs:
        for f in sorted(d.glob("*/items*.jsonl")):
            for line in f.read_text().splitlines():
                it = json.loads(line)
                out[(it["bench"], it["id"])] = it
    return out


def reparse(rows: list[dict], items: dict) -> int:
    """Re-parse every stored reply with the current parser; returns how many parsed answers changed."""
    changed = 0
    for r in rows:
        it = items.get((r["bench"], r["item_id"]))
        if it is None:
            continue
        if r["k"]:
            slot = parse_mc(r["gen"], [it["options"][x] for x in r["order"]])
            picked = r["order"][slot] if slot is not None else None
        else:
            slot = picked = parse_yn(r["gen"])
        changed += slot != r["parsed_slot"]
        r["parsed_slot"], r["picked"], r["correct"] = slot, picked, picked == r["gold"]
    return changed


def extra_modes(spec: str) -> list[str]:
    """';'-separated mode names (a mode such as "yn:1,2,3|reuse" contains commas)."""
    return [m for m in spec.split(";") if m]


def merge_yn_forms(rows: list[dict], mode: str, extra_modes: list[str]) -> int:
    """Yes / no rows of extra_modes (forms added by a later run, e.g. "yn:1,2,3|reuse") join the main mode's groups.
    A form-0-only row (order []) gets order [0]. order_idx / n_orders are renumbered per group. Returns rows moved."""
    moved = 0
    for r in rows:
        if r["k"] == 0 and r["mode"] in extra_modes:
            r["mode"] = mode
            moved += 1
    g = defaultdict(list)
    for r in rows:
        if r["k"] == 0 and r["mode"] == mode:
            r["order"] = list(r["order"]) or [0]
            g[(r["bench"], r["model"], r["item_id"], r["setting"])].append(r)
    for rs in g.values():
        forms = {}
        for r in rs:  # one row per form (a form run twice keeps its first row)
            forms.setdefault(r["order"][0], r)
        for r in rs:
            if forms[r["order"][0]] is not r:
                r["mode"] = "dup|" + mode
        keep = sorted(forms.values(), key=lambda r: r["order"][0])
        for j, r in enumerate(keep):
            r["order_idx"], r["n_orders"] = j, len(keep)
    return moved


def bias_corrected(rows: list[dict]) -> list[dict]:
    """Copies of the yes / no rows with correctness from bias-corrected p(yes): per model, benchmark, setting and form,
    the mean log-odds of p(yes) over items is subtracted, and the answer is yes if the corrected log-odds is > 0 (no
    gold labels used). MC rows are returned unchanged."""
    lo = {}
    for r in rows:
        if r["k"] == 0:
            p = min(max(r["letter_p"][0], 1e-6), 1 - 1e-6)
            lo[id(r)] = math.log(p / (1 - p))
    mean = defaultdict(list)
    for r in rows:
        if r["k"] == 0:
            mean[(r["model"], r["bench"], r["setting"], (r["order"] or [0])[0])].append(lo[id(r)])
    mean = {k: sum(v) / len(v) for k, v in mean.items()}
    out = []
    for r in rows:
        if r["k"] == 0:
            yes = lo[id(r)] - mean[(r["model"], r["bench"], r["setting"], (r["order"] or [0])[0])] > 0
            r = dict(r, correct=("yes" if yes else "no") == r["gold"])
        out.append(r)
    return out


def balanced_acc(rs: list[dict]) -> float | None:
    """Mean of the accuracies on gold-yes and gold-no rows (yes / no only)."""
    by = defaultdict(list)
    for r in rs:
        by[r["gold"]].append(r["correct"])
    if set(by) != {"yes", "no"}:
        return None
    return round(sum(sum(v) / len(v) for v in by.values()) / 2, 4)


def item_groups(items: dict, benches: set[str], data_root: str | None) -> dict[tuple[str, str], str]:
    """(bench, item id) -> group, from the items' "group" field, or from the benchmark's converter for runs whose
    items files predate the field (needs --data-root)."""
    out = {k: it["group"] for k, it in items.items() if it.get("group")}
    from modality_probe import items as items_mod
    for b in benches:
        if any(k[0] == b for k in out) or not data_root or b not in items_mod.CONVERTERS or b == "fourball":
            continue
        for it in items_mod.CONVERTERS[b](Path(data_root) / b):
            if it.get("group"):
                out[(b, it["id"])] = it["group"]
    return out


def group_scores(L: dict, grp: dict) -> list[dict]:
    """Per bench, model, task type ("all" too) and setting: items solved and groups solved (a group counts only if
    every item in it is solved)."""
    cells = defaultdict(lambda: defaultdict(list))
    for (b, m, i), v in L.items():
        g = grp.get((b, i))
        if g is None:
            continue
        for tt in ("all", v["task_type"]):
            cells[(b, m, tt)][g].append(v["solved"])
    out = []
    for (b, m, tt), gs in sorted(cells.items()):
        for s in SETTINGS:
            items_solved = [x[s] for vs in gs.values() for x in vs]
            out.append({"bench": b, "model": m, "task_type": tt, "setting": s, "items": len(items_solved),
                        "item_solved": round(sum(items_solved) / len(items_solved), 4), "groups": len(gs),
                        "group_size": max(len(vs) for vs in gs.values()),
                        "groups_all_solved": sum(all(x[s] for x in vs) for vs in gs.values())})
    return out


def fmt_ci(t: tuple) -> str:
    return f"{100 * t[0]:.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="", help="main pass mode (default: the most common reuse mode)")
    ap.add_argument("--threshold", default="2/3")
    ap.add_argument("--sensitivity", default="1/2,2/3,3/4,1")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", default=os.environ.get("AV_DATA_ROOT"),
                    help="for group ids of runs whose items files lack them (benchmark converters)")
    ap.add_argument("--reparse", action="store_true", help="re-parse stored replies with the current parser")
    ap.add_argument("--yn-extra-modes", default="yn:1,2,3|reuse",
                    help="modes whose yes/no rows add forms to the main mode's groups (';'-separated: mode names "
                         "contain commas)")
    ap.add_argument("--wandb", default="", help="log to W&B project av-integration under this run name")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.runs)
    extra = extra_modes(args.yn_extra_modes)
    modes = Counter(r["mode"] for r in rows if r["mode"] not in extra)
    mode = args.mode or max((m for m in modes if m.endswith("|reuse")), key=lambda m: modes[m], default=None) \
        or modes.most_common(1)[0][0]
    items_all = load_items(args.runs)
    n_reparsed = reparse(rows, items_all) if args.reparse else None
    n_moved = merge_yn_forms(rows, mode, extra)
    main_rows = [r for r in rows if r["mode"] == mode]
    G = groups(main_rows)
    frac = parse_frac(args.threshold)
    M: dict = {"mode": mode, "rows": len(main_rows), "groups": len(G), "threshold": args.threshold}
    lines = [f"mode {mode}: {len(main_rows)} rows, {len(G)} complete item-setting groups; threshold {args.threshold}"]
    if n_reparsed is not None:
        lines.append(f"re-parsed all replies with the current parser: {n_reparsed} parsed answers changed")
        M["reparsed_changed"] = n_reparsed
    if n_moved:
        lines.append(f"yes/no forms merged from {extra}: {n_moved} rows")

    # ---------------------------------------------------------------- per setting
    ps_rows = []
    by_bms = defaultdict(list)
    for (b, m, i, s), rs in G.items():
        by_bms[(b, m, s)].append(rs)
    unparsed = []
    for (b, m, s), gs in sorted(by_bms.items()):
        rs = [r for g in gs for r in g]
        parsed = [r for r in rs if r["parsed_slot"] is not None]
        def lp_pick(r):  # first-step argmax as a slot, or "yes" / "no"
            j = max(range(len(r["letter_p"])), key=lambda i: r["letter_p"][i])
            return j if r["k"] else ("yes", "no")[j]
        agree = [r for r in parsed if lp_pick(r) == r["parsed_slot"]]
        exp_a, exp_v = EXPECT_TOKENS[s]
        bad_tok = sum(1 for g in gs if (g[0]["n_aud"] > 0) != exp_a or (g[0]["n_vid"] > 0) != exp_v)
        secs = [g[0]["t_proc"] + g[0]["t_prefill"] + g[0]["t_orders"] for g in gs]
        row = {"bench": b, "model": m, "setting": s, "items": len(gs), "rows": len(rs),
               "acc": round(sum(r["correct"] for r in rs) / len(rs), 4), "bal_acc": balanced_acc(rs),
               "parse_rate": round(len(parsed) / len(rs), 4),
               "letterp_agree": round(len(agree) / len(parsed), 4) if parsed else None,
               "letter_mass_median": sorted(r["letter_mass"] for r in rs)[len(rs) // 2],
               "hit_max": sum(r["hit_max"] for r in rs),
               "n_aud_max": max(g[0]["n_aud"] for g in gs), "n_vid_max": max(g[0]["n_vid"] for g in gs),
               "n_tok_mean": round(sum(g[0]["n_tok"] for g in gs) / len(gs), 1), "token_check_fail": bad_tok,
               "sec_per_item_setting": round(sum(secs) / len(secs), 3),
               "mem_peak_gb_max": max(g[0]["mem_peak_gb"] for g in gs)}
        ps_rows.append(row)
        unparsed += [{"bench": b, "model": m, "setting": s, "item_id": r["item_id"], "order_idx": r["order_idx"],
                      "gen": r["gen"]} for r in rs if r["parsed_slot"] is None]
    write_csv(out / "per_setting.csv", ps_rows)
    write_csv(out / "unparsed.csv", unparsed or [{"bench": "", "model": "", "setting": "", "item_id": "",
                                                  "order_idx": "", "gen": ""}])
    lines.append("\nper setting (acc over orders, parse rate, letter-p argmax == parsed, token check, s/item-setting):")
    for r in ps_rows:
        bal = f" bal_acc {r['bal_acc']:.3f}" if r["bal_acc"] is not None else ""
        lines.append(f"  {r['bench']:10s} {r['model']:7s} {r['setting']:3s} n={r['items']:3d} acc {r['acc']:.3f}{bal} "
                     f"parse {r['parse_rate']:.3f} lp-agree {r['letterp_agree']} "
                     f"mass_med {r['letter_mass_median']:.3f} hit_max {r['hit_max']} aud {r['n_aud_max']} "
                     f"vid {r['n_vid_max']} tokfail {r['token_check_fail']} "
                     f"{r['sec_per_item_setting']:.2f}s {r['mem_peak_gb_max']}GB")
    acc = {(r["bench"], r["model"], r["setting"]): r["acc"] for r in ps_rows}
    for b, m in sorted({(r["bench"], r["model"]) for r in ps_rows}):
        if all((b, m, s) in acc for s in SETTINGS):
            gap = acc[(b, m, "av")] - max(acc[(b, m, "a")], acc[(b, m, "v")])
            lines.append(f"  {b:10s} {m:7s} av - max(a, v) accuracy {gap:+.3f}")
            M[f"av_minus_max_av/{b}/{m}"] = round(gap, 4)
    M["token_check_fail"] = sum(r["token_check_fail"] for r in ps_rows)
    n_rows = sum(r["rows"] for r in ps_rows)
    M["parse_rate"] = round(sum(r["parse_rate"] * r["rows"] for r in ps_rows) / max(1, n_rows), 4)
    top = Counter((u["model"], u["setting"], u["gen"].strip()[:80]) for u in unparsed).most_common(15)
    lines.append(f"\nunparsed replies: {len(unparsed)}; most common:")
    lines += [f"  {c:4d}  {m} {s}: {g!r}" for (m, s, g), c in top]

    # ---------------------------------------------------------------- labels
    L = with_either(item_labels(G, frac, "all"))
    lab_rows = []
    for (b, m, i), v in sorted(L.items()):
        lab_rows.append({"bench": b, "model": m, "item_id": i, "task_type": v["task_type"], "orders": v["m"],
                         **{f"n_{s}": v["n"].get(s, "") for s in SETTINGS},
                         **{f"solved_{s}": int(v["solved"][s]) for s in SETTINGS}, "label": v["label"]})
    write_csv(out / "labels.csv", lab_rows)
    grp = item_groups(items_all, {k[0] for k in L}, args.data_root)
    if grp:
        gs_rows = group_scores(L, grp)
        write_csv(out / "group_scores.csv", gs_rows)
        lines.append("\ngroup scores (matched items; a group is solved only if all its items are; all task types):")
        for r in gs_rows:
            if r["task_type"] == "all":
                lines.append(f"  {r['bench']:10s} {r['model']:7s} {r['setting']:3s} "
                             f"items solved {r['item_solved']:.3f} groups all-solved {r['groups_all_solved']}/"
                             f"{r['groups']} (size {r['group_size']})")
                M[f"groups_all_solved/{r['bench']}/{r['model']}/{r['setting']}"] = r["groups_all_solved"]
    share_rows = []
    views = [("raw", G)]
    if any(rs[0]["k"] == 0 for rs in G.values()):  # yes / no items: add the bias-corrected view
        views.append(("bias_corrected", groups(bias_corrected(main_rows))))
    ths = [args.threshold] + [t for t in args.sensitivity.split(",") if t and t != args.threshold]
    for (view, GV), th in [(v, t) for v in views for t in ths]:
        f = parse_frac(th)
        Lt = with_either(item_labels(GV, f, "all"))
        cells = defaultdict(list)
        for (b, m, i), v in Lt.items():
            cells[(b, "all", m)].append(v)
            cells[(b, v["task_type"], m)].append(v)
        for (b, tt, m), vs in sorted(cells.items()):
            bs = bootstrap([v["label"] for v in vs], args.n_boot, args.seed, [v.get("cluster") for v in vs])
            n_ord = next((v["m"] for v in vs if v["m"]), None)
            share_rows.append({"view": view, "threshold": th, "bench": b, "task_type": tt, "model": m, "n": len(vs),
                               "luck_floor": luck_floor(n_ord, f, vs[0]["k"]) if n_ord else "",
                               **{c: round(bs[c][0], 4) for c in LABELS},
                               **{f"{c}_lo": round(bs[c][1], 4) for c in LABELS},
                               **{f"{c}_hi": round(bs[c][2], 4) for c in LABELS},
                               "shortcut_solvable": round(sum(bs[c][0] for c in ("TEXT", "A", "V", "A|V")), 4),
                               "needs_both_upper": round(bs["A+V"][0] + bs["UNSOLVED"][0], 4),
                               "demonstrated_av": round(bs["A+V"][0], 4)})
    write_csv(out / "label_shares.csv", share_rows)
    lines.append(f"\nlabel shares, % [95% bootstrap CI] (all task types; threshold rows):")
    for r in share_rows:
        if r["task_type"] == "all":
            luck = f"{r['luck_floor']:.1e}" if r["luck_floor"] != "" else "-"
            lines.append(f"  {r['view'][:4]} th {r['threshold']:4s} {r['bench']:10s} {r['model']:7s} n={r['n']:3d} "
                         f"luck {luck} "
                         + " ".join(f"{c} {fmt_ci((r[c], r[c + '_lo'], r[c + '_hi']))}" for c in LABELS)
                         + f" | shortcut {100 * r['shortcut_solvable']:.1f} needs-both<= "
                           f"{100 * r['needs_both_upper']:.1f} A+V {100 * r['demonstrated_av']:.1f}")

    # ---------------------------------------------------------------- cyclic-4 vs all orders
    try:
        Lc = with_either(item_labels(G, frac, "cyclic"))
        agree = defaultdict(lambda: [0, 0])
        sagree = defaultdict(lambda: [0, 0])
        for key, v in L.items():
            if key in Lc:
                b, m, _ = key
                agree[(b, m)][0] += v["label"] == Lc[key]["label"]
                agree[(b, m)][1] += 1
                for s in SETTINGS:
                    sagree[(b, m)][0] += v["solved"][s] == Lc[key]["solved"][s]
                    sagree[(b, m)][1] += 1
        lines.append("\ncyclic-4 vs all-orders agreement (labels; per-setting solved flags):")
        for (b, m), (a, n) in sorted(agree.items()):
            sa, sn = sagree[(b, m)]
            lines.append(f"  {b:10s} {m:7s} labels {a}/{n} = {a / n:.3f}; solved flags {sa}/{sn} = {sa / sn:.3f}")
            M[f"cyc_vs_all_label_agree/{b}/{m}"] = round(a / n, 4)
    except ValueError as e:  # the main order set does not contain the cyclic shifts
        lines.append(f"\ncyclic-4 vs all: not computed ({e})")

    # ---------------------------------------------------------------- reuse check
    chk = [r for r in rows if r["mode"] == "cyclic|noreuse"]
    if chk:
        ref = {(r["bench"], r["model"], r["item_id"], r["setting"], tuple(r["order"])): r for r in main_rows}
        same_ans = same_txt = n = 0
        maxdp = 0.0
        t_ref, t_chk = defaultdict(list), defaultdict(list)
        for r in chk:
            q = ref.get((r["bench"], r["model"], r["item_id"], r["setting"], tuple(r["order"])))
            if q is None:
                continue
            n += 1
            same_ans += q["parsed_slot"] == r["parsed_slot"]
            same_txt += q["gen"] == r["gen"]
            maxdp = max(maxdp, max(abs(x - y) for x, y in zip(q["letter_p"], r["letter_p"])))
        for (b, m, i, s), rs in groups(chk).items():
            t_chk[m].append((rs[0]["t_proc"] + rs[0]["t_orders"]) / rs[0]["n_orders"])
            g = G.get((b, m, i, s))
            if g:
                t_ref[m].append((g[0]["t_proc"] + g[0]["t_prefill"] + g[0]["t_orders"]) / g[0]["n_orders"])
        lines.append(f"\nreuse vs no-reuse (cyclic orders, {n} matched rows): same parsed answer {same_ans}/{n}, "
                     f"same text {same_txt}/{n}, max |letter p diff| {maxdp:.4f}")
        M.update(reuse_same_answer=f"{same_ans}/{n}", reuse_same_text=f"{same_txt}/{n}", reuse_max_dp=round(maxdp, 4))
        for m in sorted(t_chk):
            a = sum(t_ref[m]) / len(t_ref[m]) if t_ref[m] else float("nan")
            c = sum(t_chk[m]) / len(t_chk[m])
            lines.append(f"  {m}: s per order with reuse {a:.3f} (24-order groups) vs without {c:.3f} (x{c / a:.1f})")
            M[f"s_per_order_reuse/{m}"], M[f"s_per_order_noreuse/{m}"] = round(a, 4), round(c, 4)

    # ---------------------------------------------------------------- cost
    lines.append("\nGPU time per item (4 settings, main order set, one process on one GPU) and per 1,000 items:")
    per_item = defaultdict(lambda: defaultdict(float))
    for (b, m, i, s), rs in G.items():
        per_item[(b, m)][i] += rs[0]["t_proc"] + rs[0]["t_prefill"] + rs[0]["t_orders"]
    for (b, m), d in sorted(per_item.items()):
        sec = sum(d.values()) / len(d)
        lines.append(f"  {b:10s} {m:7s} {sec:.1f} s/item -> {sec * 1000 / 3600:.2f} GPU-h per 1,000 items")
        M[f"gpu_h_per_1000/{b}/{m}"] = round(sec * 1000 / 3600, 3)
    (out / "metrics.json").write_text(json.dumps(M, indent=2) + "\n")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if args.wandb:
        log_wandb(args, M, main_rows, lab_rows, share_rows, out)


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def log_wandb(args, M: dict, rows: list[dict], lab_rows: list[dict], share_rows: list[dict], out: Path) -> None:
    """Config, summary metrics, and per-row / per-item tables as an artifact (run.log tables truncate at 10,000)."""
    import wandb

    cfgs = {str(d): json.loads((d / "config.json").read_text()) for d in args.runs if (d / "config.json").exists()}
    run = wandb.init(project="av-integration", name=args.wandb, group="modality-probe", job_type="eval",
                     config={"summarize": vars(args) | {"runs": [str(d) for d in args.runs], "out": str(out)},
                             "run_configs": cfgs})
    run.summary.update(M)
    keep = ["model", "bench", "item_id", "task_type", "setting", "mode", "order_idx", "order", "gold", "parsed_slot",
            "picked", "correct", "gen", "letter_p", "letter_mass", "n_tok", "n_aud", "n_vid", "n_gen", "hit_max"]
    art = wandb.Artifact(f"{args.wandb}-tables", type="results")
    for name, rs, cols in (("per_row", rows, keep), ("labels", lab_rows, None), ("label_shares", share_rows, None)):
        cols = cols or list(rs[0])
        data = [[json.dumps(r[c]) if isinstance(r[c], (list, dict)) else (None if r[c] == "" else r[c]) for c in cols]
                for r in rs]
        for j in range(len(cols)):  # W&B tables need one type per column: mixed columns (int and float) become str
            if len({type(row[j]) for row in data if row[j] is not None}) > 1:
                for row in data:
                    row[j] = None if row[j] is None else str(row[j])
        t = wandb.Table(columns=cols, data=data)
        assert len(t.data) == len(rs), (name, len(t.data), len(rs))
        art.add(t, name)
    for f in sorted(out.iterdir()):
        art.add_file(str(f))
    run.log_artifact(art)
    print(f"wandb: {run.url}")
    run.finish()


if __name__ == "__main__":
    main()
