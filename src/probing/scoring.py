"""Scoring rules shared by the probes and the W&B logger."""
from collections import defaultdict

SINGLE = ["text", "vision", "audio"]


def solved(n_correct: int, k: int) -> bool:
    """A k-choice question is solved when the gold answer wins in >= 3 of 4 cyclic orderings (all orderings for 2 or 3
    choices)."""
    return n_correct >= (3 if k == 4 else k)


def mcq_summary(rows: list[dict], conditions: list[str]) -> dict:
    """Per question type (and "ALL"): solved rate and mean accuracy over orderings per condition, how many questions no
    single input solves (pass_blind), and how many of those full input solves (needs_both)."""
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r)
        by_type["ALL"].append(r)
    out = {}
    for t, sub in sorted(by_type.items(), key=lambda x: -len(x[1])):
        sol = {c: [solved(r[f"{c}_n_correct"], r["k"]) for r in sub] for c in conditions}
        blind = [not any(sol[c][i] for c in SINGLE) for i in range(len(sub))]
        out[t] = {"n": len(sub),
                  "solved": {c: round(sum(sol[c]) / len(sub), 3) for c in conditions},
                  "accuracy": {c: round(sum(r[f"{c}_n_correct"] / r["k"] for r in sub) / len(sub), 4) for c in conditions},
                  "pass_blind": sum(blind), "needs_both": sum(b and a for b, a in zip(blind, sol["av"]))}
    return out


def auc(pos: list[float], neg: list[float]) -> float:
    """Probability that a random positive scores above a random negative (ties count half)."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def yesno_summary(rows: list[dict], conditions: list[str]) -> dict:
    """Per task (rows carry "task", "label" and p_yes_<cond>): accuracy at p_yes >= 0.5, share of yes answers, AUC,
    and how many questions full input gets right while every single input gets wrong (needs_both)."""
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    out = {}
    for t, sub in by_task.items():
        res = {"n": len(sub)}
        right = {}
        ys = [r["label"] == "Yes" for r in sub]
        for c in conditions:
            ps = [r[f"p_yes_{c}"] for r in sub]
            right[c] = [(p >= 0.5) == y for p, y in zip(ps, ys)]
            res[c] = {"acc": round(sum(right[c]) / len(sub), 3),
                      "yes_rate": round(sum(p >= 0.5 for p in ps) / len(sub), 3),
                      "auc": round(auc([p for p, y in zip(ps, ys) if y], [p for p, y in zip(ps, ys) if not y]), 3)}
        both = [right["av"][i] and not any(right[c][i] for c in SINGLE) for i in range(len(sub))]
        res["needs_both"] = sum(both)
        out[t] = res
    return out
