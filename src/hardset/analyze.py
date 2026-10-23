"""Hard-set funnel for AVQA val: description-based judge (stages 1-2) + direct blind-model tests (stage 3).

Funnel (each step keeps the items that pass it):
  valid           no duplicate choices; judge says the gold choice is supported (p >= 0.5) and no other choice is
                  also correct (p < 0.5), both from the two descriptions together
  judge: not text      judge without descriptions does not solve it (solve = gold in >= 3 of 4 rotations)
  judge: not visual    judge with the visual description only does not solve it
  judge: not audio     judge with the audio description only does not solve it
  judge: both          judge with both descriptions solves it
  direct: vision wrong every vision-only model (Qwen2.5-VL, Omni vision) is right in < half of the rotations
  direct: text wrong   every text-only model (Qwen2.5, Omni text) is right in < half of the rotations
Final set = all steps. Also reported: the set from the direct vision test alone (AVQA-Hard style, improved),
overlap with AVQA-Hard, how the AV and audio-only models do on the final set, and a review sheet.

Usage: python -I src/hardset/analyze.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
HS = os.path.join(ROOT, "hardset")
RES = os.path.join(ROOT, "probe_results", "avqa_val")
OUT = os.path.join(ROOT, "analysis", "hardset")
os.makedirs(OUT, exist_ok=True)
VISION, TEXT, AUDIO, AV = ["qwen_vl", "omni_vision"], ["qwen_text", "omni_text"], ["qwen_audio", "omni_audio"], ["omni_av"]
lines = []


def md(line: str = "") -> None:
    lines.append(line)


def md_table(df: pd.DataFrame, index: bool = True) -> None:
    md(df.to_markdown(index=index))
    md()


def pct(x: float) -> float:
    return round(100 * float(x), 1)


with open(os.path.join(ROOT, "probe_items", "avqa_val.jsonl")) as f:
    raw = [json.loads(line) for line in f]
items = pd.DataFrame(raw)
items = pd.concat([items.drop(columns="meta"), pd.json_normalize(items.meta)], axis=1).set_index("item_id")
judge = pd.read_csv(os.path.join(HS, "judge.csv")).drop_duplicates("item_id", keep="last").set_index("item_id")
with open(os.path.join(HS, "descriptions.jsonl")) as f:
    desc = pd.DataFrame([json.loads(line) for line in f]).drop_duplicates("video_name", keep="last").set_index("video_name")
items = items.loc[items.index.intersection(judge.index)]
j = judge.loc[items.index]

probes = {}
for p in VISION + TEXT + AUDIO + AV:
    path = os.path.join(RES, f"{p}.csv")
    if os.path.exists(path):
        r = pd.read_csv(path).drop_duplicates("item_id", keep="last").set_index("item_id")
        probes[p] = r.reindex(items.index)

md("# AVQA val hard set: per-modality descriptions + judge + direct blind tests")
md()
md(f"Items with descriptions and judge results: {len(items):,}. Direct probes available: "
   f"{', '.join(probes) or 'none'}.")
md()


def solved(cond: str) -> pd.Series:
    return j[f"{cond}_n_correct"] >= 3


def wrong(p: str) -> pd.Series:
    r = probes[p]
    return (r.n_correct < r.k / 2).fillna(False)


steps = [
    ("valid (no duplicate choices, gold supported, no other choice correct)",
     ~items.duplicate_choices & (j.p_supported >= 0.5) & (j.p_other_correct < 0.5)),
    ("judge: not solvable without descriptions", ~solved("none")),
    ("judge: not solvable from the visual description", ~solved("visual")),
    ("judge: not solvable from the audio description", ~solved("audio")),
    ("judge: solvable from both descriptions", solved("both")),
]
if all(p in probes for p in VISION):
    steps.append(("direct: every vision-only model wrong", np.logical_and.reduce([wrong(p) for p in VISION])))
if all(p in probes for p in TEXT):
    steps.append(("direct: every text-only model wrong", np.logical_and.reduce([wrong(p) for p in TEXT])))
keep = pd.Series(True, index=items.index)
funnel = [{"step": "all scored AVQA val items", "items left": len(items), "% of all": 100.0}]
for name, mask in steps:
    keep &= pd.Series(np.asarray(mask), index=items.index)
    funnel.append({"step": name, "items left": int(keep.sum()), "% of all": pct(keep.mean())})
md("## Funnel")
md()
md_table(pd.DataFrame(funnel), index=False)
final = items.index[keep]

md("Judge accuracy by condition (solved = gold in >= 3 of 4 rotations; 'cannot tell' = the judge's top answer "
   "was E in >= 3 rotations):")
md()
md_table(pd.DataFrame({c: {"solved (%)": pct(solved(c).mean()),
                           "mostly 'cannot tell' (%)": pct((j[f"{c}_n_cannot"] >= 3).mean()),
                           "mean p(gold)": round(j[f"{c}_p_gold"].mean(), 3)} for c in ["none", "visual", "audio", "both"]}).T)

judge_both = steps[1][1] & steps[2][1] & steps[3][1] & steps[4][1] & steps[0][1]
md("Where the two signals agree or disagree (valid items only):")
md()
if all(p in probes for p in VISION):
    vis_wrong = np.logical_and.reduce([wrong(p) for p in VISION])
    valid = np.asarray(steps[0][1])
    md_table(pd.DataFrame({
        "": ["judge says needs both", "judge says a single modality / no media suffices"],
        "vision models wrong": [int((judge_both & vis_wrong).sum()), int((valid & ~judge_both & vis_wrong).sum())],
        "some vision model right": [int((judge_both & ~vis_wrong).sum()), int((valid & ~judge_both & ~vis_wrong).sum())],
    }), index=False)
    md("Read: filtering on 'vision models wrong' alone (AVQA-Hard style, but multi-model and multi-frame) keeps the "
       "whole left column; its bottom cell is items that the judge finds answerable from one description or from "
       "the question alone, which the description stage removes.")
    md()

if len(final):
    by = pd.DataFrame({
        "final set": items.loc[final].question_type.value_counts(),
        "all AVQA val": items.question_type.value_counts()})
    by["final / all (%)"] = (100 * by["final set"] / by["all AVQA val"]).round(1)
    md("## Final set by question type")
    md()
    md_table(by.fillna(0).sort_values("all AVQA val", ascending=False))
    md(f"AVQA's own modality tag on the final set: "
       f"{items.loc[final].relation.value_counts().to_dict()}; VGGSound-train clips: "
       f"{pct((items.loc[final].vgg_split == 'train').mean())}%.")
    md()
    perf = []
    for p in VISION + TEXT + AUDIO + AV:
        if p in probes:
            r = probes[p].loc[final]
            perf.append({"probe": p, "accuracy over rotations (%)": pct((r.n_correct / r.k).mean()),
                         "solved (%)": pct((r.n_correct >= 3).mean())})
    md("Models on the final set (the set is defined by vision-only and text-only failure, so those rows are low by "
       "construction; the audio and audio+video rows are the test):")
    md()
    md_table(pd.DataFrame(perf).set_index("probe"))

vis_insuff = pd.Index([])
if all(p in probes for p in VISION):
    vmask = steps[0][1] & steps[1][1] & pd.Series(np.logical_and.reduce([wrong(p) for p in VISION]), index=items.index)
    vis_insuff = items.index[np.asarray(vmask)]
    md("## Looser set: vision-insufficient")
    md()
    md(f"Valid, not solvable by the judge from the question alone, and every vision-only model wrong: "
       f"{len(vis_insuff):,} items. What the judge can solve them from:")
    md()
    jv = j.loc[vis_insuff]
    md_table(pd.Series({
        "visual description": pct((jv.visual_n_correct >= 3).mean()),
        "audio description": pct((jv.audio_n_correct >= 3).mean()),
        "both descriptions": pct((jv.both_n_correct >= 3).mean()),
        "only both (needs both)": pct(((jv.both_n_correct >= 3) & (jv.visual_n_correct < 3)
                                       & (jv.audio_n_correct < 3)).mean())}).to_frame("solved (%)"))
    perf = []
    for p in AUDIO + AV:
        if p in probes:
            r = probes[p].loc[vis_insuff]
            perf.append({"probe": p, "accuracy over rotations (%)": pct((r.n_correct / r.k).mean()),
                         "solved (%)": pct((r.n_correct >= 3).mean())})
    if perf:
        md("Audio and audio+video models on this set:")
        md()
        md_table(pd.DataFrame(perf).set_index("probe"))

hard_path = None
for dp, _, fns in os.walk(os.path.join(ROOT, "avqa/meta/avqa_hard")):
    hard_path = next((os.path.join(dp, fn) for fn in fns if fn.endswith(".parquet")), hard_path)
if hard_path:
    hard = pd.read_parquet(hard_path)
    hard_ids = set("avqa_" + hard["id"].astype(int).astype(str))
    in_hard = items.index.isin(hard_ids)
    md("## Overlap with AVQA-Hard")
    md()
    md(f"AVQA-Hard items among the scored items: {int(in_hard.sum()):,}. Of these, "
       f"{pct(keep[in_hard].mean())}% are in our final set; the rest fail at:")
    md()
    first_fail = pd.Series("passes all", index=items.index)
    k2 = pd.Series(True, index=items.index)
    for name, mask in steps:
        m = pd.Series(np.asarray(mask), index=items.index)
        first_fail[k2 & ~m] = name
        k2 &= m
    md_table(first_fail[in_hard].value_counts().to_frame("AVQA-Hard items"))
    md(f"Of our final set, {pct(pd.Series(final).isin(hard_ids).mean()) if len(final) else 0}% is in AVQA-Hard.")
    md()

# outputs
with open(os.path.join(ROOT, "probe_items", "avqa_hard_av.jsonl"), "w") as f:
    for it in raw:
        if it["item_id"] in set(final):
            f.write(json.dumps(it) + "\n")
with open(os.path.join(ROOT, "probe_items", "avqa_vision_insufficient.jsonl"), "w") as f:
    for it in raw:
        if it["item_id"] in set(vis_insuff):
            f.write(json.dumps(it) + "\n")
rng = np.random.default_rng(0)
invalid = items.index[~np.asarray(steps[0][1])]
loose = vis_insuff.difference(final)
sample = list(rng.choice(final, size=min(100, len(final)), replace=False)) + \
         list(rng.choice(loose, size=min(100, len(loose)), replace=False)) + \
         list(rng.choice(invalid, size=min(50, len(invalid)), replace=False))
rv = items.loc[sample, ["question_type", "question", "choices", "answer", "video_name", "video"]].copy()
rv["set"] = ["final" if i in set(final) else "vision-insufficient" if i in set(loose) else "judged invalid"
             for i in rv.index]
rv["gold"] = [c[a] for c, a in zip(rv.choices, rv.answer)]
rv["visual description"] = desc.visual.reindex(rv.video_name).values
rv["audio description"] = desc.audio.reindex(rv.video_name).values
rv = rv.join(j[["none_n_correct", "visual_n_correct", "audio_n_correct", "both_n_correct", "p_supported",
                "p_other_correct"]])
rv["reviewer: gold correct? (y/n)"] = ""
rv["reviewer: needs audio and video? (y/n)"] = ""
rv.to_csv(os.path.join(OUT, "review_sheet.csv"))
md(f"Outputs: `probe_items/avqa_hard_av.jsonl` ({len(final):,} items), `probe_items/avqa_vision_insufficient.jsonl` "
   f"({len(vis_insuff):,} items), `analysis/hardset/review_sheet.csv` "
   f"({(rv.set == 'final').sum()} final + {(rv.set == 'vision-insufficient').sum()} vision-insufficient + "
   f"{(rv.set == 'judged invalid').sum()} judged invalid, with both descriptions).")
with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
