"""Multi-probe shortcut filter for AVQA val, comparison with AVQA-Hard, and validation of synthetic items.

A probe "solves" an item when it picks the gold answer in at least 75% of the cyclic choice orderings
(4 of 4 choices: 3 rotations; 3 or 2 choices: all rotations). Order-free baselines (text prior, embedding
matching) solve an item when the gold answer is their unique top choice.

AVQA val items get one label, in this priority order:
  text-solvable    a text-only probe solves it (Phase A prior, Qwen2.5 text, Omni text)
  vision-solvable  a vision-only probe solves it (CLIP, ImageBind vision, Qwen2.5-VL, Omni vision)
  audio-solvable   an audio-only probe solves it (CLAP, ImageBind audio, Qwen2-Audio, Omni audio)
  needs-both       no single-modality probe solves it, Omni with audio + video does
  unresolved       nothing solves it (hard, ambiguous or mislabelled)
The VGGSound-label oracle is reported alongside as a class-knowledge shortcut, not used for the label.

Usage: python -I src/analysis/shortcut_filter.py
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
ITEMS = os.path.join(ROOT, "probe_items")
RES = os.path.join(ROOT, "probe_results")
ANA = os.path.join(ROOT, "analysis")
OUT = os.path.join(ANA, "filter")
os.makedirs(OUT, exist_ok=True)

LLM_PROBES = ["qwen_text", "omni_text", "qwen_vl", "omni_vision", "qwen_audio", "omni_audio", "omni_av"]
GROUPS = {
    "text": ["text prior", "qwen_text", "omni_text"],
    "vision": ["CLIP vision", "ImageBind vision", "qwen_vl", "omni_vision"],
    "audio": ["CLAP audio", "ImageBind audio", "qwen_audio", "omni_audio"],
}
LABELS = ["text-solvable", "vision-solvable", "audio-solvable", "needs-both", "unresolved"]
REVIEW_PER_LABEL = {"needs-both": 100, "unresolved": 100, "audio-solvable": 50, "vision-solvable": 50, "text-solvable": 50}
SEED = 0

lines = []


def md(line: str = "") -> None:
    lines.append(line)


def md_table(df: pd.DataFrame, index: bool = True) -> None:
    md(df.to_markdown(index=index))
    md()


def pct(x: float) -> float:
    return round(100 * float(x), 1)


def load_items(family: str) -> pd.DataFrame:
    with open(os.path.join(ITEMS, f"{family}.jsonl")) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def load_probe(family: str, probe: str) -> pd.DataFrame:
    path = os.path.join(RES, family, f"{probe}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path).drop_duplicates("item_id", keep="last").set_index("item_id")
    need = np.where(df.k >= 4, np.ceil(0.75 * df.k), df.k)
    df["solved"] = df.n_correct >= need
    df["acc"] = df.n_correct / df.k
    return df


# ======================================================================== 1. AVQA val filter
items = load_items("avqa_val")
meta = pd.json_normalize(items.meta)
items = pd.concat([items.drop(columns="meta"), meta], axis=1).set_index("item_id")
md("# Multi-probe shortcut filter")
md()
md("## 1. AVQA val: which shortcut answers each question?")
md()

solved = pd.DataFrame(index=items.index)
base = pd.read_csv(os.path.join(ANA, "phaseA", "avqa_val_per_question_baselines.csv"))
base.index = "avqa_" + base.id.astype(str)
solved["text prior"] = base.acc_text_prior.reindex(items.index) == 1
solved["label oracle"] = base.acc_label_oracle.reindex(items.index) == 1
emb = pd.read_csv(os.path.join(ANA, "phaseB", "avqa_val_per_question_embedding_probes.csv"))
emb.index = "avqa_" + emb.id.astype(str)
for n in ["CLIP vision", "ImageBind vision", "CLAP audio", "ImageBind audio"]:
    solved[n] = emb[f"acc {n}"].reindex(items.index) == 1
avail = ["text prior", "CLIP vision", "ImageBind vision", "CLAP audio", "ImageBind audio"]
probe_res = {}
for p in LLM_PROBES:
    r = load_probe("avqa_val", p)
    if r is None:
        md(f"Missing probe results: {p} (excluded from the labels below).")
        continue
    probe_res[p] = r
    solved[p] = r.solved.reindex(items.index).fillna(False).astype(bool)
    avail.append(p)
md()
have_av = "omni_av" in probe_res
scored = items.index
for p in probe_res:
    scored = scored.intersection(probe_res[p].index)
solved, items = solved.loc[scored], items.loc[scored]
md(f"Items scored by every available probe: {len(scored):,}. Probes: {', '.join(avail)}.")
md()

flag = {g: solved[[c for c in cols if c in solved]].any(axis=1) for g, cols in GROUPS.items()}
label = np.select([flag["text"], flag["vision"], flag["audio"],
                   solved["omni_av"] if have_av else np.zeros(len(solved), bool)],
                  LABELS[:4], default="unresolved")
items["label"] = label
for g in GROUPS:
    items[f"{g}_solvable"] = flag[g].values
items["label_oracle_solves"] = solved["label oracle"].values

per_probe = pd.DataFrame({
    "solves (%)": [pct(solved[c].mean()) for c in avail],
}, index=avail)
for p in probe_res:
    per_probe.loc[p, "mean rotation accuracy (%)"] = pct(probe_res[p].acc.reindex(scored).mean())
    per_probe.loc[p, "single pass, original order (%)"] = pct(
        (probe_res[p].pred_orig.reindex(scored) == items.answer).mean())
md("Per probe: share of items it solves (>= 75% of orderings), its mean accuracy over orderings, and its "
   "accuracy from one pass in the original order (the AVQA-Hard style).")
md()
md_table(per_probe)

lab_tbl = items.label.value_counts().reindex(LABELS).fillna(0).astype(int).to_frame("items")
lab_tbl["%"] = (100 * lab_tbl["items"] / len(items)).round(1)
md("Item labels (first matching shortcut wins):")
md()
md_table(lab_tbl)

md("Non-exclusive view: how many items each modality alone can answer.")
md()
md_table(pd.DataFrame({
    "solvable by": ["text only", "vision only", "audio only", "vision or audio (any single modality)",
                    "class-label oracle"],
    "%": [pct(flag["text"].mean()), pct(flag["vision"].mean()), pct(flag["audio"].mean()),
          pct((flag["vision"] | flag["audio"]).mean()), pct(solved["label oracle"].mean())]}), index=False)

by_type = pd.crosstab(items.question_type, items.label).reindex(columns=LABELS, fill_value=0)
by_type = by_type[by_type.sum(axis=1) >= 50]
by_type_pct = (100 * by_type.div(by_type.sum(axis=1), axis=0)).round(1)
by_type_pct.insert(0, "n", by_type.sum(axis=1))
md("Labels by question type (% of the type):")
md()
md_table(by_type_pct)
rel = pd.crosstab(items.relation, items.label).reindex(columns=LABELS, fill_value=0)
rel_pct = (100 * rel.div(rel.sum(axis=1), axis=0)).round(1)
rel_pct.insert(0, "n", rel.sum(axis=1))
md("Labels by AVQA's own modality tag (question_relation):")
md()
md_table(rel_pct)

md("Data-quality flags by label (% of the label):")
md()
md_table(pd.DataFrame({
    "duplicate choices": items.groupby("label").duplicate_choices.mean().mul(100).round(1),
    "VGGSound train clip": items.groupby("label").vgg_split.apply(lambda s: (s == "train").mean() * 100).round(1),
    "digitally silent audio": items.groupby("label").digital_silence.mean().mul(100).round(1),
}).reindex(LABELS))

# single-pass instability: items a probe gets wrong in the original order that it or a sibling probe solves
if probe_res:
    rows = []
    for p in probe_res:
        wrong_once = items.index[(probe_res[p].pred_orig.reindex(scored) != items.answer).values]
        g = next(k for k, cols in GROUPS.items() if p in cols) if p != "omni_av" else None
        row = {"probe": p, "wrong in one pass": len(wrong_once),
               "of these, solved by the same probe over orderings (%)": pct(solved.loc[wrong_once, p].mean())}
        if g:
            row["of these, solved by some probe of the same modality (%)"] = pct(flag[g].loc[wrong_once].mean())
            row["of these, text-solvable (%)"] = pct(flag["text"].loc[wrong_once].mean())
        rows.append(row)
    md("Single-pass filtering is unstable: of the items a probe gets wrong in one pass (what AVQA-Hard keeps), "
       "many are solved by the same probe under other orderings or by another probe of the same modality.")
    md()
    md_table(pd.DataFrame(rows).set_index("probe"))

items[["question", "choices", "answer", "question_type", "relation", "video_name", "vgg_label", "vgg_split",
       "duplicate_choices", "label", "text_solvable", "vision_solvable", "audio_solvable", "label_oracle_solves"]
      ].join(solved.add_prefix("solved: ")).to_csv(os.path.join(OUT, "avqa_val_item_labels.csv"))

# ======================================================================== 2. AVQA-Hard
md("## 2. AVQA-Hard (GPT-4o single centre frame, single pass) under our labels")
md()
hard_path = None
for dp, _, fns in os.walk(os.path.join(ROOT, "avqa/meta/avqa_hard")):
    for fn in fns:
        if fn.endswith(".parquet"):
            hard_path = os.path.join(dp, fn)
if hard_path is None:
    md("AVQA-Hard parquet not found.")
else:
    hard = pd.read_parquet(hard_path)
    hard["item_id"] = "avqa_" + hard["id"].astype(int).astype(str)
    hard["refusal"] = hard.gpt4o_pred_letter.isna() | hard.gpt4o_pred_letter.astype(str).isin(["None", ""])
    hard = hard.set_index("item_id")
    inter = hard.index.intersection(items.index)
    md(f"AVQA-Hard items: {len(hard):,}; GPT-4o refused or gave no letter on {pct(hard.refusal.mean())}%. "
       f"Matched to our scored AVQA val items: {len(inter):,}.")
    md()
    ht = pd.DataFrame({
        "AVQA-Hard (%)": items.loc[inter].label.value_counts(normalize=True).reindex(LABELS).fillna(0).mul(100).round(1),
        "AVQA-Hard, GPT-4o refused (%)": items.loc[inter[hard.loc[inter].refusal.values]].label.value_counts(
            normalize=True).reindex(LABELS).fillna(0).mul(100).round(1),
        "AVQA-Hard, GPT-4o answered wrongly (%)": items.loc[inter[~hard.loc[inter].refusal.values]].label.value_counts(
            normalize=True).reindex(LABELS).fillna(0).mul(100).round(1),
        "all AVQA val (%)": items.label.value_counts(normalize=True).reindex(LABELS).fillna(0).mul(100).round(1),
    })
    md_table(ht)
    md(f"Of our needs-both items, {pct(items.loc[items.label == 'needs-both'].index.isin(hard.index).mean())}% "
       f"are in AVQA-Hard.")
    md()
    items["in_avqa_hard"] = items.index.isin(hard.index)

# ======================================================================== 3. review sheet
rng = np.random.default_rng(SEED)
review = []
for lab, n in REVIEW_PER_LABEL.items():
    ids = items.index[items.label == lab]
    review += list(rng.choice(ids, size=min(n, len(ids)), replace=False))
rv = items.loc[review, ["label", "question_type", "question", "choices", "answer", "vgg_label", "video_name"]].copy()
rv["gold"] = [c[a] for c, a in zip(rv.choices, rv.answer)]
rv["video"] = [os.path.join(ROOT, "vggsound/raw/video", v + ".mp4") for v in rv.video_name]
for p in probe_res:
    rv[f"{p} pick"] = [items.loc[i, "choices"][int(probe_res[p].loc[i, "pred_orig"])] for i in rv.index]
    rv[f"{p} rotations right"] = probe_res[p].n_correct.reindex(rv.index).astype(str) + "/" + \
        probe_res[p].k.reindex(rv.index).astype(str)
rv["reviewer: answer correct? (y/n)"] = ""
rv["reviewer: really needs audio+video? (y/n)"] = ""
rv["reviewer: note"] = ""
rv.to_csv(os.path.join(OUT, "review_sheet.csv"))
md(f"## 3. Review sheet\n\n`review_sheet.csv`: {len(rv)} sampled items "
   f"({', '.join(f'{k} {v}' for k, v in REVIEW_PER_LABEL.items())}) with every probe's pick, for a human check "
   "of whether the gold answer is right and whether the item really needs both modalities.")
md()

# ======================================================================== 4. synthetic families
md("## 4. Synthetic items: do they need audio?")
md()
md("Accuracy = mean over choice orderings. A well-built family keeps text-only and vision-only probes near "
   "chance and is answerable from audio (+ video). S2 distractors were chosen with CLIP / CLAP, so only the "
   "LLM probes are independent there.")
md()
SYN = {"s1_swap": "question_kind", "s2_distract": None, "s3_shift": None, "s3_splice": None, "s4_ave": None}
syn_rows, cond_rows = [], []
for fam, split_col in SYN.items():
    if not os.path.exists(os.path.join(ITEMS, f"{fam}.jsonl")):
        continue
    it = load_items(fam)
    it = pd.concat([it.drop(columns="meta"), pd.json_normalize(it.meta)], axis=1).set_index("item_id")
    subsets = [(fam, it)] if split_col is None else [(f"{fam} ({v})", g) for v, g in it.groupby(split_col)]
    for name, g in subsets:
        row = {"family": name, "items": len(g), "chance (%)": pct((1 / g.choices.map(len)).mean())}
        for p in LLM_PROBES:
            r = load_probe(fam, p)
            if r is not None:
                row[p] = pct(r.acc.reindex(g.index).mean())
        syn_rows.append(row)
    if "condition" in it:
        for p in LLM_PROBES:
            r = load_probe(fam, p)
            if r is None:
                continue
            acc = r.acc.reindex(it.index)
            for (kind, cond), g in it.groupby([it.get("question_kind", pd.Series("", index=it.index)), "condition"]):
                cond_rows.append({"family": fam + (f" ({kind})" if kind else ""), "condition": cond, "probe": p,
                                  "acc": pct(acc.loc[g.index].mean())})
            if "group_id" in it or "pair_id" in it:
                gcol = "pair_id" if "pair_id" in it else "group_id"
                sub = it[it.get("question_kind", pd.Series("what", index=it.index)) == "what"] if fam == "s1_swap" else it
                ok = (r.solved.reindex(sub.index).fillna(False)).groupby(sub[gcol]).all()
                cond_rows.append({"family": fam + (" (what)" if fam == "s1_swap" else ""), "condition": "ALL in group",
                                  "probe": p, "acc": pct(ok.mean())})
if syn_rows:
    md_table(pd.DataFrame(syn_rows).set_index("family"))
if cond_rows:
    ct = pd.DataFrame(cond_rows).pivot_table(index=["family", "condition"], columns="probe", values="acc")
    ct = ct[[p for p in LLM_PROBES if p in ct.columns]]
    md("Per condition (accuracy over orderings). 'ALL in group' = share of contrast groups (S1 pairs, S3 triples / "
       "quadruples) where the probe solves every member: a model that ignores audio cannot do this.")
    md()
    md_table(ct)
    ct.to_csv(os.path.join(OUT, "synthetic_by_condition.csv"))
if syn_rows:
    pd.DataFrame(syn_rows).to_csv(os.path.join(OUT, "synthetic_by_family.csv"), index=False)

with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"wrote {OUT}/summary.md")
