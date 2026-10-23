"""Phase A: what the data itself says about the audio-visual relationship.

1. AVQA shortcut baselines (val, priors learned on train): choice-only prior, question-template
   prior, and a VGGSound-label oracle. Tells how much AVQA needs perception at all.
2. AVE alignment: per-category share of the clip that is audio-visually aligned; loudness and
   motion inside vs. outside the annotated audio-visual event.
3. VGGSound / AVE / AVQA signal-level cues: static video, near-silent audio, scene cuts.
4. Cross-dataset video overlap (AVE vs. VGGSound vs. AVQA).

Usage: python -I src/analysis/av_relations.py
"""
import json
import os
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
ANA = os.path.join(ROOT, "analysis")
OUT = os.path.join(ANA, "phaseA")
os.makedirs(OUT, exist_ok=True)

STATIC_MOTION = 0.5      # mean |frame diff| on 64x64 gray @4fps below this -> static video
SILENT_FRAC = 0.5        # more than half of 100 ms frames below -50 dBFS -> near-silent clip
SILENT_DB = -50.0
CUTS_EDITED = 3          # >= this many hard cuts in 10 s -> edited / compilation footage
N_SEC = 10

# Reference palette (dataviz skill, light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

report = ["# Phase A: audio-visual relationship from the data", ""]


def md(line: str = "") -> None:
    report.append(line)


def md_table(df: pd.DataFrame, index: bool = True) -> None:
    md(df.to_markdown(index=index))
    md()


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    md(f"![{name}]({name})")
    md()


def pct(x: float) -> float:
    return round(100 * float(x), 1)


# ---------------------------------------------------------------------------- load data
vgg = pd.read_csv(os.path.join(ROOT, "vggsound/meta/vggsound.csv"), header=None,
                  names=["ytid", "start", "label", "split"], dtype={"ytid": str})
vgg["clip_id"] = vgg.ytid + "_" + vgg.start.astype(int).map("{:06d}".format)

ave_cols = ["category", "ytid", "quality", "start", "end"]
ave = pd.concat([
    pd.read_csv(os.path.join(ROOT, f"ave/meta/{s}Set.txt"), sep="&", header=None, names=ave_cols,
                dtype={"ytid": str}).assign(split=s)
    for s in ["train", "val", "test"]
], ignore_index=True)
ave["duration"] = ave.end - ave.start

qa = []
for s in ["train", "val"]:
    with open(os.path.join(ROOT, f"avqa/meta/{s}_qa.json")) as f:
        qa += [dict(item, split=s) for item in json.load(f)]
qa = pd.DataFrame(qa)
qa["answer_text"] = [c[a] for c, a in zip(qa.multi_choice, qa.answer)]
qa = qa.merge(vgg[["clip_id", "label"]].rename(columns={"clip_id": "video_name"}), on="video_name", how="left")


def load_signal(name: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(ANA, f"signal_{name}.csv"), dtype={"clip_id": str}, low_memory=False)
    df["ok"] = df.ok.astype(str).str.lower() == "true"
    df = df[df.ok].copy()
    df["static"] = df.motion_mean < STATIC_MOTION
    df["near_silent"] = df.frac_silent > SILENT_FRAC
    df["edited"] = df.n_cuts >= CUTS_EDITED
    return df


sig_vgg = load_signal("vggsound")
sig_ave = load_signal("ave")

md(f"Thresholds: static video = mean frame difference < {STATIC_MOTION} (64x64 gray, 4 fps, 0-255 scale); "
   f"near-silent = more than {int(SILENT_FRAC * 100)}% of 100 ms frames below {SILENT_DB:.0f} dBFS; "
   f"edited = at least {CUTS_EDITED} hard cuts.")
md()

# ======================================================================== 1. AVQA shortcuts
md("## 1. AVQA: how much can be answered without perceiving the video?")
md()
md("All baselines are scored on AVQA val with statistics learned from AVQA train only. "
   "Ties among the top-scoring choices count as a fractional hit (1/k), so a baseline with no "
   "information scores exactly 25%.")
md()

STOP = {"a", "an", "the", "of", "and", "or", "in", "on", "at", "with", "to", "is", "are", "for", "by",
        "sound", "sounds", "noise", "playing", "people", "person", "someone", "video", "s", "it", "its"}


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower().strip().rstrip("?").strip())


def tokens(t: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z]+", t.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def tie_accuracy(scores: np.ndarray, answer: np.ndarray) -> np.ndarray:
    scores = list(scores)
    best = max(scores)
    tied = [i for i, s in enumerate(scores) if s == best]
    return (answer in tied) / len(tied)


qa["template"] = qa.question_text.map(norm_text)
qa["choices_norm"] = qa.multi_choice.map(lambda cs: [norm_text(c) for c in cs])
qa["answer_norm"] = [cs[a] for cs, a in zip(qa.choices_norm, qa.answer)]
train, val = qa[qa.split == "train"], qa[qa.split == "val"].copy()

shown = pd.Series([c for cs in train.choices_norm for c in cs]).value_counts()
correct = train.answer_norm.value_counts()
p_correct = ((correct.reindex(shown.index, fill_value=0) + 1) / (shown + 4)).to_dict()
tmpl_correct = train.groupby(["template", "answer_norm"]).size().to_dict()

val["acc_choice_prior"] = [tie_accuracy([round(p_correct.get(c, 0.25), 9) for c in cs], a)
                           for cs, a in zip(val.choices_norm, val.answer)]
val["acc_text_prior"] = [tie_accuracy([(tmpl_correct.get((t, c), 0), round(p_correct.get(c, 0.25), 9))
                                       for c in cs], a)
                         for t, cs, a in zip(val.template, val.choices_norm, val.answer)]
val["acc_label_oracle"] = [tie_accuracy([len(tokens(c) & tokens(lbl)) if isinstance(lbl, str) else 0
                                         for c in cs], a)
                           for cs, a, lbl in zip(val.multi_choice, val.answer, val.label)]
val["answer_in_label"] = [bool(tokens(ans) & tokens(lbl)) if isinstance(lbl, str) else False
                          for ans, lbl in zip(val.answer_text, val.label)]

base_cols = {"acc_choice_prior": "choice-only prior", "acc_text_prior": "question + choice prior",
             "acc_label_oracle": "VGGSound-label oracle"}
groups = [("Overall", val)] + [(t, g) for t, g in val.groupby("question_type") if len(g) >= 100]
rows = []
for name, g in groups:
    row = {"subset": name, "n": len(g)}
    row.update({v: pct(g[k].mean()) for k, v in base_cols.items()})
    row["answer shares a word with label (%)"] = pct(g.answer_in_label.mean())
    rows.append(row)
base_tbl = pd.DataFrame(rows).set_index("subset")
base_tbl.to_csv(os.path.join(OUT, "avqa_shortcut_baselines.csv"))
val[["id", "acc_choice_prior", "acc_text_prior", "acc_label_oracle"]].to_csv(
    os.path.join(OUT, "avqa_val_per_question_baselines.csv"), index=False)
md_table(base_tbl)
md(f"Templates in val that never appear in train: {pct((~val.template.isin(set(train.template))).mean())}% of val questions.")
md()

fig, ax = plt.subplots(figsize=(9, 4.2))
names = list(base_tbl.index)[::-1]
y = np.arange(len(names))
h = 0.26
for k, (col, color) in enumerate(zip(base_cols.values(), [BLUE, ORANGE, AQUA])):
    vals = base_tbl.loc[names, col].values
    ax.barh(y + (1 - k) * h, vals, height=h * 0.9, color=color, label=col)
    for yi, v in zip(y + (1 - k) * h, vals):
        ax.text(v + 0.8, yi, f"{v:.0f}", va="center", fontsize=7, color=INK2)
ax.axvline(25, color=INK2, linewidth=1, linestyle="--")
ax.text(25.5, len(names) - 0.45, "chance 25%", fontsize=7, color=INK2)
ax.set_yticks(y, names)
ax.set_xlim(0, 105)
ax.set_xlabel("AVQA val accuracy (%)")
ax.set_title("AVQA without perception: prior and label-oracle baselines")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
save(fig, "avqa_shortcut_baselines.png")

# AVQA clips: how often is one modality uninformative at the signal level?
sv = sig_vgg.set_index("clip_id")
val_sig = val.join(sv[["static", "near_silent", "edited"]], on="video_name")
md("Signal-level condition of AVQA val clips (question-weighted):")
md()
cond = pd.DataFrame({
    "% of val questions": [pct(val_sig.static.mean()), pct(val_sig.near_silent.mean()),
                           pct(val_sig.edited.mean())],
    "label-oracle acc. on these (%)": [pct(val_sig[val_sig[c] == True].acc_label_oracle.mean())
                                       for c in ["static", "near_silent", "edited"]],
}, index=["static video", "near-silent audio", "edited (>=3 cuts)"])
md_table(cond)

# ======================================================================== 2. AVE alignment
md("## 2. AVE: when are sound and sight aligned?")
md()
md("AVE marks, in 1 s segments, when the event is both audible and visible. Seconds outside "
   "the event are where audio and vision disagree (sound without its visible source, or the "
   "reverse).")
md()
cat = ave.groupby("category").agg(
    events=("ytid", "size"),
    aligned_frac=("duration", lambda d: d.mean() / 10),
    full_10s=("duration", lambda d: (d == 10).mean()),
    starts_at_0=("start", lambda s: (s == 0).mean()),
    mean_onset_s=("start", "mean"),
).sort_values("aligned_frac")
cat_out = cat.copy()
for c in ["aligned_frac", "full_10s", "starts_at_0"]:
    cat_out[c] = (100 * cat_out[c]).round(1)
cat_out["mean_onset_s"] = cat_out.mean_onset_s.round(2)
cat_out.columns = ["events", "aligned % of clip", "full 10 s %", "starts at 0 s %", "mean onset (s)"]
cat_out.to_csv(os.path.join(OUT, "ave_alignment_by_category.csv"))
md_table(cat_out)

fig, ax = plt.subplots(figsize=(8, 7))
vals = 100 * cat.aligned_frac
ax.barh(cat.index, vals, color=BLUE, height=0.7)
for yi, v in enumerate(vals):
    ax.text(v + 0.8, yi, f"{v:.0f}", va="center", fontsize=7, color=INK2)
ax.set_xlim(0, 105)
ax.set_xlabel("mean share of the 10 s clip that is audio-visually aligned (%)")
ax.set_title("AVE: audio-visual alignment by category")
ax.grid(axis="y", visible=False)
save(fig, "ave_alignment_by_category.png")

# In-event vs. out-of-event seconds (union of all events of a video).
sa = sig_ave.set_index("clip_id")
rows = []
for ytid, g in ave.groupby("ytid"):
    if ytid not in sa.index:
        continue
    in_sec = sorted({s for st, en in zip(g.start, g.end) for s in range(st, min(en, N_SEC))})
    out_sec = [s for s in range(N_SEC) if s not in in_sec]
    if not in_sec or not out_sec:
        continue
    r = sa.loc[ytid]
    rms = np.array([r[f"rms_s{i}"] for i in range(N_SEC)], dtype=float)
    mot = np.array([r[f"motion_s{i}"] for i in range(N_SEC)], dtype=float)
    rows.append({
        "ytid": ytid, "category": g.category.iloc[0],
        "rms_in": np.nanmean(rms[in_sec]), "rms_out": np.nanmean(rms[out_sec]),
        "motion_in": np.nanmean(mot[in_sec]), "motion_out": np.nanmean(mot[out_sec]),
        "out_silent_frac": np.mean(rms[out_sec] < SILENT_DB),
    })
io = pd.DataFrame(rows)
io["d_rms"] = io.rms_in - io.rms_out
io["d_motion"] = io.motion_in - io.motion_out
md(f"Videos with both aligned and non-aligned seconds: {len(io):,}")
md()
md(f"- Event seconds are louder than non-event seconds in {pct((io.d_rms > 0).mean())}% of videos "
   f"(median difference {io.d_rms.median():.1f} dB).")
md(f"- Event seconds have more motion than non-event seconds in {pct((io.d_motion > 0).mean())}% of videos "
   f"(median difference {io.d_motion.median():.2f}).")
md(f"- Non-event seconds that are silent (< {SILENT_DB:.0f} dBFS): {pct(io.out_silent_frac.mean())}%. "
   "The rest are audible seconds where the annotators judged audio and vision not to match.")
md()
io_cat = io.groupby("category").agg(videos=("ytid", "size"), median_d_rms_db=("d_rms", "median"),
                                    louder_in_event_pct=("d_rms", lambda d: pct((d > 0).mean())),
                                    median_d_motion=("d_motion", "median"),
                                    out_silent_pct=("out_silent_frac", lambda d: pct(d.mean())))
io_cat = io_cat[io_cat.videos >= 10].sort_values("median_d_rms_db").round(2)
io_cat.to_csv(os.path.join(OUT, "ave_in_vs_out_by_category.csv"))
md("Per category (categories with at least 10 such videos):")
md()
md_table(io_cat)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
ax.hist(io.d_rms.clip(-30, 30), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
ax.set_xlabel("loudness: event minus non-event seconds (dB)")
ax.set_ylabel("videos")
ax.set_title("Is the aligned part louder?")
ax = axes[1]
ax.hist(io.d_motion.clip(-15, 15), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
ax.axvline(0, color=INK2, linewidth=1, linestyle="--")
ax.set_xlabel("motion: event minus non-event seconds")
ax.set_ylabel("videos")
ax.set_title("Is the aligned part more dynamic?")
save(fig, "ave_in_vs_out.png")

# ======================================================================== 3. VGGSound signal cues
md("## 3. VGGSound: clips where one modality carries little signal")
md()
sig = sig_vgg.merge(vgg[["clip_id", "label", "split"]], on="clip_id", how="inner")
md(f"Clips analysed: {len(sig):,}. Static video: {pct(sig.static.mean())}%; near-silent audio: "
   f"{pct(sig.near_silent.mean())}%; edited (>= {CUTS_EDITED} cuts): {pct(sig.edited.mean())}%; "
   f"mostly blank frames: {pct((sig.frac_uniform > 0.5).mean())}%.")
md()
zero = sig.rms_db <= -99
md(f"**Digitally silent audio (all-zero track, <= -99 dBFS): {zero.sum():,} clips** "
   f"({(zero & (sig.split == 'test')).sum()} in test). These are a data defect, not a property of the sound: "
   + ", ".join(f"{k} {v}" for k, v in sig[zero].label.value_counts().head(6).items())
   + ". Exclude them from any audio analysis.")
md()
md("Same rates on AVE for comparison: static "
   f"{pct(sig_ave.static.mean())}%, near-silent {pct(sig_ave.near_silent.mean())}%, "
   f"edited {pct(sig_ave.edited.mean())}%.")
md()
md("Sensitivity of the static rate to the threshold: " + ", ".join(
    f"< {t}: {pct((sig.motion_mean < t).mean())}%" for t in [0.25, 0.5, 1.0, 2.0]))
md()
per_cls = sig.groupby("label").agg(clips=("clip_id", "size"), static_pct=("static", "mean"),
                                   near_silent_pct=("near_silent", "mean"), edited_pct=("edited", "mean"),
                                   median_motion=("motion_mean", "median"), median_rms_db=("rms_db", "median"))
for c in ["static_pct", "near_silent_pct", "edited_pct"]:
    per_cls[c] = (100 * per_cls[c]).round(1)
per_cls = per_cls.round(2)
per_cls.to_csv(os.path.join(OUT, "vggsound_signal_by_class.csv"))
md("Classes with the most static video:")
md()
md_table(per_cls.sort_values("static_pct", ascending=False).head(15))
md("Classes with the least motion overall (median):")
md()
md_table(per_cls.sort_values("median_motion").head(10))
md("Classes with the most near-silent clips:")
md()
md_table(per_cls.sort_values("near_silent_pct", ascending=False).head(10))

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, col, title in [(axes[0], "static_pct", "Static video (% of clips)"),
                       (axes[1], "near_silent_pct", "Near-silent audio (% of clips)")]:
    top = per_cls.sort_values(col, ascending=False).head(15)[::-1]
    ax.barh(top.index, top[col], color=BLUE, height=0.7)
    for yi, v in enumerate(top[col]):
        ax.text(v + 0.3, yi, f"{v:.0f}", va="center", fontsize=7, color=INK2)
    ax.set_title(f"VGGSound top 15 classes: {title}")
    ax.set_xlabel("% of clips in class")
    ax.grid(axis="y", visible=False)
save(fig, "vggsound_static_silent_classes.png")

fig, ax = plt.subplots(figsize=(8, 3.4))
m = np.log10(sig.motion_mean.clip(lower=1e-3))
ax.hist(m, bins=80, color=BLUE, edgecolor=SURFACE, linewidth=0.3)
ax.axvline(np.log10(STATIC_MOTION), color=INK2, linewidth=1, linestyle="--")
ax.text(np.log10(STATIC_MOTION) + 0.03, ax.get_ylim()[1] * 0.9, "static threshold", fontsize=7, color=INK2)
ticks = [0.001, 0.01, 0.1, 1, 10, 100]
ax.set_xticks(np.log10(ticks), [str(t) for t in ticks])
ax.set_xlabel("mean frame difference (log scale)")
ax.set_ylabel("clips")
ax.set_title("VGGSound visual motion per clip")
save(fig, "vggsound_motion_hist.png")

# ======================================================================== 4. overlap
md("## 4. Cross-dataset video overlap (leakage check)")
md()
ave_ids = set(ave.ytid)
vgg_by_ytid = vgg.groupby("ytid").split.agg(lambda s: "/".join(sorted(set(s))))
both = ave[ave.ytid.isin(vgg_by_ytid.index)].drop_duplicates("ytid")
md(f"AVE videos whose YouTube id is also in VGGSound: {len(both):,} / {len(ave_ids):,} "
   f"({pct(len(both) / len(ave_ids))}%).")
md()
md("AVE split x VGGSound split for those videos (the 10 s windows may differ):")
md()
md_table(pd.crosstab(both.split, both.ytid.map(vgg_by_ytid)))
avqa_ytids = set(qa.video_name.str[:-7])
md(f"AVE videos whose YouTube id also appears in AVQA: {len(ave_ids & avqa_ytids):,}.")
md()

with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print(f"\nwrote {OUT}/summary.md")
