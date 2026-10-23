"""Phase B: what pretrained models can and cannot get from each modality.

Inputs: embeddings/{manifest.csv, clips.npz, text.npz} from extract_embeddings.py, Phase A
signal statistics, and the dataset annotations. Outputs go to analysis/phaseB/.

1. VGGSound test: zero-shot audio-only vs. visual-only classification per class
   (ImageBind audio vs. ImageBind vision; CLAP vs. CLIP), per-clip modality contingency.
2. Audio-visual correspondence (ImageBind): A->V retrieval over the test set and within the
   same class (instance-level), and within-clip temporal alignment.
3. AVE: which per-second cue localises the annotated audio-visual event.
4. AVQA val: answering by matching choices to audio, to vision, or both, per question type.

Usage: python -I src/analysis/phase_b.py
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
EMB = os.path.join(ROOT, "embeddings")
ANA = os.path.join(ROOT, "analysis")
OUT = os.path.join(ANA, "phaseB")
os.makedirs(OUT, exist_ok=True)

STATIC_MOTION, SILENT_FRAC = 0.5, 0.5
TEMP = 100.0  # logit scale used when fusing modalities
N_SEC = 10

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

report = ["# Phase B: what models get from audio vs. vision", ""]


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


def l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def log_softmax(s: np.ndarray) -> np.ndarray:
    s = TEMP * s
    s = s - s.max(axis=-1, keepdims=True)
    return s - np.log(np.exp(s).sum(axis=-1, keepdims=True))


# ---------------------------------------------------------------------------- load
man = pd.read_csv(os.path.join(EMB, "manifest.csv"), dtype={"clip_id": str})
E = np.load(os.path.join(EMB, "clips.npz"))
T = np.load(os.path.join(EMB, "text.npz"))
ib_vis, ib_aud, clip_vis = E["ib_vis"].astype(np.float32), E["ib_aud"].astype(np.float32), E["clip_vis"].astype(np.float32)
clap_aud = l2n(E["clap_aud"])
nf = np.clip(man.n_frames.values, 1, N_SEC)
valid = (np.arange(N_SEC)[None, :] < nf[:, None]).astype(np.float32)[..., None]
emb = {
    "ImageBind audio": l2n(ib_aud.mean(axis=1)),
    "ImageBind vision": l2n((ib_vis * valid).sum(axis=1) / valid.sum(axis=1)),
    "CLAP audio": clap_aud,
    "CLIP vision": l2n((clip_vis * valid).sum(axis=1) / valid.sum(axis=1)),
}
text_key = {"ImageBind audio": "ib_aud", "ImageBind vision": "ib_vis", "CLAP audio": "clap", "CLIP vision": "clip"}
row_of = {c: i for i, c in enumerate(man.clip_id)}

vgg = pd.read_csv(os.path.join(ROOT, "vggsound/meta/vggsound.csv"), header=None,
                  names=["ytid", "start", "label", "split"], dtype={"ytid": str})
vgg["clip_id"] = vgg.ytid + "_" + vgg.start.astype(int).map("{:06d}".format)
sig = pd.read_csv(os.path.join(ANA, "signal_vggsound.csv"), dtype={"clip_id": str}, low_memory=False).set_index("clip_id")
digital_silence = set(sig.index[sig.rms_db <= -99])
sig["static"] = sig.motion_mean < STATIC_MOTION
sig["near_silent"] = sig.frac_silent > SILENT_FRAC

# ======================================================================== 1. VGGSound zero-shot
md("## 1. VGGSound test: which modality carries the class?")
md()
vlabels = list(T["vgg_labels"])
lab_idx = {l: i for i, l in enumerate(vlabels)}
test = vgg[(vgg.split == "test") & vgg.clip_id.isin(row_of)].copy()
n_zero = test.clip_id.isin(digital_silence).sum()
test = test[~test.clip_id.isin(digital_silence)].reset_index(drop=True)
md(f"Excluded {n_zero} test clips whose audio track is digitally silent (Phase A).")
md()
rows = test.clip_id.map(row_of).values
y = test.label.map(lab_idx).values
md(f"Clips: {len(test):,}, classes: {len(vlabels)}. Zero-shot prompts: vision 'a photo of {{label}}.', "
   "audio 'the sound of {label}.'")
md()

scores = {}
for name, e in emb.items():
    scores[name] = e[rows] @ l2n(T[f"vgg_{text_key[name]}"]).T
scores["ImageBind audio + vision"] = log_softmax(scores["ImageBind audio"]) + log_softmax(scores["ImageBind vision"])
scores["CLAP + CLIP"] = log_softmax(scores["CLAP audio"]) + log_softmax(scores["CLIP vision"])

pred, acc_tbl = {}, []
for name, s in scores.items():
    top5 = np.argsort(-s, axis=1)[:, :5]
    pred[name] = top5[:, 0] == y
    acc_tbl.append({"model": name, "top-1 %": pct(pred[name].mean()),
                    "top-5 %": pct((top5 == y[:, None]).any(axis=1).mean())})
md_table(pd.DataFrame(acc_tbl).set_index("model"))

test = test.assign(**{f"ok_{k}": v for k, v in pred.items()})
per_cls = test.groupby("label")[[f"ok_{k}" for k in pred]].mean() * 100
per_cls.columns = list(pred)
per_cls["IB audio - vision"] = per_cls["ImageBind audio"] - per_cls["ImageBind vision"]
per_cls["CLAP - CLIP"] = per_cls["CLAP audio"] - per_cls["CLIP vision"]
per_cls = per_cls.round(1)
per_cls.insert(0, "n", test.groupby("label").size())
per_cls.to_csv(os.path.join(OUT, "vggsound_per_class_modality_acc.csv"))
MIN_CLASS_CLIPS = 20
few = per_cls.index[per_cls.n < MIN_CLASS_CLIPS]
per_cls = per_cls[per_cls.n >= MIN_CLASS_CLIPS]
md(f"Per-class analyses use the {len(per_cls)} classes with >= {MIN_CLASS_CLIPS} test clips "
   f"(dropped: {', '.join(f'{l} (n={int(test.label.eq(l).sum())})' for l in few) or 'none'}).")
md()
rho = spearmanr(per_cls["IB audio - vision"], per_cls["CLAP - CLIP"]).correlation
md(f"Per-class audio-minus-vision gap agrees across the two model pairs: Spearman rho = {rho:.2f}.")
md()


def dominance(r: pd.Series) -> str:
    a, v = r["CLAP audio"], r["CLIP vision"]
    if a >= 50 and v >= 50:
        return "both strong"
    if a < 20 and v < 20:
        return "neither"
    if a - v >= 20:
        return "audio-dominant"
    if v - a >= 20:
        return "visual-dominant"
    return "mixed"


per_cls["regime (CLAP vs CLIP)"] = per_cls.apply(dominance, axis=1)
md("Class regimes from CLAP vs. CLIP accuracy (both strong: both >= 50%; neither: both < 20%; "
   "dominant: gap >= 20 points):")
md()
md_table(per_cls["regime (CLAP vs CLIP)"].value_counts().to_frame("classes"))
show = ["CLAP audio", "CLIP vision", "ImageBind audio", "ImageBind vision"]
md("Most audio-dominant classes (CLAP - CLIP):")
md()
md_table(per_cls.sort_values("CLAP - CLIP", ascending=False).head(15)[show + ["CLAP - CLIP"]])
md("Most visual-dominant classes:")
md()
md_table(per_cls.sort_values("CLAP - CLIP").head(15)[show + ["CLAP - CLIP"]])
md("Classes neither modality gets (lowest fused CLAP + CLIP accuracy):")
md()
md_table(per_cls.sort_values("CLAP + CLIP").head(10)[show + ["CLAP + CLIP"]])

cont = []
for a_name, v_name in [("CLAP audio", "CLIP vision"), ("ImageBind audio", "ImageBind vision")]:
    a, v = pred[a_name], pred[v_name]
    cont.append({"pair": f"{a_name} / {v_name}", "both right %": pct((a & v).mean()),
                 "audio only %": pct((a & ~v).mean()), "vision only %": pct((~a & v).mean()),
                 "neither %": pct((~a & ~v).mean())})
md("Per-clip agreement between modalities:")
md()
md_table(pd.DataFrame(cont).set_index("pair"))

tj = test.join(sig[["static", "near_silent"]], on="clip_id")
cond_rows = []
for cname in ["static", "near_silent"]:
    for flag in [True, False]:
        g = tj[tj[cname] == flag]
        cond_rows.append({"condition": f"{cname}={flag}", "clips": len(g),
                          **{k: pct(g[f"ok_{k}"].mean()) for k in ["CLAP audio", "CLIP vision", "CLAP + CLIP"]}})
md("Accuracy by Phase A signal condition:")
md()
md_table(pd.DataFrame(cond_rows).set_index("condition"))

fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, (xa, yv) in zip(axes, [("CLAP audio", "CLIP vision"), ("ImageBind audio", "ImageBind vision")]):
    ax.scatter(per_cls[xa], per_cls[yv], s=14, color=BLUE, alpha=0.75, edgecolors=SURFACE, linewidths=0.5)
    ax.plot([0, 100], [0, 100], color=INK2, linewidth=1, linestyle="--")
    gap = per_cls[xa] - per_cls[yv]
    for lbl in list(gap.nlargest(4).index) + list(gap.nsmallest(4).index):
        ax.annotate(lbl[:28], (per_cls.loc[lbl, xa], per_cls.loc[lbl, yv]), fontsize=6.5, color=INK2,
                    xytext=(4, 2), textcoords="offset points")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.set_xlabel(f"{xa}: zero-shot accuracy per class (%)")
    ax.set_ylabel(f"{yv}: zero-shot accuracy per class (%)")
    ax.set_title(f"{xa} vs. {yv}")
fig.suptitle(f"VGGSound test: per-class accuracy from each modality ({len(per_cls)} classes)", color=INK, fontsize=12)
save(fig, "vggsound_modality_scatter.png")

# ======================================================================== 2. AV correspondence
md("## 2. Does the model know that this sound belongs to this video?")
md()
A, V = emb["ImageBind audio"][rows], emb["ImageBind vision"][rows]
S = A @ V.T
own = np.diag(S)
rank_all = (S > own[:, None]).sum(axis=1)
same = (y[:, None] == y[None, :])
rank_cls = ((S > own[:, None]) & same).sum(axis=1)
n_cls = same.sum(axis=1)
md(f"ImageBind audio -> vision retrieval among {len(test):,} VGGSound test clips: "
   f"R@1 {pct((rank_all == 0).mean())}%, R@10 {pct((rank_all < 10).mean())}%, median rank {int(np.median(rank_all)) + 1}.")
md()
md(f"Within the clip's own class only (~{int(np.median(n_cls))} candidates): R@1 {pct((rank_cls == 0).mean())}% "
   f"(chance {pct(np.mean(1 / n_cls))}%), median rank {int(np.median(rank_cls)) + 1}. This measures "
   "instance-level correspondence beyond the shared category.")
md()
test["av_sim"] = own
test["rank_in_class"] = rank_cls
bins = pd.qcut(test.av_sim, 5, labels=[f"Q{i}" for i in range(1, 6)])
by_bin = test.groupby(bins, observed=True).agg(
    av_sim_mean=("av_sim", "mean"),
    audio_acc=("ok_CLAP audio", lambda s: pct(s.mean())),
    vision_acc=("ok_CLIP vision", lambda s: pct(s.mean())),
    fused_acc=("ok_CLAP + CLIP", lambda s: pct(s.mean())),
).round(3)
md("Clips binned by ImageBind audio-visual similarity (Q1 = lowest):")
md()
md_table(by_bin)
cls_sim = test.groupby("label").av_sim.median().sort_values()
md("Classes with the lowest median audio-visual similarity: " +
   ", ".join(f"{k} ({v:.3f})" for k, v in cls_sim.head(10).items()))
md()
md("Classes with the highest: " + ", ".join(f"{k} ({v:.3f})" for k, v in cls_sim.tail(10)[::-1].items()))
md()
test.sort_values("av_sim").head(30)[["clip_id", "label", "av_sim", "ok_CLAP audio", "ok_CLIP vision"]].to_csv(
    os.path.join(OUT, "vggsound_lowest_av_similarity_clips.csv"), index=False)
md("The 30 lowest-similarity clips (candidates for off-screen sound / mismatched visuals) are listed in "
   "`vggsound_lowest_av_similarity_clips.csv`.")
md()

full = (man.n_frames.values[rows] >= N_SEC) & (man.audio_sec.values[rows] >= 9.5)
ia = l2n(ib_aud[rows][full])
iv = l2n(ib_vis[rows][full])
M = np.einsum("nid,njd->nij", ia, iv)
diag = np.diagonal(M, axis1=1, axis2=2)
off = (M.sum(axis=(1, 2)) - diag.sum(axis=1)) / (N_SEC * N_SEC - N_SEC)
sec_hit = (M.argmax(axis=2) == np.arange(N_SEC)[None, :]).mean()
md(f"Within-clip temporal alignment ({full.sum():,} full-length clips): matched-second similarity "
   f"{diag.mean():.4f} vs. mismatched-second {off.mean():.4f}; matched second ranked first "
   f"{pct(sec_hit)}% of the time (chance 10%).")
md()

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
ax.hist(own, bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.4)
ax.set_xlabel("ImageBind cosine(audio, vision) of the same clip")
ax.set_ylabel("clips")
ax.set_title("Audio-visual similarity, VGGSound test")
ax = axes[1]
xq = np.arange(len(by_bin))
for k, (col, color, lbl) in enumerate([("audio_acc", BLUE, "CLAP audio"), ("vision_acc", ORANGE, "CLIP vision"),
                                       ("fused_acc", AQUA, "CLAP + CLIP")]):
    ax.plot(xq, by_bin[col].values, color=color, linewidth=2, marker="o", markersize=5, label=lbl)
ax.set_xticks(xq, by_bin.index)
ax.set_xlabel("audio-visual similarity quintile (Q1 lowest)")
ax.set_ylabel("zero-shot top-1 accuracy (%)")
ax.set_title("Accuracy rises with audio-visual agreement?")
ax.legend(loc="upper left")
save(fig, "av_similarity.png")

# ======================================================================== 3. AVE localisation
md("## 3. AVE: which cue finds the seconds where sound and sight match?")
md()
ave_cols = ["category", "ytid", "quality", "start", "end"]
ave = pd.concat([pd.read_csv(os.path.join(ROOT, f"ave/meta/{s}Set.txt"), sep="&", header=None,
                             names=ave_cols, dtype={"ytid": str}).assign(split=s)
                 for s in ["train", "val", "test"]], ignore_index=True)
alabels = list(T["ave_labels"])
a_idx = {l: i for i, l in enumerate(alabels)}
t_ib_aud, t_ib_vis, t_clip = (l2n(T[f"ave_{k}"]) for k in ["ib_aud", "ib_vis", "clip"])

cue_names = ["audio presence (ImageBind audio vs. label)", "visual presence (CLIP frame vs. label)",
             "visual presence (ImageBind frame vs. label)", "audio-visual agreement (ImageBind)",
             "audio + visual presence", "min(audio, visual presence)"]
aucs = {c: [] for c in cue_names}
cls_rows = []
for ytid, g in ave.groupby("ytid"):
    r = row_of.get("ave:" + ytid)
    if r is None:
        continue
    lab = np.zeros(N_SEC, bool)
    for st, en in zip(g.start, g.end):
        lab[st:min(en, N_SEC)] = True
    c = a_idx[g.category.iloc[0]]
    a_t, v_t, c_t = l2n(ib_aud[r]), l2n(ib_vis[r]), l2n(clip_vis[r])
    cls_rows.append({"category": g.category.iloc[0],
                     "audio_ok": int(np.argmax(l2n(a_t[lab].mean(0)) @ t_ib_aud.T) == c) if lab.any() else np.nan,
                     "vision_ok": int(np.argmax(l2n(c_t[lab].mean(0)) @ t_clip.T) == c) if lab.any() else np.nan})
    if lab.all() or not lab.any():
        continue
    s_a = a_t @ t_ib_aud[c]
    s_v = c_t @ t_clip[c]
    s_vi = v_t @ t_ib_vis[c]
    s_av = (a_t * v_t).sum(axis=1)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-8)
    for name, s in zip(cue_names, [s_a, s_v, s_vi, s_av, z(s_a) + z(s_v), np.minimum(z(s_a), z(s_v))]):
        aucs[name].append(roc_auc_score(lab, s))
auc_tbl = pd.DataFrame({"videos": {k: len(v) for k, v in aucs.items()},
                        "mean within-video AUC": {k: round(float(np.mean(v)), 3) for k, v in aucs.items()},
                        "% videos AUC > 0.5": {k: pct(np.mean(np.array(v) > 0.5)) for k, v in aucs.items()}})
md("Per-second scores are ranked within each video against the annotated event seconds "
   "(videos with both event and non-event seconds). AUC 0.5 = no information.")
md()
md_table(auc_tbl)
ave_cls = pd.DataFrame(cls_rows).groupby("category")[["audio_ok", "vision_ok"]].mean().mul(100).round(1)
ave_cls["audio - vision"] = ave_cls.audio_ok - ave_cls.vision_ok
ave_cls = ave_cls.sort_values("audio - vision")
ave_cls.to_csv(os.path.join(OUT, "ave_per_category_modality_acc.csv"))
md(f"AVE 28-way zero-shot classification on event seconds: audio (ImageBind) "
   f"{pct(pd.DataFrame(cls_rows).audio_ok.mean())}%, vision (CLIP) {pct(pd.DataFrame(cls_rows).vision_ok.mean())}%.")
md()
md_table(ave_cls)

fig, ax = plt.subplots(figsize=(8, 3.6))
vals = auc_tbl["mean within-video AUC"][::-1]
ax.barh(vals.index, vals.values, color=BLUE, height=0.6)
for yi, v in enumerate(vals.values):
    ax.text(v + 0.005, yi, f"{v:.3f}", va="center", fontsize=7, color=INK2)
ax.axvline(0.5, color=INK2, linewidth=1, linestyle="--")
ax.set_xlim(0.4, max(0.8, vals.max() + 0.05))
ax.set_xlabel("mean within-video AUC for annotated event seconds")
ax.set_title("AVE: zero-shot localisation cues")
ax.grid(axis="y", visible=False)
save(fig, "ave_localisation_auc.png")

# ======================================================================== 4. AVQA
md("## 4. AVQA val: answering by matching choices to audio or to vision")
md()
md("Each answer choice is embedded as text and matched against the clip's audio or visual "
   "embedding; the question itself is not used. Ties count 1/k.")
md()
choices = list(T["avqa_choices"])
ch_idx = {c: i for i, c in enumerate(choices)}
with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
    qa = pd.DataFrame(json.load(f))
qa = qa[qa.video_name.isin(row_of) & ~qa.video_name.isin(digital_silence)].reset_index(drop=True)
qrows = qa.video_name.map(row_of).values
cidx = np.array([[ch_idx[c] for c in cs] for cs in qa.multi_choice])
ans = qa.answer.values


def choice_scores(name: str) -> np.ndarray:
    s = emb[name][qrows] @ l2n(T[f"avqa_{text_key[name]}"]).T
    return np.take_along_axis(s, cidx, axis=1)


def tie_acc(s: np.ndarray) -> float:
    best = s.max(axis=1, keepdims=True)
    tied = np.isclose(s, best)
    return tied[np.arange(len(s)), ans] / tied.sum(axis=1)


qs = {n: choice_scores(n) for n in emb}
qs["CLAP + CLIP"] = log_softmax(qs["CLAP audio"]) + log_softmax(qs["CLIP vision"])
qs["ImageBind audio + vision"] = log_softmax(qs["ImageBind audio"]) + log_softmax(qs["ImageBind vision"])
for n, s in qs.items():
    qa[n] = tie_acc(s)
per_q = qa[["id"]].copy()
for n, s in qs.items():
    lp = s if "+" in n else log_softmax(s)
    lp = lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))
    per_q[f"acc {n}"] = qa[n]
    per_q[f"p_gold {n}"] = np.exp(lp[np.arange(len(lp)), ans])
per_q.to_csv(os.path.join(OUT, "avqa_val_per_question_embedding_probes.csv"), index=False)
base_path = os.path.join(ANA, "phaseA", "avqa_shortcut_baselines.csv")
prior = pd.read_csv(base_path).set_index("subset") if os.path.exists(base_path) else None
cols = ["CLAP audio", "CLIP vision", "CLAP + CLIP", "ImageBind audio", "ImageBind vision", "ImageBind audio + vision"]
rows_out = []
for name, g in [("Overall", qa)] + [(t, g) for t, g in qa.groupby("question_type") if len(g) >= 100]:
    r = {"subset": name, "n": len(g), **{c: pct(g[c].mean()) for c in cols}}
    if prior is not None and name in prior.index:
        r["text prior (Phase A)"] = prior.loc[name, "question + choice prior"]
    rows_out.append(r)
avqa_tbl = pd.DataFrame(rows_out).set_index("subset")
avqa_tbl.to_csv(os.path.join(OUT, "avqa_modality_by_type.csv"))
md_table(avqa_tbl)
a_ok, v_ok = qa["CLAP audio"] == 1, qa["CLIP vision"] == 1
md(f"Per question (CLAP / CLIP, untied hits): both right {pct((a_ok & v_ok).mean())}%, audio only "
   f"{pct((a_ok & ~v_ok).mean())}%, vision only {pct((~a_ok & v_ok).mean())}%, neither {pct((~a_ok & ~v_ok).mean())}%.")
md()

fig, ax = plt.subplots(figsize=(9, 4.4))
series_color = {"text prior (Phase A)": YELLOW, "CLAP audio": BLUE, "CLIP vision": ORANGE, "CLAP + CLIP": AQUA}
plot_cols = [c for c in series_color if c in avqa_tbl]
colors = [series_color[c] for c in plot_cols]
names = list(avqa_tbl.index)[::-1]
yy = np.arange(len(names))
h = 0.8 / len(plot_cols)
for k, (col, color) in enumerate(zip(plot_cols, colors)):
    vals = avqa_tbl.loc[names, col].values
    ax.barh(yy + (len(plot_cols) / 2 - k - 0.5) * h, vals, height=h * 0.9, color=color, label=col)
ax.axvline(25, color=INK2, linewidth=1, linestyle="--")
ax.text(25.5, len(names) - 0.45, "chance 25%", fontsize=7, color=INK2)
ax.set_yticks(yy, names)
ax.set_xlim(0, 100)
ax.set_xlabel("AVQA val accuracy (%)")
ax.set_title("AVQA: text prior vs. audio-only vs. vision-only answer matching")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
save(fig, "avqa_modality_by_type.png")

with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print(f"\nwrote {OUT}/summary.md")
