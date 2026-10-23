"""Initial analysis of AVE, VGGSound and AVQA (Yang et al., MM'22).

Reads the annotation files plus the ffprobe CSVs produced by probe_media.py and writes
plots, per-dataset tables and a summary.md report into <data_root>/analysis/.

Usage: python -I src/analysis/dataset_stats.py
"""
import json
import os
import sys
from pathlib import Path
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
OUT = os.path.join(ROOT, "analysis")
os.makedirs(OUT, exist_ok=True)

# Reference palette (dataviz skill, light mode): slot 1 blue, slot 2 orange.
BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})

report = ["# Dataset analysis: AVE, VGGSound, AVQA", ""]


def md(line: str = "") -> None:
    report.append(line)


def md_table(df: pd.DataFrame, index: bool = True) -> None:
    md(df.to_markdown(index=index))
    md()


def save(fig, name: str) -> None:
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    md(f"![{name}]({name})")
    md()


def load_probe(name: str) -> pd.DataFrame:
    path = os.path.join(OUT, f"probe_{name}.csv")
    df = pd.read_csv(path, dtype={"clip_id": str})
    for col in ["ok", "has_video", "has_audio"]:
        df[col] = df[col].astype(str).str.lower() == "true"
    return df


def media_section(probe: pd.DataFrame, title: str, fig_name: str) -> None:
    """Integrity + technical-property summary and a 2x2 small-multiples figure."""
    n = len(probe)
    ok = probe[probe.ok]
    md(f"**Files probed:** {n:,} | readable: {len(ok):,} | unreadable: {n - len(ok):,} | "
       f"no video stream: {(~ok.has_video).sum():,} | no audio stream: {(~ok.has_audio).sum():,} | "
       f"total size: {probe.size_bytes.sum() / 1e9:.1f} GB")
    md()
    dur = ok.container_duration.dropna()
    av_gap = (ok.v_duration - ok.a_duration).abs().dropna()
    stats = pd.DataFrame({
        "duration_s": dur.describe(),
        "fps": ok.fps.dropna().describe(),
        "width": ok.width.dropna().describe(),
        "height": ok.height.dropna().describe(),
        "|v_dur - a_dur|_s": av_gap.describe(),
        "file_MB": (ok.size_bytes / 1e6).describe(),
    }).T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
    md_table(stats)
    res = (ok.width.astype("Int64").astype(str) + "x" + ok.height.astype("Int64").astype(str)).value_counts()
    md("Top resolutions: " + ", ".join(f"{k} ({v:,})" for k, v in res.head(8).items()))
    md()
    md("Video codecs: " + ", ".join(f"{k} ({v:,})" for k, v in ok.v_codec.value_counts().items()))
    md()
    md("Audio codecs: " + ", ".join(f"{k} ({v:,})" for k, v in ok.a_codec.value_counts().items()))
    md()
    md("Audio sample rates: " + ", ".join(f"{int(k)} Hz ({v:,})" for k, v in ok.sample_rate.value_counts().items()))
    md()
    md("Audio channels: " + ", ".join(f"{int(k)} ch ({v:,})" for k, v in ok.channels.value_counts().items()))
    md()
    md(f"Clips shorter than 9.5 s: {(dur < 9.5).sum():,}; longer than 10.5 s: {(dur > 10.5).sum():,}; "
       f"|video - audio duration| > 0.5 s: {(av_gap > 0.5).sum():,}")
    md()

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    ax = axes[0, 0]
    ax.hist(dur.clip(upper=dur.quantile(0.999)), bins=60, color=BLUE, edgecolor=SURFACE, linewidth=0.5)
    ax.set_yscale("log")
    ax.set_title("Clip duration (s)")
    ax.set_ylabel("clips (log scale)")
    ax = axes[0, 1]
    fps = ok.fps.dropna()
    ax.hist(fps.clip(upper=61), bins=61, range=(0, 61), color=BLUE, edgecolor=SURFACE, linewidth=0.5)
    ax.set_yscale("log")
    ax.set_title("Video frame rate (fps)")
    ax.set_ylabel("clips (log scale)")
    ax = axes[1, 0]
    top = res.head(10)[::-1]
    ax.barh(top.index, top.values, color=BLUE, height=0.7)
    ax.set_title("Top 10 resolutions")
    ax.set_xlabel("clips")
    ax.grid(axis="y", visible=False)
    ax = axes[1, 1]
    sr = ok.sample_rate.dropna().astype(int).value_counts().sort_index()
    ax.bar([f"{k / 1000:g}k" for k in sr.index], sr.values, color=BLUE, width=0.6)
    for i, v in enumerate(sr.values):
        ax.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=7, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(top=sr.max() * 4)
    ax.set_title("Audio sample rate (Hz)")
    ax.set_ylabel("clips (log scale)")
    ax.grid(axis="x", visible=False)
    fig.suptitle(title, color=INK, fontsize=12)
    save(fig, fig_name)


# ======================================================================================
# VGGSound
# ======================================================================================
md("## VGGSound")
md()
vgg = pd.read_csv(os.path.join(ROOT, "vggsound/meta/vggsound.csv"), header=None,
                  names=["ytid", "start", "label", "split"], dtype={"ytid": str})
vgg["clip_id"] = vgg.ytid + "_" + vgg.start.astype(int).map("{:06d}".format)
md(f"**Official CSV:** {len(vgg):,} clips, {vgg.label.nunique()} classes, "
   f"{vgg.ytid.nunique():,} unique YouTube videos. Duplicate clip ids: {vgg.clip_id.duplicated().sum()}.")
md()
split_counts = vgg.split.value_counts()
md("Split sizes: " + ", ".join(f"{k} {v:,}" for k, v in split_counts.items()))
md()

vgg_probe = load_probe("vggsound")
have = set(vgg_probe.clip_id)
vgg["downloaded"] = vgg.clip_id.isin(have)
cov = vgg.groupby("split").downloaded.agg(["size", "sum"]).rename(columns={"size": "in_csv", "sum": "downloaded"})
cov["coverage_%"] = (100 * cov.downloaded / cov.in_csv).round(2)
md("**Download coverage vs. official CSV (HF mirror `Loie/VGGSound`):**")
md()
md_table(cov)
extra = have - set(vgg.clip_id)
md(f"Downloaded files not listed in the CSV: {len(extra):,}")
md()

cls = vgg.groupby(["label", "split"]).size().unstack(fill_value=0)
cls["total"] = cls.sum(axis=1)
cls = cls.sort_values("total", ascending=False)
cls.to_csv(os.path.join(OUT, "vggsound_class_counts.csv"))
md("Per-class clip counts (official CSV):")
md()
md_table(cls.describe().T[["mean", "std", "min", "50%", "max"]].round(1))
md("5 largest classes: " + ", ".join(f"{k} ({v})" for k, v in cls.total.head(5).items()))
md()
md("5 smallest classes: " + ", ".join(f"{k} ({v})" for k, v in cls.total.tail(5).items()))
md()
md(f"Imbalance ratio (max/min total): {cls.total.max() / cls.total.min():.1f}")
md()

fig, ax = plt.subplots(figsize=(11, 4))
x = np.arange(len(cls))
ax.bar(x, cls["train"], color=BLUE, width=0.8, label="train")
ax.bar(x, cls["test"], bottom=cls["train"], color=ORANGE, width=0.8, label="test")
ax.set_xlim(-1, len(cls))
ax.set_xticks([])
ax.set_xlabel(f"{len(cls)} classes, sorted by total clips")
ax.set_ylabel("clips")
ax.set_title("VGGSound clips per class (official CSV)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper right")
save(fig, "vggsound_class_counts.png")

md("### Media properties (downloaded clips)")
md()
media_section(vgg_probe, "VGGSound media properties", "vggsound_media.png")

# ======================================================================================
# AVE
# ======================================================================================
md("## AVE")
md()
ave_cols = ["category", "ytid", "quality", "start", "end"]
ave = pd.read_csv(os.path.join(ROOT, "ave/meta/Annotations.txt"), sep="&", header=0, names=ave_cols,
                  dtype={"ytid": str})
splits = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(os.path.join(ROOT, f"ave/meta/{s}Set.txt"), sep="&", header=None, names=ave_cols,
                    dtype={"ytid": str})
    d["split"] = s
    splits.append(d)
ave_split = pd.concat(splits, ignore_index=True)
ave_split["duration"] = ave_split.end - ave_split.start
md(f"**Annotations:** {len(ave):,} events, {ave.category.nunique()} categories, "
   f"{ave.ytid.nunique():,} unique videos. Quality labels: "
   + ", ".join(f"{k} ({v})" for k, v in ave.quality.value_counts().items()))
md()
md("Split sizes (events): " + ", ".join(f"{s} {n:,}" for s, n in ave_split.split.value_counts().items()))
md()
multi = ave.ytid.value_counts()
multi = multi[multi > 1]
md(f"Videos with more than one annotated event: {len(multi)} "
   f"({multi.sum()} events). Example: "
   + "; ".join(f"{v}: " + ", ".join(ave[ave.ytid == v].category) for v in multi.index[:3]))
md()
leak = ave_split.groupby("ytid").split.nunique()
md(f"Videos appearing in more than one split: {(leak > 1).sum()}")
md()

ave_probe = load_probe("ave")
ave_have = set(ave_probe.clip_id)
md(f"Annotated videos with a downloaded file: {ave.ytid.isin(ave_have).sum():,}/{len(ave):,} events, "
   f"{len(set(ave.ytid) & ave_have):,}/{ave.ytid.nunique():,} videos. "
   f"Files without annotation: {len(ave_have - set(ave.ytid))}")
md()

cat = ave_split.groupby(["category", "split"]).size().unstack(fill_value=0)[["train", "val", "test"]]
cat["total"] = cat.sum(axis=1)
cat = cat.sort_values("total", ascending=False)
cat.to_csv(os.path.join(OUT, "ave_category_counts.csv"))
md("Events per category:")
md()
md_table(cat)

md("Event duration (end - start, seconds; clips are 10 s with 1 s segments):")
md()
md_table(ave_split.duration.describe().to_frame("duration_s").T.round(2))
md(f"Events covering the full 10 s: {(ave_split.duration == 10).sum():,} "
   f"({100 * (ave_split.duration == 10).mean():.1f}%); zero-length events (start == end): "
   f"{(ave_split.duration == 0).sum()}; 1 s events: {(ave_split.duration == 1).sum()}")
md()
dur_by_split = ave_split.groupby("split").duration.agg(["mean", "median"]).round(2)
md_table(dur_by_split)

fig, ax = plt.subplots(figsize=(8, 7))
c = cat.total[::-1]
ax.barh(c.index, c.values, color=BLUE, height=0.7)
for y, v in enumerate(c.values):
    ax.text(v + 2, y, str(v), va="center", fontsize=7, color=INK2)
ax.set_xlabel("events (train + val + test)")
ax.set_title("AVE events per category")
ax.grid(axis="y", visible=False)
save(fig, "ave_category_counts.png")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
ax = axes[0]
dcount = ave_split.duration.value_counts().reindex(range(0, 11), fill_value=0)
ax.bar(dcount.index, dcount.values, color=BLUE, width=0.7)
ax.set_xticks(range(0, 11))
ax.set_xlabel("event length (s)")
ax.set_ylabel("events")
ax.set_title("AVE event length")
ax.grid(axis="x", visible=False)
ax = axes[1]
occ = [((ave_split.start <= t) & (ave_split.end > t)).mean() * 100 for t in range(10)]
ax.bar(range(10), occ, color=BLUE, width=0.7)
ax.set_xticks(range(10))
ax.set_xlabel("1 s segment index")
ax.set_ylabel("% of events active")
ax.set_ylim(0, 100)
ax.set_title("Where events fall in the 10 s clip")
ax.grid(axis="x", visible=False)
save(fig, "ave_event_timing.png")

md("### Media properties")
md()
media_section(ave_probe, "AVE media properties", "ave_media.png")

# ======================================================================================
# AVQA
# ======================================================================================
md("## AVQA (Yang et al., ACM MM 2022)")
md()
qa = []
for s in ["train", "val"]:
    with open(os.path.join(ROOT, f"avqa/meta/{s}_qa.json")) as f:
        for item in json.load(f):
            item["split"] = s
            qa.append(item)
qa = pd.DataFrame(qa)
qa["n_words"] = qa.question_text.str.split().str.len()
qa["n_choices"] = qa.multi_choice.str.len()
qa["answer_text"] = [c[a] for c, a in zip(qa.multi_choice, qa.answer)]
md(f"**QA pairs:** {len(qa):,} ("
   + ", ".join(f"{s} {n:,}" for s, n in qa.split.value_counts().items())
   + f"), unique videos: {qa.video_name.nunique():,}, unique question strings: {qa.question_text.nunique():,}")
md()
vid_split = qa.groupby("video_name").split.nunique()
md(f"Videos shared between train and val: {(vid_split > 1).sum()}. "
   f"QA pairs per video: mean {qa.groupby('video_name').size().mean():.2f}, "
   f"max {qa.groupby('video_name').size().max()}")
md()
md(f"Choices per question: " + ", ".join(f"{k} ({v:,})" for k, v in qa.n_choices.value_counts().items()))
md()

ct = pd.crosstab(qa.question_type, qa.question_relation, margins=True, margins_name="total")
ct = ct.sort_values("total", ascending=False)
ct.to_csv(os.path.join(OUT, "avqa_type_by_relation.csv"))
md("Question type x modality relation (all splits):")
md()
md_table(ct)

ans = pd.crosstab(qa.split, qa.answer)
md("Correct-answer index distribution (chance = 25%):")
md()
md_table((100 * ans.div(ans.sum(axis=1), axis=0)).round(2))

md("Question length (words):")
md()
md_table(qa.groupby("split").n_words.describe().round(2))

top_q = qa.question_text.value_counts().head(15)
md("Most frequent question strings:")
md()
md_table(pd.DataFrame({"count": top_q, "%": (100 * top_q / len(qa)).round(2)}))
top_a = qa.answer_text.str.lower().value_counts().head(15)
md("Most frequent correct answers:")
md()
md_table(pd.DataFrame({"count": top_a, "%": (100 * top_a / len(qa)).round(2)}))

# Link AVQA videos to VGGSound.
vids = pd.DataFrame({"video_name": qa.video_name.unique()})
vids = vids.merge(vgg[["clip_id", "split", "label"]].rename(columns={"clip_id": "video_name", "split": "vgg_split"}),
                  on="video_name", how="left")
vids["in_vgg_csv"] = vids.vgg_split.notna()
vids["downloaded"] = vids.video_name.isin(have)
avqa_split = qa.drop_duplicates("video_name").set_index("video_name").split
vids["avqa_split"] = vids.video_name.map(avqa_split)
link = vids.groupby("avqa_split").agg(videos=("video_name", "size"), in_vgg_csv=("in_vgg_csv", "sum"),
                                      downloaded=("downloaded", "sum"))
link["downloaded_%"] = (100 * link.downloaded / link.videos).round(2)
md("**AVQA videos vs. VGGSound** (AVQA clips are VGGSound clips, id `<ytid>_<start:06d>`):")
md()
md_table(link)
md("AVQA split vs. VGGSound split of the same clip:")
md()
md_table(pd.crosstab(vids.avqa_split, vids.vgg_split.fillna("not in csv")))
md(f"VGGSound classes covered by AVQA videos: {vids.label.nunique()} / {vgg.label.nunique()}")
md()

urls = pd.read_csv(os.path.join(ROOT, "avqa/meta/avqa_download_urls.csv"), skipinitialspace=True, dtype=str)
urls.columns = ["ytid", "start", "split"]
urls["clip_id"] = urls.ytid + "_" + urls.start.astype(int).map("{:06d}".format)
md(f"`avqa_download_urls.csv`: {len(urls):,} clips ("
   + ", ".join(f"{k} {v:,}" for k, v in urls.split.value_counts().items())
   + f"); clips referenced by QA but missing from it: {len(set(vids.video_name) - set(urls.clip_id))}")
md()
avqa_media = vgg_probe[vgg_probe.clip_id.isin(set(vids.video_name)) & vgg_probe.ok]
md(f"Duration of downloaded AVQA clips: mean {avqa_media.container_duration.mean():.2f} s, "
   f"min {avqa_media.container_duration.min():.2f} s, max {avqa_media.container_duration.max():.2f} s")
md()
vids.to_csv(os.path.join(OUT, "avqa_video_links.csv"), index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
ax = axes[0]
qt = pd.crosstab(qa.question_type, qa.split)[["train", "val"]]
qt = qt.loc[qt.sum(axis=1).sort_values().index]
y = np.arange(len(qt))
ax.barh(y + 0.2, qt["train"], height=0.38, color=BLUE, label="train")
ax.barh(y - 0.2, qt["val"], height=0.38, color=ORANGE, label="val")
ax.set_yticks(y, qt.index)
ax.set_xlabel("QA pairs")
ax.set_title("AVQA question types")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
ax = axes[1]
lens = qa.n_words.value_counts().sort_index()
ax.bar(lens.index, lens.values, color=BLUE, width=0.8)
ax.set_xlabel("question length (words)")
ax.set_ylabel("QA pairs")
ax.set_title("AVQA question length")
ax.grid(axis="x", visible=False)
save(fig, "avqa_questions.png")

with open(os.path.join(OUT, "summary.md"), "w") as f:
    f.write("\n".join(report) + "\n")
print("\n".join(report))
print(f"\nwrote {OUT}/summary.md")
