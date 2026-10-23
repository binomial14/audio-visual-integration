"""Build multiple-choice probe items: AVQA val, plus synthetic families whose answer depends on audio.

Every family is written to <AV_DATA_ROOT>/probe_items/<family>.jsonl, one item per line:
  {"item_id", "family", "video", "question", "choices", "answer", "meta"}
"video" is an mp4 whose audio track is the audio the item is about. Synthetic media go to
<AV_DATA_ROOT>/synth/<family>/. All synthetic audio is RMS-normalised per segment and re-encoded the same way for
every condition (including the unmodified controls), so the editing itself carries no answer signal.

Families
  avqa_val    AVQA val as released (flags: digitally silent audio, duplicate choices, VGGSound split).
  s1_swap     Contrast pairs from VGGSound test: the clip's own audio vs. audio from a different class.
              "Which sound can be heard?" (the visible class is always a choice) and
              "Is the source of the sound visible?" (yes / no).
  s2_distract AVQA val sound-source ("Come From") questions with distractors replaced by other sound-source
              answers (gold answers of other "Come From" questions) that are visible in the frames (CLIP)
              but not heard (CLAP).
  s3_shift    Sync triples: the same 6 s video window with audio in sync, 2 s early or 2 s late.
  s3_splice   Splice quadruples: 10 s video with audio halves from the clip itself or from another class.
  s4_ave      AVE single-event videos: when is the event both seen and heard (beginning / middle / end /
              throughout), class-balanced.

Inputs (under AV_DATA_ROOT): vggsound/meta/vggsound.csv and raw/video/, avqa/meta/val_qa.json, ave/meta/Annotations.txt
and raw/videos/, analysis/signal_vggsound.csv (analysis/signals.py) and embeddings/ (analysis/embeddings.py).
Media that already exist are not re-rendered, so rebuilding a family only recomputes its items.

Usage: python -I src/synthetic/build_items.py <family|all> [--items-dir DIR] [--workers W]
  --items-dir DIR   write the item files to DIR instead of <AV_DATA_ROOT>/probe_items (to compare a rebuild)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
EMB = os.path.join(ROOT, "embeddings")
ITEMS = os.path.join(ROOT, "probe_items")  # replaced by --items-dir
SYNTH = os.path.join(ROOT, "synth")
VDIR = os.path.join(ROOT, "vggsound/raw/video")
NPROC = 8  # replaced by --workers

N_SEC, SR, TEMP = 10, 48000, 100.0
TARGET_DB = -20.0          # per-segment RMS level of all synthetic audio
XFADE = 0.2                # s, crossfade at splice points
MIN_RANK = 50              # a class counts as "not seen" / "not heard" if ranked below this (of 310)
MAX_TEXT_SIM = 0.8         # two class names count as distinct below this text-embedding cosine
STATIC_MOTION = 0.5
N_S1, N_SHIFT, N_SPLICE = 800, 300, 250
SEED = 0

STOP = {"a", "an", "the", "of", "and", "or", "in", "on", "at", "with", "to", "is", "are", "for", "by",
        "sound", "sounds", "noise", "playing", "people", "person", "someone", "video", "s", "it", "its"}

AVE_PHRASE = {
    "Accordion": "accordion", "Acoustic guitar": "acoustic guitar", "Baby cry, infant cry": "crying baby",
    "Banjo": "banjo", "Bark": "barking dog", "Bus": "bus", "Cat": "cat", "Chainsaw": "chainsaw",
    "Church bell": "church bell", "Clock": "clock", "Female speech, woman speaking": "woman speaking",
    "Fixed-wing aircraft, airplane": "airplane", "Flute": "flute", "Frying (food)": "frying food",
    "Goat": "goat", "Helicopter": "helicopter", "Horse": "horse", "Male speech, man speaking": "man speaking",
    "Mandolin": "mandolin", "Motorcycle": "motorcycle", "Race car, auto racing": "race car",
    "Rodents, rats, mice": "rodent", "Shofar": "shofar", "Toilet flush": "flushing toilet",
    "Train horn": "train horn", "Truck": "truck", "Ukulele": "ukulele", "Violin, fiddle": "violin",
}
WHEN_CHOICES = ["only at the beginning", "only in the middle", "only at the end", "throughout the whole video"]
SHIFT_CHOICES = ["the sound is in sync with the picture", "the sound comes about 2 seconds too early",
                 "the sound comes about 2 seconds too late"]
SPLICE_CHOICES = ["neither; the sound matches throughout", "only the first half", "only the second half",
                  "both halves"]


# ---------------------------------------------------------------------------------- helpers
def l2n(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def ranks(scores: np.ndarray) -> np.ndarray:
    """0-based rank of every column within each row (0 = highest score)."""
    order = np.argsort(-scores, axis=1)
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(scores.shape[1])[None, :].repeat(len(scores), 0), axis=1)
    return r


def tokens(t: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z]+", t.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.add(w)
    return out


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", t.lower().strip())


def item(item_id: str, family: str, video: str, question: str, choices: list[str], answer: int, **meta) -> dict:
    return {"item_id": item_id, "family": family, "video": video, "question": question,
            "choices": list(choices), "answer": int(answer), "meta": meta}


def shuffled(rng: np.random.Generator, choices: list[str], correct: str) -> tuple[list[str], int]:
    perm = rng.permutation(len(choices))
    out = [choices[i] for i in perm]
    return out, out.index(correct)


def write_items(family: str, items: list[dict]) -> None:
    os.makedirs(ITEMS, exist_ok=True)
    path = os.path.join(ITEMS, f"{family}.jsonl")
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{family}: {len(items):,} items -> {path}", flush=True)


def decode_audio(path: str, start: float, dur: float) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path, "-vn",
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=300).stdout, np.float32).copy()
    n = int(round(dur * SR))
    return np.pad(x[:n], (0, max(0, n - len(x))))


def rms_norm(x: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2))
    if rms < 1e-5:
        return x
    return np.clip(x * (10 ** (TARGET_DB / 20) / rms), -1.0, 1.0)


def make_media(job: dict) -> str:
    """job: {"out", "video", "v_start", "dur", "segments": [(path, start, dur), ...]} -> mp4 at job["out"].
    Segments are RMS-normalised and joined with a linear crossfade of XFADE seconds."""
    out = job["out"]
    if os.path.exists(out):
        return out
    audio = None
    nx = int(XFADE * SR)
    for path, start, dur in job["segments"]:
        seg = rms_norm(decode_audio(path, start, dur))
        if audio is None:
            audio = seg
        else:
            ramp = np.linspace(0.0, 1.0, nx, dtype=np.float32)
            audio = np.concatenate([audio[:-nx], audio[-nx:] * (1 - ramp) + seg[:nx] * ramp, seg[nx:]])
    wav = out[:-4] + ".wav"
    sf.write(wav, audio, SR, subtype="FLOAT")
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{job['v_start']:.3f}", "-t", f"{job['dur']:.3f}",
           "-i", job["video"], "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-ac", "1", "-ar", str(SR),
           "-t", f"{job['dur']:.3f}", out + ".part.mp4"]
    subprocess.run(cmd, check=True, timeout=600)
    os.rename(out + ".part.mp4", out)
    os.remove(wav)
    return out


def render(family: str, jobs: list[dict]) -> None:
    os.makedirs(os.path.join(SYNTH, family), exist_ok=True)
    with Pool(NPROC) as pool:
        for k, _ in enumerate(pool.imap_unordered(make_media, jobs, chunksize=4)):
            if k % 200 == 0:
                print(f"  {family}: rendered {k}/{len(jobs)}", flush=True)


def media_path(family: str, name: str) -> str:
    return os.path.join(SYNTH, family, name + ".mp4")


# ---------------------------------------------------------------------------------- shared data
def load_context() -> dict:
    vgg = pd.read_csv(os.path.join(ROOT, "vggsound/meta/vggsound.csv"), header=None,
                      names=["ytid", "start", "label", "split"], dtype={"ytid": str})
    vgg["clip_id"] = vgg.ytid + "_" + vgg.start.astype(int).map("{:06d}".format)
    sig = pd.read_csv(os.path.join(ROOT, "analysis/signal_vggsound.csv"), dtype={"clip_id": str},
                      low_memory=False).set_index("clip_id")
    man = pd.read_csv(os.path.join(EMB, "manifest.csv"), dtype={"clip_id": str})
    E, T = np.load(os.path.join(EMB, "clips.npz")), np.load(os.path.join(EMB, "text.npz"))
    nf = np.clip(man.n_frames.values, 1, N_SEC)
    valid = (np.arange(N_SEC)[None, :] < nf[:, None]).astype(np.float32)[..., None]
    clip_vis = l2n((E["clip_vis"].astype(np.float32) * valid).sum(1) / valid.sum(1))
    ib_av = (l2n(E["ib_aud"].astype(np.float32).mean(1)) *
             l2n((E["ib_vis"].astype(np.float32) * valid).sum(1) / valid.sum(1))).sum(1)
    return {"vgg": vgg, "sig": sig, "man": man, "T": T, "clip_vis": clip_vis, "clap": l2n(E["clap_aud"]),
            "ib_av": ib_av, "row_of": {c: i for i, c in enumerate(man.clip_id)},
            "digital_silence": set(sig.index[sig.rms_db <= -99])}


def vgg_test_pool(ctx: dict) -> tuple:
    """VGGSound test clips with full-length audio and video, plus zero-shot class ranks per modality."""
    vgg, man, sig = ctx["vgg"], ctx["man"], ctx["sig"]
    labels = list(ctx["T"]["vgg_labels"])
    li = {l: i for i, l in enumerate(labels)}
    t = vgg[(vgg.split == "test") & vgg.clip_id.isin(ctx["row_of"]) & ~vgg.clip_id.isin(ctx["digital_silence"])].copy()
    t["row"] = t.clip_id.map(ctx["row_of"])
    t = t[(man.n_frames.values[t.row] >= N_SEC) & (man.audio_sec.values[t.row] >= N_SEC - 0.1)]
    t = t[t.clip_id.isin(sig.index)].reset_index(drop=True)
    t["cls"] = t.label.map(li)
    T = ctx["T"]
    vrank = ranks(ctx["clip_vis"][t.row.values] @ l2n(T["vgg_clip"]).T)
    arank = ranks(ctx["clap"][t.row.values] @ l2n(T["vgg_clap"]).T)
    t["v_ok"] = vrank[np.arange(len(t)), t.cls] == 0
    t["a_ok"] = arank[np.arange(len(t)), t.cls] == 0
    t["av_sim"] = ctx["ib_av"][t.row.values]
    t["path"] = [os.path.join(VDIR, c + ".mp4") for c in t.clip_id]
    tsim = np.maximum(l2n(T["vgg_clip"]) @ l2n(T["vgg_clip"]).T, l2n(T["vgg_clap"]) @ l2n(T["vgg_clap"]).T)
    return t, vrank, arank, tsim, labels


def clean_pool(t: pd.DataFrame) -> np.ndarray:
    """Clips where both modalities clearly show the labelled class: the 'matched' source material."""
    return np.where(t.v_ok & t.a_ok & (t.av_sim >= t.av_sim.quantile(0.4)))[0]


def find_donor(v: int, donors: np.ndarray, used: set, t: pd.DataFrame, vrank: np.ndarray, arank: np.ndarray,
               tsim: np.ndarray) -> int | None:
    """An audio donor whose class is neither seen in v's frames nor confusable with v's class."""
    lv = t.cls.values[v]
    for a in donors:
        la = t.cls.values[a]
        if a in used or la == lv or tsim[lv, la] >= MAX_TEXT_SIM:
            continue
        if vrank[v, la] >= MIN_RANK and arank[a, lv] >= MIN_RANK and arank[v, la] >= MIN_RANK:
            return a
    return None


# ---------------------------------------------------------------------------------- families
def build_avqa_val(ctx: dict) -> None:
    vgg = ctx["vgg"].set_index("clip_id")
    with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
        qa = json.load(f)
    items = []
    for q in qa:
        path = os.path.join(VDIR, q["video_name"] + ".mp4")
        if not os.path.exists(path):
            continue
        normed = [norm_text(c) for c in q["multi_choice"]]
        in_vgg = q["video_name"] in vgg.index
        items.append(item(f"avqa_{q['id']}", "avqa_val", path, q["question_text"], q["multi_choice"], q["answer"],
                          avqa_id=q["id"], question_type=q["question_type"], relation=q["question_relation"],
                          video_name=q["video_name"], vgg_label=vgg.label.get(q["video_name"]) if in_vgg else None,
                          vgg_split=vgg.split.get(q["video_name"]) if in_vgg else None,
                          digital_silence=q["video_name"] in ctx["digital_silence"],
                          duplicate_choices=len(set(normed)) < len(normed)))
    write_items("avqa_val", items)


def build_s1_swap(ctx: dict) -> None:
    fam = "s1_swap"
    rng = np.random.default_rng(SEED)
    t, vrank, arank, tsim, labels = vgg_test_pool(ctx)
    pool = rng.permutation(clean_pool(t))
    videos, donors = pool[::2], pool[1::2]
    used, items, jobs = set(), [], []
    q_what, q_vis = "Which sound can be heard in this video?", "Is the source of the sound visible in the video?"
    for v in videos:
        if len(jobs) >= 2 * N_S1:
            break
        a = find_donor(v, donors, used, t, vrank, arank, tsim)
        if a is None:
            continue
        lv, la = t.cls.values[v], t.cls.values[a]
        cand = [c for c in rng.permutation(len(labels)) if c not in (lv, la)
                and vrank[v, c] >= MIN_RANK and arank[a, c] >= MIN_RANK and arank[v, c] >= MIN_RANK
                and tsim[c, lv] < MAX_TEXT_SIM and tsim[c, la] < MAX_TEXT_SIM]
        second = [c for c in cand[1:] if tsim[c, cand[0]] < MAX_TEXT_SIM] if cand else []
        if not second:
            continue
        dis = [cand[0], second[0]]
        used.add(a)
        vid, aid = t.clip_id.values[v], t.clip_id.values[a]
        pair = f"{vid}__{aid}"
        choices, _ = shuffled(rng, [labels[lv], labels[la], labels[dis[0]], labels[dis[1]]], labels[lv])
        meta = dict(pair_id=pair, video_clip=vid, audio_clip=aid, video_label=labels[lv], audio_label=labels[la])
        for cond, src, lab in [("orig", v, lv), ("swap", a, la)]:
            out = media_path(fam, f"{cond}_{pair}")
            jobs.append({"out": out, "video": t.path.values[v], "v_start": 0.0, "dur": float(N_SEC),
                         "segments": [(t.path.values[src], 0.0, float(N_SEC))]})
            items.append(item(f"s1_{cond}_what_{pair}", fam, out, q_what, choices, choices.index(labels[lab]),
                              condition=cond, question_kind="what", **meta))
            items.append(item(f"s1_{cond}_visible_{pair}", fam, out, q_vis, ["yes", "no"], 0 if cond == "orig" else 1,
                              condition=cond, question_kind="visible", **meta))
    render(fam, jobs)
    write_items(fam, items)


def build_s2_distract(ctx: dict) -> None:
    fam = "s2_distract"
    T, row_of = ctx["T"], ctx["row_of"]
    vocab = list(T["avqa_choices"])
    vtok = [tokens(c) for c in vocab]
    vnorm = [norm_text(c) for c in vocab]
    # distractor candidates: phrases that are the gold answer of some "Come From" question, so every choice reads
    # like a sound source and the wording alone does not single out the gold answer
    with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
        source_like = {norm_text(q["multi_choice"][q["answer"]]) for q in json.load(f) if q["question_type"] == "Come From"}
    depictable = [n in source_like for n in vnorm]
    vclip, vclap = l2n(T["avqa_clip"]), l2n(T["avqa_clap"])
    tsim = np.maximum(vclip @ vclip.T, vclap @ vclap.T)
    vidx = {c: i for i, c in enumerate(vocab)}
    with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
        qa = [q for q in json.load(f) if q["question_type"] == "Come From" and q["video_name"] in row_of
              and q["video_name"] not in ctx["digital_silence"]]
    rows = np.array([row_of[q["video_name"]] for q in qa])
    vis_rank = ranks(ctx["clip_vis"][rows] @ vclip.T)
    aud_rank = ranks(ctx["clap"][rows] @ vclap.T)
    items = []
    for k, q in enumerate(qa):
        gold = q["multi_choice"][q["answer"]]
        g = vidx[gold]
        picked = []
        for c in np.argsort(vis_rank[k]):
            if vis_rank[k, c] >= 20 or len(picked) == 3:
                break
            if not depictable[c] or aud_rank[k, c] < 1000 or vnorm[c] == vnorm[g] or tsim[c, g] >= 0.75 or vtok[c] & vtok[g]:
                continue
            if any(vnorm[c] == vnorm[p] or tsim[c, p] >= 0.75 or vtok[c] & vtok[p] for p in picked):
                continue
            picked.append(c)
        if len(picked) < 2:
            continue
        others = [d for d in q["multi_choice"] if d != gold and vis_rank[k, vidx[d]] >= 20
                  and norm_text(d) not in {vnorm[p] for p in picked} | {vnorm[g]}]
        dis = [vocab[p] for p in picked] + others[: 3 - len(picked)]
        if len(dis) < 3:
            continue
        rng = np.random.default_rng(q["id"])
        choices, ans = shuffled(rng, [gold] + dis, gold)
        items.append(item(f"s2_{q['id']}", fam, os.path.join(VDIR, q["video_name"] + ".mp4"), q["question_text"],
                          choices, ans, avqa_id=q["id"], video_name=q["video_name"],
                          original_choices=q["multi_choice"], n_visible_distractors=len(picked)))
    write_items(fam, items)


def build_s3_shift(ctx: dict) -> None:
    fam = "s3_shift"
    t, *_ = vgg_test_pool(ctx)
    sig = ctx["sig"].loc[t.clip_id]
    rms = sig[[f"rms_s{i}" for i in range(N_SEC)]].values.astype(np.float64)
    mot = sig[[f"motion_s{i}" for i in range(N_SEC)]].values.astype(np.float64)
    rc, mc = rms - rms.mean(1, keepdims=True), mot - mot.mean(1, keepdims=True)
    corr = (rc * mc).sum(1) / np.maximum(np.sqrt((rc ** 2).sum(1) * (mc ** 2).sum(1)), 1e-8)
    ok = ((sig.n_cuts.values == 0) & (sig.motion_mean.values >= STATIC_MOTION) &
          (rms.max(1) - rms.min(1) >= 10) & (corr >= 0.5))
    sel = np.where(ok)[0][np.argsort(-corr[ok])][:N_SHIFT]
    rng = np.random.default_rng(SEED)
    q = "Is the audio synchronized with the video?"
    items, jobs = [], []
    for i in sel:
        cid, path = t.clip_id.values[i], t.path.values[i]
        choices, _ = shuffled(rng, SHIFT_CHOICES, SHIFT_CHOICES[0])
        for cond, a_start, correct in [("sync", 2.0, 0), ("early", 4.0, 1), ("late", 0.0, 2)]:
            out = media_path(fam, f"{cond}_{cid}")
            jobs.append({"out": out, "video": path, "v_start": 2.0, "dur": 6.0, "segments": [(path, a_start, 6.0)]})
            items.append(item(f"s3shift_{cond}_{cid}", fam, out, q, choices, choices.index(SHIFT_CHOICES[correct]),
                              condition=cond, group_id=cid, label=t.label.values[i], av_corr=float(corr[i])))
    render(fam, jobs)
    write_items(fam, items)


def build_s3_splice(ctx: dict) -> None:
    fam = "s3_splice"
    rng = np.random.default_rng(SEED + 1)
    t, vrank, arank, tsim, labels = vgg_test_pool(ctx)
    pool = rng.permutation(clean_pool(t))
    videos, donors = pool[::2], pool[1::2]
    used, items, jobs = set(), [], []
    half, h2 = N_SEC / 2 + XFADE / 2, N_SEC / 2 - XFADE / 2
    q = "In which part of the video does the sound not match what is shown?"
    for v in videos:
        if len(used) >= N_SPLICE:
            break
        b = find_donor(v, donors, used, t, vrank, arank, tsim)
        if b is None:
            continue
        used.add(b)
        A, B = t.path.values[v], t.path.values[b]
        gid = f"{t.clip_id.values[v]}__{t.clip_id.values[b]}"
        choices, _ = shuffled(rng, SPLICE_CHOICES, SPLICE_CHOICES[0])
        for cond, first, second, correct in [("neither", A, A, 0), ("first", B, A, 1),
                                             ("second", A, B, 2), ("both", B, B, 3)]:
            out = media_path(fam, f"{cond}_{gid}")
            jobs.append({"out": out, "video": A, "v_start": 0.0, "dur": float(N_SEC),
                         "segments": [(first, 0.0, half), (second, h2, half)]})
            items.append(item(f"s3splice_{cond}_{gid}", fam, out, q, choices, choices.index(SPLICE_CHOICES[correct]),
                              condition=cond, group_id=gid, video_label=t.label.values[v],
                              donor_label=t.label.values[b]))
    render(fam, jobs)
    write_items(fam, items)


def build_s4_ave(ctx: dict) -> None:
    fam = "s4_ave"
    ann = pd.read_csv(os.path.join(ROOT, "ave/meta/Annotations.txt"), sep="&")
    ann.columns = ["category", "ytid", "quality", "start", "end"]
    ann = ann[~ann.ytid.duplicated(keep=False)]
    s, e = ann.start.values, ann.end.values
    cond = np.select([(s == 0) & (e == N_SEC),
                      (s == 0) & (e >= 2) & (e <= 4),
                      (e == N_SEC) & (s >= 6) & (s <= 8),
                      (s >= 3) & (e <= 7) & (e - s >= 2)],
                     [3, 0, 2, 1], default=-1)
    ann = ann.assign(cond=cond)
    ann = ann[(ann.cond >= 0) & ann.ytid.map(lambda y: os.path.exists(os.path.join(ROOT, "ave/raw/videos", y + ".mp4")))]
    n_min = ann.cond.value_counts().min()
    ann = pd.concat([g.sample(n=n_min, random_state=SEED) for _, g in ann.groupby("cond")])
    print("s4_ave: per-condition count", n_min, flush=True)
    items = []
    for r in ann.itertuples():
        rng = np.random.default_rng(zlib.crc32(r.ytid.encode()))
        choices, ans = shuffled(rng, WHEN_CHOICES, WHEN_CHOICES[r.cond])
        items.append(item(f"s4_{r.ytid}", fam, os.path.join(ROOT, "ave/raw/videos", r.ytid + ".mp4"),
                          f"When can the {AVE_PHRASE[r.category]} be both seen and heard in this video?",
                          choices, ans, category=r.category, event_start=int(r.start), event_end=int(r.end),
                          condition=WHEN_CHOICES[r.cond]))
    write_items(fam, items)


BUILDERS = {"avqa_val": build_avqa_val, "s1_swap": build_s1_swap, "s2_distract": build_s2_distract,
            "s3_shift": build_s3_shift, "s3_splice": build_s3_splice, "s4_ave": build_s4_ave}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=[*BUILDERS, "all"])
    ap.add_argument("--items-dir", default=ITEMS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ITEMS, NPROC = args.items_dir, args.workers
    ctx = load_context()
    for fam in (BUILDERS if args.family == "all" else [args.family]):
        BUILDERS[fam](ctx)
