"""Phase B: per-second audio and visual embeddings with ImageBind, CLIP and CLAP.

Clips: VGGSound test split, all of AVE, and AVQA val videos (deduplicated by clip id).
Each clip is decoded once:
  frames : 10 RGB frames at t = 0.5, 1.5, ..., 9.5 s, short side resized to 224 (bicubic), center crop
  audio  : mono 16 kHz (ImageBind) and 48 kHz (CLAP), padded / trimmed to 10 s
Per clip it stores
  ib_vis  (10, 1024)  ImageBind vision embedding of each frame
  ib_aud  (10, 1024)  ImageBind audio embedding of a 2 s window centred on each second
  clip_vis (10, 768)  CLIP ViT-L/14 image embedding of each frame
  clap_aud (512,)     CLAP embedding of the whole 10 s audio
All embeddings are L2-normalised and stored as float16. Text embeddings for the VGGSound and
AVE class names and for all AVQA val answer choices are stored alongside.

Usage: python -I src/analysis/embeddings.py [out_dir]
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import ClapFeatureExtractor, ClapModel, ClapProcessor, CLIPModel, CLIPProcessor

import imagebind
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType
from imagebind.models.multimodal_preprocessors import SimpleTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "embeddings")
IB_CKPT = os.environ["IMAGEBIND_CKPT"]  # path to imagebind_huge.pth
CLIP_NAME = "openai/clip-vit-large-patch14"
CLAP_NAME = "laion/larger_clap_general"

N_SEC, SIZE = 10, 224
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
IB_MEL_MEAN, IB_MEL_STD = -4.268, 9.138
BATCH = 16
DEVICE = "cuda"


# ---------------------------------------------------------------------------------- manifest
def build_manifest() -> pd.DataFrame:
    vgg = pd.read_csv(os.path.join(ROOT, "vggsound/meta/vggsound.csv"), header=None,
                      names=["ytid", "start", "label", "split"], dtype={"ytid": str})
    vgg["clip_id"] = vgg.ytid + "_" + vgg.start.astype(int).map("{:06d}".format)
    vdir = os.path.join(ROOT, "vggsound/raw/video")
    rows = {}
    for cid in vgg[vgg.split == "test"].clip_id:
        rows.setdefault(cid, {"path": os.path.join(vdir, cid + ".mp4"), "sets": set()})["sets"].add("vgg_test")
    with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
        for item in json.load(f):
            cid = item["video_name"]
            rows.setdefault(cid, {"path": os.path.join(vdir, cid + ".mp4"), "sets": set()})["sets"].add("avqa_val")
    adir = os.path.join(ROOT, "ave/raw/videos")
    for fn in sorted(os.listdir(adir)):
        if fn.endswith(".mp4"):
            cid = "ave:" + fn[:-4]
            rows[cid] = {"path": os.path.join(adir, fn), "sets": {"ave"}}
    man = pd.DataFrame([{"clip_id": k, "path": v["path"], "sets": "|".join(sorted(v["sets"]))}
                        for k, v in rows.items()])
    man = man[man.path.map(os.path.exists)].reset_index(drop=True)
    return man, vgg


# ---------------------------------------------------------------------------------- decoding
def decode_frames(path: str) -> np.ndarray:
    vf = f"fps=2,scale={SIZE}:{SIZE}:force_original_aspect_ratio=increase:flags=bicubic,crop={SIZE}:{SIZE}"
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    fr = np.frombuffer(out, np.uint8)
    fr = fr[: len(fr) // (SIZE * SIZE * 3) * SIZE * SIZE * 3].reshape(-1, SIZE, SIZE, 3)
    fr = fr[1::2][:N_SEC].copy()  # frames at 0.5, 1.5, ... s
    n = len(fr)
    if n == 0:
        return np.zeros((N_SEC, SIZE, SIZE, 3), np.uint8), 0
    if n < N_SEC:
        fr = np.concatenate([fr, np.repeat(fr[-1:], N_SEC - n, axis=0)])
    return fr, n


def decode_audio(path: str, sr: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=300).stdout, np.float32).copy()
    n = len(x)
    x = x[: N_SEC * sr]
    if len(x) < N_SEC * sr:
        x = np.pad(x, (0, N_SEC * sr - len(x)))
    return x, n / sr


def ib_melspec(wave16k: np.ndarray) -> torch.Tensor:
    """ImageBind audio preprocessing for one 2 s window -> (1, 128, 204)."""
    w = torch.from_numpy(wave16k).unsqueeze(0)
    w = w - w.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        w, htk_compat=True, sample_frequency=16000, use_energy=False, window_type="hanning",
        num_mel_bins=128, dither=0.0, frame_length=25, frame_shift=10).transpose(0, 1)
    p = 204 - fbank.shape[1]
    fbank = F.pad(fbank, (0, p)) if p > 0 else fbank[:, :204]
    return ((fbank - IB_MEL_MEAN) / IB_MEL_STD).unsqueeze(0)


class ClipDataset(Dataset):
    def __init__(self, paths: list[str]):
        self.paths = paths
        self.clap_fe = ClapFeatureExtractor.from_pretrained(CLAP_NAME)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        path = self.paths[i]
        frames, n_frames = decode_frames(path)
        a16, sec16 = decode_audio(path, 16000)
        a48, _ = decode_audio(path, 48000)
        mels = []
        for s in range(N_SEC):
            st = int(min(max(s + 0.5 - 1.0, 0.0), N_SEC - 2.0) * 16000)
            mels.append(ib_melspec(a16[st: st + 32000]))
        clap_in = self.clap_fe(a48, sampling_rate=48000, return_tensors="pt")
        return {
            "idx": i,
            "frames": torch.from_numpy(frames),
            "n_frames": n_frames,
            "audio_sec": sec16,
            "mels": torch.stack(mels),
            "clap_feat": clap_in["input_features"][0],
            "clap_longer": clap_in["is_longer"][0] if "is_longer" in clap_in else torch.tensor([False]),
        }


def collate(items: list[dict]) -> dict:
    out = {}
    for k in items[0]:
        v = [it[k] for it in items]
        out[k] = torch.stack(v) if isinstance(v[0], torch.Tensor) else torch.tensor(v)
    return out


# ---------------------------------------------------------------------------------- models
def load_models() -> tuple:
    ib = imagebind_model.imagebind_huge(pretrained=False)
    ib.load_state_dict(torch.load(IB_CKPT, map_location="cpu", weights_only=True))
    ib = ib.eval().half().to(DEVICE)
    clip = CLIPModel.from_pretrained(CLIP_NAME, torch_dtype=torch.float16).eval().to(DEVICE)
    clap = ClapModel.from_pretrained(CLAP_NAME).eval().to(DEVICE)  # fp32: small, avoids fp16 mel issues
    return ib, clip, clap


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1)


@torch.no_grad()
def embed_batch(batch: dict, ib, clip, clap) -> dict:
    b = batch["frames"].shape[0]
    imgs = batch["frames"].to(DEVICE).flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
    imgs = ((imgs - CLIP_MEAN.to(DEVICE)) / CLIP_STD.to(DEVICE)).half()
    mels = batch["mels"].to(DEVICE).flatten(0, 1).half()
    ib_out = ib({ModalityType.VISION: imgs, ModalityType.AUDIO: mels})
    ib_vis = norm(ib_out[ModalityType.VISION]).view(b, N_SEC, -1)
    ib_aud = norm(ib_out[ModalityType.AUDIO]).view(b, N_SEC, -1)
    clip_vis = norm(clip.get_image_features(pixel_values=imgs)).view(b, N_SEC, -1)
    clap_aud = norm(clap.get_audio_features(input_features=batch["clap_feat"].to(DEVICE),
                                            is_longer=batch["clap_longer"].to(DEVICE)))
    return [t.half().cpu().numpy() for t in (ib_vis, ib_aud, clip_vis, clap_aud)]


@torch.no_grad()
def embed_texts(texts: list[str], prompt: str, ib, ib_tok, clip, clip_proc, clap, clap_proc,
                which: str) -> np.ndarray:
    prompted = [prompt.format(t) for t in texts]
    out = []
    for i in range(0, len(prompted), 256):
        chunk = prompted[i: i + 256]
        if which == "ib":
            tok = ib_tok(chunk).view(len(chunk), -1).to(DEVICE)
            out.append(norm(ib({ModalityType.TEXT: tok})[ModalityType.TEXT]))
        elif which == "clip":
            inp = clip_proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            out.append(norm(clip.get_text_features(**inp)))
        else:
            inp = clap_proc(text=chunk, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            out.append(norm(clap.get_text_features(**inp)))
    return torch.cat(out).half().cpu().numpy()


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    man, vgg = build_manifest()
    limit = int(os.environ.get("LIMIT", 0))
    if limit:
        man = man.sample(n=limit, random_state=0).reset_index(drop=True)
    print(f"clips: {len(man):,}", man.sets.str.split("|").explode().value_counts().to_dict(), flush=True)
    ib, clip, clap = load_models()
    ib_tok = SimpleTokenizer(bpe_path=os.path.join(os.path.dirname(imagebind.__file__), "bpe",
                                                   "bpe_simple_vocab_16e6.txt.gz"))
    clip_proc = CLIPProcessor.from_pretrained(CLIP_NAME)
    clap_proc = ClapProcessor.from_pretrained(CLAP_NAME)

    # ---- text
    ave_labels = sorted(pd.read_csv(os.path.join(ROOT, "ave/meta/Annotations.txt"), sep="&").Category.unique())
    vgg_labels = sorted(vgg.label.unique())
    with open(os.path.join(ROOT, "avqa/meta/val_qa.json")) as f:
        avqa_choices = sorted({c for item in json.load(f) for c in item["multi_choice"]})
    text = {"vgg_labels": np.array(vgg_labels), "ave_labels": np.array(ave_labels),
            "avqa_choices": np.array(avqa_choices)}
    for key, texts in [("vgg", vgg_labels), ("ave", ave_labels), ("avqa", avqa_choices)]:
        text[f"{key}_ib_vis"] = embed_texts(texts, "a photo of {}.", ib, ib_tok, clip, clip_proc, clap, clap_proc, "ib")
        text[f"{key}_ib_aud"] = embed_texts(texts, "the sound of {}.", ib, ib_tok, clip, clip_proc, clap, clap_proc, "ib")
        text[f"{key}_clip"] = embed_texts(texts, "a photo of {}.", ib, ib_tok, clip, clip_proc, clap, clap_proc, "clip")
        text[f"{key}_clap"] = embed_texts(texts, "the sound of {}.", ib, ib_tok, clip, clip_proc, clap, clap_proc, "clap")
    np.savez(os.path.join(OUT, "text.npz"), **text)
    print("text embeddings saved", {k: v.shape for k, v in text.items()}, flush=True)

    # ---- clips
    n = len(man)
    ib_vis = np.zeros((n, N_SEC, 1024), np.float16)
    ib_aud = np.zeros((n, N_SEC, 1024), np.float16)
    clip_vis = np.zeros((n, N_SEC, 768), np.float16)
    clap_aud = np.zeros((n, 512), np.float16)
    n_frames = np.zeros(n, np.int16)
    audio_sec = np.zeros(n, np.float32)
    loader = DataLoader(ClipDataset(man.path.tolist()), batch_size=BATCH, num_workers=int(os.environ.get("NWORKERS", 16)),
                        collate_fn=collate, pin_memory=True)
    for bi, batch in enumerate(loader):
        idx = batch["idx"].numpy()
        ib_vis[idx], ib_aud[idx], clip_vis[idx], clap_aud[idx] = embed_batch(batch, ib, clip, clap)
        n_frames[idx] = batch["n_frames"].numpy()
        audio_sec[idx] = batch["audio_sec"].numpy()
        if bi % 100 == 0:
            print(f"  {min((bi + 1) * BATCH, n)}/{n}", flush=True)

    man["n_frames"], man["audio_sec"] = n_frames, audio_sec
    man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    np.savez(os.path.join(OUT, "clips.npz"), ib_vis=ib_vis, ib_aud=ib_aud, clip_vis=clip_vis, clap_aud=clap_aud)
    print(f"saved {n:,} clips to {OUT}")


if __name__ == "__main__":
    main()
