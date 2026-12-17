"""avgen items for supervised fine-tuning and evaluation: selection, prompts, targets, media, answer scoring.

Items: the avgen items.jsonl (e.g. /scratch/lw4051/trials/avgen/v3b_20261217/items.jsonl): question, chain (ends with
"Answer: <answer>."), answer_type / answer_value / accepted_answers, media {"video", "audio"} (audio = a separate wav of
the clip's own track, or null when the track is in the video), duration, optional mc {"question", "options", "gold"}
(the MC view) and optional input_streams (a / v / av / none; baseline sets).

Input setting (the modality probe's settings; prompts.PREAMBLE gives the input line):
  av    frames + the clip's audio, interleaved (use_audio_in_video)       none  no media ("t" in the probe)
  a     the audio alone                                                    v     the frames alone
An item's setting is --input-streams if given, else its input_streams field, else av.

Prompt: <input line>\n<question>\nAnswer with a short phrase.  MC view: <input line>\n<mc question> (it ends with
"Answer with the option's letter.").
Target: the chain. For the MC view the chain's final "Answer: <text>." is replaced by "Answer: <gold letter>." so the
target answers what the MC prompt asks.

Media: 16 frames at interval starts over the clip, and the whole audio over the clip's span (modality_probe/media.py,
the probe's pipeline); no truncation of the audio (see modality_probe/qwen_omni_hf.py)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from modality_probe.prompts import PREAMBLE

SETTING = {"av": "av", "a": "a", "v": "v", "none": "t"}  # input_streams -> probe setting
SHORT = "Answer with a short phrase."
N_FRAMES = 16
ANSWER_RE = re.compile(r"Answer\s*:\s*(.+?)\s*$", re.S)


def load(path: Path, split: str | None) -> list[dict]:
    """Items of a split ("train"; "heldout" = every split except train; None = all)."""
    out = []
    for line in Path(path).read_text().splitlines():
        it = json.loads(line)
        s = it.get("split")
        if split is None or (split == "heldout" and s != "train") or (split not in (None, "heldout") and s == split):
            out.append(it)
    return out


def setting_of(it: dict, override: str | None) -> str:
    """Probe setting (av / a / v / t) for an item."""
    streams = override or it.get("input_streams") or "av"
    if streams not in SETTING:
        raise ValueError(f"input_streams {streams!r}")
    return SETTING[streams]


def prompt(it: dict, setting: str) -> str:
    if it.get("mc"):
        return f"{PREAMBLE[setting]}\n{it['mc']['question']}"
    return f"{PREAMBLE[setting]}\n{it['question']}\n{SHORT}"


def target(it: dict) -> str:
    chain = it["chain"].strip()
    if it.get("mc"):
        m = list(re.finditer(r"Answer\s*:", chain))
        if not m:
            raise ValueError(f"chain without Answer: {it['id']}")
        chain = chain[:m[-1].start()] + f"Answer: {it['mc']['gold']}."
    return chain


def extract_answer(text: str) -> str | None:
    """Text after the last "Answer:" (first line only, trailing period removed), or None."""
    m = list(re.finditer(r"Answer\s*:", text))
    if not m:
        return None
    ans = text[m[-1].end():].strip().split("\n")[0].strip()
    return ans[:-1].strip() if ans.endswith(".") else ans


def is_correct(it: dict, pred: str | None, score_fn) -> bool:
    """MC view: the letter; else the avgen scorer (answers.score(pred, answer_type, gold, accepted))."""
    if pred is None:
        return False
    if it.get("mc"):
        m = re.match(r"\W*([A-H])\b", pred)
        return bool(m) and m.group(1) == it["mc"]["gold"]
    return bool(score_fn(pred, it["answer_type"], it["answer_value"], it.get("accepted_answers")))


def decode(it: dict) -> dict:
    """The probe's media dict for an item: 16 frames (T, C, H, W uint8) and the clip-span audio."""
    import numpy as np
    import torch

    from modality_probe.media import decode_audio, decode_frames, duration, fit_audio

    video = it["media"]["video"]
    dur = float(it.get("duration") or duration(video))
    frames = decode_frames(video, N_FRAMES, dur, "start")
    audio = fit_audio(decode_audio(it["media"].get("audio") or video, dur + 1.0), dur).astype(np.float32)
    return {"video": torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).contiguous(),
            "audio": audio, "vfps": N_FRAMES / dur}
