"""Hard-set funnel, stage 1: describe each AVQA val video one modality at a time with Qwen3-Omni-30B-A3B (vLLM).

For every unique video in probe_items/avqa_val.jsonl:
  visual  8 frames (448x252, centres of 8 equal intervals), no audio -> what is visible
  audio   mono 16 kHz audio (<= 30 s), no frames                    -> what is audible
Greedy decoding, at most 256 new tokens. Output: <root>/hardset/descriptions.jsonl, one line per video
{"video_name", "visual", "audio"}; appended in chunks, so an interrupted run resumes.

Usage: python -I src/hardset/describe.py [limit]
"""
import json
import os
import subprocess
import sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
OUT = os.path.join(ROOT, "hardset", "descriptions.jsonl")
MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
NPROC = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
N_FRAMES, FW, FH, SR, MAX_AUDIO = 8, 448, 252, 16000, 30.0
CHUNK = 256
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")
ASK_VISUAL = ("These are frames from a video, in temporal order; you cannot hear its audio. Describe in detail what "
              "can be seen: the main objects, animals and people, what they are doing, the setting, any visible "
              "text, and how the scene changes over time. Describe only what is visible; do not guess sounds.")
ASK_AUDIO = ("This is the audio track of a video; you cannot see it. Describe in detail what can be heard: every "
             "sound source you can identify (for example instruments, animals, vehicles, machines, voices), what "
             "the sounds are like, any speech or music, and how the sounds change over time. Describe only what is "
             "audible; do not guess what the scene looks like.")


def prompt(placeholder: str, ask: str) -> str:
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{placeholder}{ask}<|im_end|>\n"
            "<|im_start|>assistant\n")


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    return float(out) if out else 10.0


def decode(path: str) -> tuple:
    dur = duration(path)
    frames = []
    for j in range(N_FRAMES):
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{(j + 0.5) * dur / N_FRAMES:.3f}", "-i", path, "-frames:v", "1",
               "-an", "-vf", f"scale={FW}:{FH}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        buf = subprocess.run(cmd, capture_output=True, timeout=120).stdout
        if len(buf) >= FW * FH * 3:
            frames.append(np.frombuffer(buf[: FW * FH * 3], np.uint8).reshape(FH, FW, 3))
        elif frames:
            frames.append(frames[-1])
    frames = frames or [np.zeros((FH, FW, 3), np.uint8)]
    frames += [frames[-1]] * (N_FRAMES - len(frames))
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-t", str(MAX_AUDIO),
           "-f", "f32le", "-"]
    audio = np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=300).stdout, np.float32).copy()
    if len(audio) < SR // 10:
        audio = np.zeros(SR, np.float32)
    return np.stack(frames), audio


def main() -> None:
    from vllm import LLM, SamplingParams

    videos = {}
    with open(os.path.join(ROOT, "probe_items", "avqa_val.jsonl")) as f:
        for line in f:
            it = json.loads(line)
            videos[it["meta"]["video_name"]] = it["video"]
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {json.loads(line)["video_name"] for line in f}
    todo = [(v, p) for v, p in sorted(videos.items()) if v not in done]
    if LIMIT:
        todo = todo[:LIMIT]
    print(f"videos: {len(videos):,}, done: {len(done):,}, to describe: {len(todo):,}", flush=True)
    if not todo:
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    import torch
    llm = LLM(model=MODEL, max_model_len=8192, max_num_seqs=64, gpu_memory_utilization=0.9,
              tensor_parallel_size=torch.cuda.device_count(), limit_mm_per_prompt={"image": 0, "video": 1, "audio": 1},
              seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=256)
    with Pool(NPROC) as pool, open(OUT, "a") as fout:
        for c in range(0, len(todo), CHUNK):
            chunk = todo[c: c + CHUNK]
            media = pool.map(decode, [p for _, p in chunk])
            reqs = []
            for frames, audio in media:
                reqs.append({"prompt": prompt("<|vision_start|><|video_pad|><|vision_end|>", ASK_VISUAL),
                             "multi_modal_data": {"video": frames}})
                reqs.append({"prompt": prompt("<|audio_start|><|audio_pad|><|audio_end|>", ASK_AUDIO),
                             "multi_modal_data": {"audio": (audio, SR)}})
            outs = llm.generate(reqs, sp, use_tqdm=False)
            for k, (v, _) in enumerate(chunk):
                fout.write(json.dumps({"video_name": v, "visual": outs[2 * k].outputs[0].text.strip(),
                                       "audio": outs[2 * k + 1].outputs[0].text.strip()}) + "\n")
            fout.flush()
            print(f"  {c + len(chunk)}/{len(todo)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
