import os

os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchvision"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import time
import re
import argparse
import subprocess
import cv2
import numpy as np
import torch
import gc

torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

from PIL import Image
from pathlib import Path
from collections import defaultdict
from functools import lru_cache

from transformers import (
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor
)

from qwen_omni_utils import process_mm_info

WORK = Path(os.environ["AV_ROOT"])
MODEL_ID = "Qwen/Qwen2.5-Omni-3B"

NUM_FRAMES = 4

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["visual", "audio", "av"],
    default="av"
)

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

parser.add_argument(
    "--dataset",
    choices=["WorldSense", "AV-SpeakerBench"],
    default=None
)

args = parser.parse_args()

# WORLDSENSE_AUDIO_LOCK
if args.dataset == "WorldSense" and args.mode == "audio":
    import fcntl

    audio_lock = open(
        os.environ["AV_ROOT"] + "/full/results/worldsense_audio.lock",
        "a"
    )

    try:
        fcntl.flock(
            audio_lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )
    except BlockingIOError:
        print(
            "WorldSense audio is running on another GPU. Skipping."
        )
        raise SystemExit(0)


MODE = args.mode

os.environ["HF_HOME"] = str(WORK / "models")

with open(Path(os.environ["EPIC_ROOT"]) / "full/data/all_tasks.jsonl") as f:
    tasks = [json.loads(line) for line in f]

if args.dataset:
    tasks = [
        t for t in tasks
        if t["dataset"] == args.dataset
    ]

if args.limit:
    tasks = tasks[:args.limit]

OUTPUT = Path(os.environ["EPIC_ROOT"]) / f"full/results/qwen_{MODE}.jsonl"

completed = set()

if OUTPUT.exists():
    with OUTPUT.open() as f:
        completed = {
            json.loads(line)["task_id"]
            for line in f if line.strip()
        }

print("Model:", MODEL_ID, flush=True)
print("Mode:", MODE, flush=True)
print("Tasks:", len(tasks), flush=True)
print("Already completed:", len(completed), flush=True)

print("Loading Qwen...", flush=True)

processor = Qwen2_5OmniProcessor.from_pretrained(
    MODEL_ID,
    local_files_only=True
)

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map={"": 0},
    local_files_only=True
)

model.disable_talker()
model.eval()

print("=== QWEN MODEL READY ===", flush=True)

print(
    "GPU memory:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB",
    flush=True
)


@lru_cache(maxsize=2)
def extract_frames(path):

    cap = cv2.VideoCapture(str(path))

    frames = []

    try:
        total = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if total <= 0:
            raise RuntimeError("Invalid video")

        indices = np.linspace(
            0, total - 1, NUM_FRAMES
        ).astype(int)

        for index in indices:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index)
            )

            ok, frame = cap.read()

            if ok:
                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                frames.append(Image.fromarray(rgb))

    finally:
        cap.release()

    if len(frames) != NUM_FRAMES:
        raise RuntimeError("Frame extraction failed")

    return frames


@lru_cache(maxsize=2)
def extract_audio(path):

    ffmpeg = WORK / "envs/qwen/bin/ffmpeg"

    audio = subprocess.check_output([
        str(ffmpeg),
        "-v", "error",
        "-i", str(path),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-f", "f32le",
        "-"
    ])

    waveform = np.frombuffer(
        audio,
        dtype=np.float32
    ).copy()

    if waveform.size == 0:
        raise RuntimeError("Empty audio")

    return waveform


@torch.inference_mode()
def predict(task):

    path = Path(os.environ["EPIC_ROOT"]) / "full/videos" / task["video_file"]

    content = []

    if MODE in ("visual", "av"):

        for frame in extract_frames(path):

            content.append({
                "type": "image",
                "image": frame,
                "max_pixels": 512 * 512
            })

    if MODE in ("audio", "av"):

        if task.get("audio_files"):
            for label, audio_path in zip(
                "ABCD", task["audio_files"]
            ):
                content.append({
                    "type": "text",
                    "text": "Sound " + label + ":"
                })
                content.append({
                    "type": "audio",
                    "audio": extract_audio(Path(audio_path))
                })
        else:
            content.append({
                "type": "audio",
                "audio": extract_audio(path)
            })

    content.append({
        "type": "text",
        "text": task["prompt"]
    })

    conversation = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are Qwen, a helpful assistant."
                }
            ]
        },
        {
            "role": "user",
            "content": content
        }
    ]

    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False
    )

    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=False
    )

    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=False
    )

    inputs = inputs.to(model.device).to(model.dtype)

    output = model.generate(
        **inputs,
        use_audio_in_video=False,
        return_audio=False,
        do_sample=False,
        max_new_tokens=64
    )

    generated = output[
        :, inputs.input_ids.shape[1]:
    ]

    prediction = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    return prediction.strip()


def normalize(text):

    text = text.lower().strip()

    text = re.sub(r"[^\w\s]", "", text)

    return " ".join(text.split())


def grade(task, prediction):

    if task["type"] == "FillIn":
        try:
            answer = json.loads(prediction.strip())
        except (ValueError, TypeError):
            return None

        if not isinstance(answer, list):
            return None

        if len(answer) != 4:
            return None

        if not all(type(x) is int for x in answer):
            return None

        if sorted(answer) != [1, 2, 3, 4]:
            return None

        return answer == task["expected"]


    text = prediction.strip()

    if task["type"] == "MCQ":

        match = re.fullmatch(
            r"(?:Answer\s*:\s*)?([ABCD])[.)]?",
            text,
            re.IGNORECASE
        )

        if not match:
            return None

        return (
            match.group(1).upper()
            == task["expected"]
        )

    if task["type"] == "TrueFalse":

        match = re.fullmatch(
            r"(?:Answer\s*:\s*)?(True|False)[.!]?",
            text,
            re.IGNORECASE
        )

        if not match:
            return None

        return (
            match.group(1).lower()
            == task["expected"].lower()
        )

    return (
        normalize(text)
        == normalize(task["expected"])
    )


for i, task in enumerate(tasks, 1):

    if task["task_id"] in completed:
        continue

    start = time.perf_counter()

    try:

        prediction = predict(task)

        correct = grade(task, prediction)

    except torch.cuda.OutOfMemoryError as e:

        print(
            "OOM - SKIPPING:", task["task_id"],
            flush=True
        )

        failure = {
            "task_id": task["task_id"],
            "dataset": task["dataset"],
            "video_file": task["video_file"],
            "type": task["type"],
            "modality": MODE,
            "error": str(e)
        }

        error_path = Path(os.environ["EPIC_ROOT"]) / f"full/results/qwen_{MODE}_errors.jsonl"

        with error_path.open("a") as f:
            f.write(json.dumps(failure) + "\n")

    except Exception as e:

        print(
            "ERROR:", task["task_id"], repr(e),
            flush=True
        )

        raise

    else:
        failure = None

    if failure is not None:
        gc.collect()
        torch.cuda.empty_cache()
        continue

    elapsed = time.perf_counter() - start

    result = {
        **task,
        "model": MODEL_ID,
        "modality": MODE,
        "num_frames": (
            NUM_FRAMES
            if MODE in ("visual", "av")
            else 0
        ),
        "prediction": prediction,
        "correct": correct,
        "latency_seconds": elapsed,
        "gpu": torch.cuda.get_device_name(0)
    }

    with OUTPUT.open("a") as f:

        f.write(
            json.dumps(result, ensure_ascii=False)
            + "\n"
        )

    print(
        f"[{i}/{len(tasks)}] "
        f"{task['dataset']} "
        f"{task['type']} "
        f"Prediction={prediction!r} "
        f"Expected={task['expected']!r} "
        f"Correct={correct} "
        f"Latency={elapsed:.2f}s",
        flush=True
    )


print("\n=== BENCHMARK PASS FINISHED ===")

with OUTPUT.open() as f:

    results = [json.loads(line) for line in f]

groups = defaultdict(list)

for r in results:

    groups[
        (r["dataset"], r["type"])
    ].append(r)

for (dataset, qtype), group in sorted(groups.items()):

    correct = sum(
        r["correct"] is True for r in group
    )

    unparsed = sum(
        r["correct"] is None for r in group
    )

    print(
        dataset,
        qtype,
        f"{correct}/{len(group)} correct",
        f"Accuracy: {correct / len(group):.2%}",
        f"Unparsed: {unparsed}"
    )

print("Saved:", OUTPUT)
