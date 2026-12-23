import os
os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchvision"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import re
import time
import torch

from pathlib import Path
from collections import Counter

from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor
)
from qwen_vl_utils import process_vision_info

WORK = Path(os.environ["EPIC_SHORTCUT_ROOT"]).expanduser().resolve()
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
RESULTS = WORK / "results"
RESULTS.mkdir(exist_ok=True)

OUTPUT = RESULTS / "qwen3vl_4b_trials.jsonl"

with (WORK / "items.jsonl").open() as f:
    items = [json.loads(line) for line in f]

assert len(items) == 876
assert len({x["item_id"] for x in items}) == 876

# Validate local videos and annotations
for item in items:
    path = WORK / "clips" / Path(item["video"]).name

    assert path.is_file(), f"Missing video: {path}"
    assert len(item["options"]) == 4
    assert 0 <= item["answer"] < 4

# Prepare three deterministic option permutations
rng = random.Random(42)

indices = list(range(len(items)))
rng.shuffle(indices)
omitted = {
    i: rank % 4
    for rank, i in enumerate(indices)
}

tasks = []

for i, item in enumerate(items):

    positions = [
        p for p in range(4)
        if p != omitted[i]
    ]

    rng.shuffle(positions)

    for trial, pos in enumerate(positions, 1):

        wrong = [
            k for k in range(4)
            if k != item["answer"]
        ]
        rng.shuffle(wrong)
        wrong.insert(pos, item["answer"])

        tasks.append({
            "task_id": f"{item['item_id']}_trial{trial}",
            "item_id": item["item_id"],
            "trial": trial,
            "video": str(
                WORK / "clips" /
                Path(item["video"]).name
            ),
            "question": item["question"],
            "options": [
                item["options"][k] for k in wrong
            ],
            "answer": "ABCD"[pos],
            "option_order": wrong
        })

assert len(tasks) == 2628

# Save reproducible trial design
with (RESULTS / "prepared_trials.jsonl").open("w") as f:
    for task in tasks:
        f.write(json.dumps(task) + "\n")

print("=== TRIAL VALIDATION ===")
print("Questions:", len(items))
print("Trials:", len(tasks))
print(
    "Answer distribution:",
    Counter(t["answer"] for t in tasks)
)

# Resume previously completed trials
completed = {}

if OUTPUT.exists():
    with OUTPUT.open() as f:
        for line in f:
            row = json.loads(line)
            completed[row["task_id"]] = row

print("Already completed:", len(completed))

print("Loading processor...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)

print("Loading Qwen3-VL...", flush=True)

model = Qwen3VLForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
    attn_implementation="sdpa"
).eval()

print("=== MODEL READY ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0))

# Reuse video preprocessing for consecutive trials
cached_path = None
cached_visual = None

@torch.inference_mode()
def predict(task):

    global cached_path, cached_visual

    options = "\n".join(
        f"{label}. {option}"
        for label, option in zip(
            "ABCD", task["options"]
        )
    )

    prompt = (
        task["question"] + "\n" +
        options + "\n"
        "Answer with only one letter: A, B, C or D."
    )

    messages = [{
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": Path(task["video"]).as_uri(),
                "fps": 1.0,
                "max_frames": 32,
                "max_pixels": 128 * 32 * 32,
                "total_pixels": 4096 * 32 * 32
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    }]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    if cached_path != task["video"]:

        cached_visual = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True
        )

        cached_path = task["video"]

    images, videos, video_kwargs = cached_visual
    video_tensors, metadata = zip(*videos)

    inputs = processor(
        text=[text],
        images=images,
        videos=list(video_tensors),
        video_metadata=list(metadata),
        return_tensors="pt",
        do_resize=False,
        **video_kwargs
    ).to(model.device)

    generated = model.generate(
        **inputs,
        max_new_tokens=8,
        do_sample=False
    )

    trimmed = generated[
        :, inputs.input_ids.shape[1]:
    ]

    raw = processor.batch_decode(
        trimmed,
        skip_special_tokens=True
    )[0].strip()

    match = re.fullmatch(
        r"([ABCD])[\.\s]*",
        raw,
        flags=re.IGNORECASE
    )

    prediction = (
        match.group(1).upper()
        if match else None
    )

    return prediction, raw


with OUTPUT.open("a", buffering=1) as f:

    for i, task in enumerate(tasks, 1):

        if task["task_id"] in completed:
            continue

        start = time.time()

        prediction, raw = predict(task)

        result = {
            **task,
            "model": MODEL_ID,
            "mode": "visual_only",
            "fps": 1.0,
            "max_frames": 32,
            "prediction": prediction,
            "raw_prediction": raw,
            "correct": prediction == task["answer"],
            "latency_seconds": round(
                time.time() - start, 3
            )
        }

        f.write(json.dumps(result) + "\n")
        f.flush()

        completed[task["task_id"]] = result

        print(
            f"[{i}/{len(tasks)}]",
            task["item_id"],
            f"Trial={task['trial']}",
            f"Prediction={prediction}",
            f"Expected={task['answer']}",
            f"Correct={result['correct']}",
            f"Latency={result['latency_seconds']}s",
            flush=True
        )

# Filtering
kept = []
removed = []
pending = []

for item in items:

    rows = [
        completed.get(
            f"{item['item_id']}_trial{trial}"
        )
        for trial in range(1, 4)
    ]

    if any(
        r is None or r["prediction"] is None
        for r in rows
    ):
        pending.append(item)

    elif all(r["correct"] for r in rows):
        removed.append(item)

    else:
        kept.append(item)

for name, group in [
    ("kept_items", kept),
    ("removed_items", removed),
    ("pending_items", pending)
]:

    with (RESULTS / f"{name}.jsonl").open("w") as f:
        for item in group:
            f.write(json.dumps(item) + "\n")

print("\n=== FILTERING COMPLETE ===")
print("Original questions:", len(items))
print("Completed trials:", len(completed))
print("Removed:", len(removed))
print("Kept:", len(kept))
print("Pending review:", len(pending))
print("Results:", RESULTS)

