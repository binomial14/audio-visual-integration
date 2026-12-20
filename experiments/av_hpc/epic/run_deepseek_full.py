import os
import json
import time
import re
import cv2
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from collections import defaultdict
from transformers import AutoModelForCausalLM
from deepseek_vl2.models import DeepseekVLV2Processor

WORK = Path(os.environ["AV_ROOT"])
MODEL_ID = "deepseek-ai/deepseek-vl2-tiny"
NUM_FRAMES = 4

os.environ["HF_HOME"] = str(WORK / "models")

with open(Path(os.environ["EPIC_ROOT"]) / "full/data/all_tasks.jsonl") as f:
    tasks = [json.loads(line) for line in f]

OUTPUT = Path(os.environ["EPIC_ROOT"]) / "full/results/deepseek_visual.jsonl"
OUTPUT.parent.mkdir(exist_ok=True)

completed = set()

if OUTPUT.exists():
    with open(OUTPUT) as f:
        completed = {
            json.loads(line)["task_id"]
            for line in f if line.strip()
        }

print("Loading DeepSeek...", flush=True)

processor = DeepseekVLV2Processor.from_pretrained(
    MODEL_ID,
    local_files_only=True
)

tokenizer = processor.tokenizer

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    local_files_only=True
).cuda().eval()

print("Model ready!", flush=True)


def extract_frames(video_path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total <= 0:
            raise RuntimeError("Invalid video")

        indices = np.linspace(
            0, total - 1, NUM_FRAMES
        ).astype(int)

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()

            if ok:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
    finally:
        cap.release()

    if len(frames) != NUM_FRAMES:
        raise RuntimeError("Frame extraction failed")

    return frames


@torch.inference_mode()
def predict(task):
    path = Path(os.environ["EPIC_ROOT"]) / "full/videos" / task["video_file"]
    frames = extract_frames(path)

    prefix = "\n".join(
        f"Frame {i+1}: <image>"
        for i in range(len(frames))
    )

    conversation = [
        {
            "role": "<|User|>",
            "content": prefix + "\n" + task["prompt"]
        },
        {
            "role": "<|Assistant|>",
            "content": ""
        }
    ]

    inputs = processor(
        conversations=conversation,
        images=frames,
        force_batchify=True,
        system_prompt=""
    ).to(model.device)

    embeds = model.prepare_inputs_embeds(**inputs)

    outputs = model.language.generate(
        inputs_embeds=embeds,
        attention_mask=inputs.attention_mask,
        pad_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=64,
        do_sample=False,
        use_cache=True
    )

    return tokenizer.decode(
        outputs[0].cpu().tolist(),
        skip_special_tokens=True
    ).strip()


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
        return match.group(1).upper() == task["expected"]

    if task["type"] == "TrueFalse":
        match = re.fullmatch(
            r"(?:Answer\s*:\s*)?(True|False)[.!]?",
            text,
            re.IGNORECASE
        )
        if not match:
            return None
        return match.group(1).lower() == task["expected"].lower()

    return normalize(text) == normalize(task["expected"])


for i, task in enumerate(tasks, 1):

    if task["task_id"] in completed:
        continue

    start = time.perf_counter()

    try:
        prediction = predict(task)
    except Exception as e:
        print(f"ERROR {task['task_id']}: {e}", flush=True)
        raise

    elapsed = time.perf_counter() - start
    correct = grade(task, prediction)

    result = {
        **task,
        "model": MODEL_ID,
        "modality": "visual_only",
        "num_frames": NUM_FRAMES,
        "prediction": prediction,
        "correct": correct,
        "latency_seconds": elapsed
    }

    with open(OUTPUT, "a") as f:
        f.write(json.dumps(result) + "\n")

    print(f"\n[{i}/{len(tasks)}]", flush=True)
    print("Dataset:", task["dataset"])
    print("Type:", task["type"])
    print("Prediction:", prediction)
    print("Expected:", task["expected"])
    print("Correct:", correct)
    print(f"Latency: {elapsed:.2f}s", flush=True)

print("\n=== BENCHMARK COMPLETE ===")

with open(OUTPUT) as f:
    results = [json.loads(line) for line in f]

groups = defaultdict(list)

for r in results:
    groups[(r["dataset"], r["type"])].append(r)

for (dataset, qtype), group in sorted(groups.items()):
    scored = [r for r in group if r["correct"] is not None]
    correct = sum(r["correct"] is True for r in group)

    print(
        dataset, qtype,
        f"{correct}/{len(group)} correct",
        f"Accuracy: {100 * correct / len(group):.2f}%",
        f"Unparsed: {len(group) - len(scored)}"
    )

print("Saved:", OUTPUT)
