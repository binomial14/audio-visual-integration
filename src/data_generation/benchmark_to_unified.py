"""Convert existing benchmark loader outputs into unified QA items.

Supported loader outputs:
- dailyomni.py
- worldsense.py

This does not run Qwen or verify that a question needs both modalities.
"""

from collections import Counter


SUPPORTED_DATASETS = {"dailyomni", "worldsense"}


def convert_item(item, dataset, split="test"):
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    required = ("id", "video_id", "question", "choices", "answer")
    missing = [field for field in required if field not in item]
    if missing:
        raise ValueError(f"Missing fields: {missing}")

    original_id = str(item["id"])
    video_id = str(item["video_id"])
    question = item["question"]
    choices = item["choices"]
    answer = item["answer"]

    if not original_id.strip() or not video_id.strip():
        raise ValueError("Empty item ID or video ID")

    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Empty question: {original_id}")

    if not isinstance(choices, list) or len(choices) not in (3, 4):
        raise ValueError(
            f"Expected 3 or 4 choices: {original_id}"
        )

    if any(
        not isinstance(choice, str) or not choice.strip()
        for choice in choices
    ):
        raise ValueError(f"Invalid choice: {original_id}")

    normalized_choices = [
        choice.strip() for choice in choices
    ]

    if len(set(c.casefold() for c in normalized_choices)) != len(normalized_choices):
        raise ValueError(f"Duplicate choices: {original_id}")

    if (
        isinstance(answer, bool)
        or not isinstance(answer, int)
        or not 0 <= answer < len(choices)
    ):
        raise ValueError(f"Invalid answer index: {original_id}")

    if "video" in item and item["video"] is not None:
        if not isinstance(item["video"], str):
            raise ValueError(f"Invalid video path: {original_id}")

    # Preserve original loader ID for future Qwen result joins.
    # No claim is made that the legacy probe uses the same item_id.
    meta = {
        "original_item_id": original_id,
        "original_video_id": video_id,
        "probe_join_id": original_id,
        "adapter_version": "benchmark-to-unified-v1",
    }

    if "duration" in item:
        meta["duration"] = item["duration"]

    if "type" in item:
        meta["original_question_type"] = item["type"]

    return {
        "item_id": f"{dataset}_{original_id}",
        "source_dataset": dataset,
        "source_video_id": video_id,
        "family": "original",
        "video": item.get("video"),
        "question": question.strip(),
        "choices": normalized_choices,
        "answer": answer,
        "answer_type": "multiple_choice",
        "modality_label": "unknown",
        "modality_verified": False,
        "question_type": str(item.get("type") or "unknown"),
        "split": split,
        "verification_status": "pending",
        "meta": meta,
    }


def convert_dataset(items, dataset, split="test"):
    converted = [
        convert_item(item, dataset, split)
        for item in items
    ]

    ids = [item["item_id"] for item in converted]
    duplicates = [
        key for key, count in Counter(ids).items()
        if count > 1
    ]

    if duplicates:
        raise ValueError(f"Duplicate item IDs: {duplicates[:5]}")

    return converted


def write_jsonl(items, output_path):
    import json
    from pathlib import Path

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")

    with path.open("w", encoding="utf-8") as file:
        for item in items:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    return len(items)

