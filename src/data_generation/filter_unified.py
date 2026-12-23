
import argparse
import json
import re
from collections import Counter
from pathlib import Path


PLACEHOLDER_PATTERN = re.compile(r"<[^>]+>")


def should_keep(
    item: dict,
    modality: str,
    question_type: str | None,
    video_origin: str | None,
) -> tuple[bool, str]:
    if item["modality_label"] != modality:
        return False, "modality_mismatch"

    if question_type is not None and item["question_type"] != question_type:
        return False, "question_type_mismatch"

    if video_origin is not None:
        if item.get("meta", {}).get("video_origin") != video_origin:
            return False, "video_origin_mismatch"

    if item["verification_status"] == "rejected":
        return False, "previously_rejected"

    if not item["question"].strip():
        return False, "empty_question"

    if PLACEHOLDER_PATTERN.search(item["question"]):
        return False, "unresolved_placeholder"

    if not str(item["answer"]).strip():
        return False, "empty_answer"

    return True, "candidate"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--modality", default="Audio-Visual")
    parser.add_argument("--question-type")
    parser.add_argument("--split", default="train")
    parser.add_argument(
        "--video-origin",
        choices=("real", "fake"),
        default=None,
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    counts = Counter()
    candidates = []
    seen_ids = set()

    with input_path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            item = json.loads(line)
            counts["input"] += 1

            if item["item_id"] in seen_ids:
                counts["duplicate_item_id"] += 1
                continue

            seen_ids.add(item["item_id"])

            if item["split"] != args.split:
                counts["split_mismatch"] += 1
                continue

            keep, reason = should_keep(
                item,
                args.modality,
                args.question_type,
                args.video_origin,
            )

            if keep:
                candidates.append(item)
                counts["candidate"] += 1
            else:
                counts[reason] += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for item in candidates:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Filtering Summary")
    for name, count in sorted(counts.items()):
        print(f"{name}: {count}")

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
