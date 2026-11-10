
import json
import sys
from pathlib import Path

REQUIRED_FIELDS = {
    "item_id", "source_dataset", "source_video_id",
    "family", "video", "question", "choices",
    "answer", "answer_type", "modality_label",
    "modality_verified", "question_type", "split",
    "verification_status", "meta",
}


def validate_item(item: dict) -> list[str]:
    errors = []

    missing = REQUIRED_FIELDS - item.keys()
    if missing:
        return [f"Missing field: {name}" for name in sorted(missing)]

    for name in (
        "item_id", "source_dataset", "source_video_id",
        "family", "question", "question_type"
    ):
        if not isinstance(item[name], str) or not item[name].strip():
            errors.append(f"Invalid {name}")

    if item["video"] is not None and (
        not isinstance(item["video"], str) or not item["video"].strip()
    ):
        errors.append("Invalid video path")

    if type(item["modality_verified"]) is not bool:
        errors.append("modality_verified must be boolean")

    if not isinstance(item["meta"], dict):
        errors.append("meta must be an object")

    if item["answer_type"] == "multiple_choice":
        choices = item["choices"]

        if not isinstance(choices, list) or len(choices) < 2:
            errors.append("Invalid multiple-choice options")
        else:
            if not all(
                isinstance(c, str) and c.strip()
                for c in choices
            ):
                errors.append("Empty or invalid choice")

            normalized = [
                c.strip().casefold()
                for c in choices if isinstance(c, str)
            ]

            if len(normalized) != len(set(normalized)):
                errors.append("Duplicate choices")

        if type(item["answer"]) is not int:
            errors.append("Answer must be an integer index")
        elif isinstance(choices, list) and not (
            0 <= item["answer"] < len(choices)
        ):
            errors.append("Answer index out of range")

    elif item["answer_type"] == "open_ended":
        if item["choices"] is not None:
            errors.append("Open-ended choices must be null")

        if not isinstance(item["answer"], str) or not item["answer"].strip():
            errors.append("Open-ended answer must be nonempty text")

    else:
        errors.append("Unknown answer_type")

    if not isinstance(item["split"], str) or not item["split"].strip():
        errors.append("Invalid split")

    if item["verification_status"] not in (
        "pending", "verified", "rejected"
    ):
        errors.append("Invalid verification_status")

    return errors


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python validate_unified.py <input.jsonl>")
        sys.exit(1)

    path = Path(sys.argv[1])
    valid = 0
    invalid = 0
    seen_ids = set()

    with path.open("r", encoding="utf-8-sig") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)

                if not isinstance(item, dict):
                    errors = ["Expected a JSON object"]
                else:
                    errors = validate_item(item)
                    item_id = item.get("item_id")

                    if isinstance(item_id, str):
                        if item_id in seen_ids:
                            errors.append("Duplicate item_id")
                        seen_ids.add(item_id)

            except json.JSONDecodeError as exc:
                errors = [f"Invalid JSON: {exc.msg}"]

            if errors:
                invalid += 1
                print(f"Line {line_number}: {', '.join(errors)}")
            else:
                valid += 1

    print(f"Valid items: {valid}")
    print(f"Invalid items: {invalid}")

    if invalid:
        sys.exit(1)


if __name__ == "__main__":
    main()
