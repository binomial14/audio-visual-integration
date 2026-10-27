
import json
import sys
from pathlib import Path


def validate_item(item: dict) -> list[str]:
    errors = []

    required = [
        "item_id",
        "family",
        "video",
        "question",
        "choices",
        "answer",
        "meta",
    ]

    for field in required:
        if field not in item:
            errors.append(f"Missing field: {field}")

    if errors:
        return errors

    if not isinstance(item["choices"], list) or len(item["choices"]) < 2:
        errors.append("Invalid choices")

    if isinstance(item["choices"], list):
        normalized = [
            str(choice).strip().lower()
            for choice in item["choices"]
        ]

        if len(normalized) != len(set(normalized)):
            errors.append("Duplicate choices")

    if type(item["answer"]) is not int:
        errors.append("Answer must be an integer")
    elif isinstance(item["choices"], list) and not (
        0 <= item["answer"] < len(item["choices"])
    ):
        errors.append("Answer index out of range")

    if not isinstance(item["meta"], dict):
        errors.append("Invalid metadata")

    return errors


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python validate_items.py <input.jsonl>")
        sys.exit(1)

    path = Path(sys.argv[1])
    valid = 0
    invalid = 0

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                item = json.loads(line)
                errors = (
                    validate_item(item)
                    if isinstance(item, dict)
                    else ["Expected a JSON object"]
                )
            except json.JSONDecodeError as e:
                errors = [f"Invalid JSON: {e.msg}"]

            if errors:
                invalid += 1
                print(f"Line {line_number}: {', '.join(errors)}")
            else:
                valid += 1

    print(f"Valid items: {valid}")
    print(f"Invalid items: {invalid}")


if __name__ == "__main__":
    main()
