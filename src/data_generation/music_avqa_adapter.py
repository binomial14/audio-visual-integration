from music_avqa_origin import load_video_origins
import argparse
import json
import re
from pathlib import Path


PLACEHOLDER_PATTERN = re.compile(r"<[^>]+>")


def reconstruct_question(question: str, values: list[str]) -> str:
    matches = PLACEHOLDER_PATTERN.findall(question)

    if len(matches) != len(values):
        raise ValueError(
            f"Placeholder mismatch: {len(matches)} placeholders, "
            f"{len(values)} values"
        )

    replacements = iter(values)

    return PLACEHOLDER_PATTERN.sub(
        lambda match: str(next(replacements)),
        question,
    )


def convert_item(
    item: dict,
    split: str,
    origin_map: dict[str, str],
) -> dict:
    types = json.loads(item["type"])
    values = json.loads(item["templ_values"])

    if not isinstance(types, list) or len(types) != 2:
        raise ValueError("Invalid question type")

    if not isinstance(values, list) or not all(
        isinstance(value, str) for value in values
    ):
        raise ValueError("Invalid template values")

    if item["question_deleted"] != 0:
        raise ValueError("Question marked as deleted")

    video_id = str(item["video_id"])
    question_id = item["question_id"]
    if video_id not in origin_map:
        raise ValueError(f"Unknown video origin: {video_id}")

    video_origin = origin_map[video_id]

    question = reconstruct_question(
        item["question_content"],
        values,
    )

    return {
        "item_id": f"music_avqa_{split}_{video_id}_{question_id}",
        "source_dataset": "music_avqa",
        "source_video_id": video_id,
        "family": "music_avqa",
        "video": None,
        "question": question,
        "choices": None,
        "answer": item["anser"],
        "answer_type": "open_ended",
        "modality_label": types[0],
        "modality_verified": False,
        "question_type": types[1],
        "split": split,
        "verification_status": "pending",
        "meta": {
            "original_question_id": question_id,
            "original_question": item["question_content"],
            "template_values": values,
            "question_deleted": item["question_deleted"],
            "video_origin": video_origin,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        required=True,
    )
    parser.add_argument("--origin-root", required=True)
    args = parser.parse_args()
    origin_map = load_video_origins(Path(args.origin_root))

    input_path = Path(args.input)
    output_path = Path(args.output)

    with input_path.open("r", encoding="utf-8-sig") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError("Expected a JSON array")

    converted = []
    rejected = []

    for index, item in enumerate(items):
        try:
            converted.append(convert_item(item, args.split, origin_map))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            rejected.append((index, str(exc)))

    if rejected:
        print(f"Rejected records: {len(rejected)}")
        for index, reason in rejected[:10]:
            print(f"  Record {index}: {reason}")
        raise ValueError("Conversion failed; output not written")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Input records: {len(items)}")
    print(f"Converted records: {len(converted)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
