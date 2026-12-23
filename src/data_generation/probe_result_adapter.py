
import argparse
import csv
import json
from pathlib import Path


PROBE_MODALITIES = {
    "qwen_text": "text",
    "omni_text": "text",
    "qwen_vl": "vision",
    "omni_vision": "vision",
    "qwen_audio": "audio",
    "omni_audio": "audio",
    "omni_av": "audio_visual",
}


def convert_probe_row(row: dict) -> dict:
    probe = row["probe"]

    if probe not in PROBE_MODALITIES:
        raise ValueError(f"Unknown probe: {probe}")

    item_id = row["item_id"].strip()
    if not item_id:
        raise ValueError("Empty item_id")

    k = int(row["k"])
    n_correct = int(row["n_correct"])

    if k < 2:
        raise ValueError("Expected at least two choices")

    if not 0 <= n_correct <= k:
        raise ValueError("Invalid n_correct")

    accuracy = n_correct / k

    # Match the existing shortcut_filter.py threshold.
    required_correct = (
        k if k < 4 else -(-3 * k // 4)
    )

    return {
        "item_id": item_id,
        "probe": probe,
        "modality": PROBE_MODALITIES[probe],
        "answer_type": "multiple_choice",
        "scoring_method": "choice_rotation",
        "num_trials": k,
        "num_correct": n_correct,
        "accuracy": accuracy,
        "solved": n_correct >= required_correct,
        "prediction_original": int(row["pred_orig"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    converted = []
    seen = set()

    with Path(args.input).open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.DictReader(f)

        for line_number, row in enumerate(reader, start=2):
            item = convert_probe_row(row)
            key = (item["item_id"], item["probe"])

            if key in seen:
                raise ValueError(
                    f"Duplicate probe result at line {line_number}: {key}"
                )

            seen.add(key)
            converted.append(item)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Converted probe results: {len(converted)}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
