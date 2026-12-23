
import argparse
import csv
from pathlib import Path


def is_candidate(row: dict[str, str]) -> bool:
    needs_both = row["label"] == "needs-both"
    no_duplicate = row["duplicate_choices"].strip().lower() == "false"

    return needs_both and no_duplicate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()

    with args.input_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"item_id", "label", "duplicate_choices"}

        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("Missing required CSV columns")

        rows = list(reader)
        columns = reader.fieldnames

    selected = [row for row in rows if is_candidate(row)]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected)

    print(f"Input rows: {len(rows)}")
    print(f"Candidate rows: {len(selected)}")
    print(f"Output: {args.output_csv}")


if __name__ == "__main__":
    main()
