
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def validate_join(
    items: list[dict],
    results: list[dict],
) -> dict:
    item_ids = [item["item_id"] for item in items]
    result_keys = [
        (row["item_id"], row["probe"])
        for row in results
    ]

    item_id_set = set(item_ids)

    duplicate_item_ids = sum(
        count - 1
        for count in Counter(item_ids).values()
        if count > 1
    )

    duplicate_results = sum(
        count - 1
        for count in Counter(result_keys).values()
        if count > 1
    )

    unknown_item_ids = {
        row["item_id"]
        for row in results
        if row["item_id"] not in item_id_set
    }

    probes_by_item = defaultdict(set)

    for row in results:
        if row["item_id"] in item_id_set:
            probes_by_item[row["item_id"]].add(row["probe"])

    return {
        "dataset_items": len(items),
        "probe_results": len(results),
        "duplicate_dataset_ids": duplicate_item_ids,
        "duplicate_probe_results": duplicate_results,
        "unknown_item_ids": len(unknown_item_ids),
        "items_with_probe_results": len(probes_by_item),
        "items_without_probe_results": (
            len(item_id_set) - len(probes_by_item)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()

    items = load_jsonl(Path(args.items))
    results = load_jsonl(Path(args.results))

    summary = validate_join(items, results)

    print("Probe-Dataset Join Validation")
    for name, value in summary.items():
        print(f"{name}: {value}")

    if any(
        summary[key] > 0
        for key in (
            "duplicate_dataset_ids",
            "duplicate_probe_results",
            "unknown_item_ids",
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
