import os
import csv
import json
import random
import re
from pathlib import Path
from collections import Counter, defaultdict

WORK = Path(os.environ["AV_ROOT"])
SOURCE = Path(
    os.environ["AV_DATA"] + "/export/kept_questions.csv"
)

OUT = WORK / "full/data"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_PER_DATASET = 300
rng = random.Random(SEED)

DATASETS = ["WorldSense", "AV-SpeakerBench"]

def normalize(s):
    return " ".join(str(s or "").lower().split())

with SOURCE.open(encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

valid = defaultdict(list)
rejected = Counter()
seen = set()

for r in rows:
    dataset = r["dataset"]

    if dataset not in DATASETS:
        continue

    question = normalize(r["question"])
    answer = r["answer"].strip().upper()

    options = [
        normalize(r[f"option_{c}"])
        for c in "ABCD"
    ]

    if not question or not r["video_file"]:
        rejected["missing_question_or_video"] += 1
        continue

    if any(not x for x in options):
        rejected["missing_option"] += 1
        continue

    if len(set(options)) != 4:
        rejected["duplicate_options"] += 1
        continue

    if answer not in "ABCD" or len(answer) != 1:
        rejected["invalid_answer"] += 1
        continue

    bad_phrases = (
        "none of the above",
        "all of the above",
        "both a and b",
        "both b and c",
        "both a and c",
        "neither a nor b"
    )

    if any(
        phrase in option
        for phrase in bad_phrases
        for option in options
    ):
        rejected["option_dependent_answer"] += 1
        continue

    key = (dataset, question)

    if key in seen:
        rejected["duplicate_question"] += 1
        continue

    seen.add(key)
    r["answer"] = answer
    valid[dataset].append(r)


def stratified_sample(items, n):
    groups = defaultdict(list)

    for r in items:
        groups[r["category"]].append(r)

    if len(items) < n:
        raise RuntimeError(
            f"Only {len(items)} valid items for {n} requested"
        )

    quota = {
        c: n * len(g) / len(items)
        for c, g in groups.items()
    }

    allocation = {
        c: int(q) for c, q in quota.items()
    }

    remaining = n - sum(allocation.values())

    order = sorted(
        groups,
        key=lambda c: (
            quota[c] - allocation[c], c
        ),
        reverse=True
    )

    for c in order[:remaining]:
        allocation[c] += 1

    selected = []

    for c in sorted(groups):
        selected.extend(
            rng.sample(groups[c], allocation[c])
        )

    rng.shuffle(selected)

    assert len(selected) == n

    return selected


selected = []

print("=== DATA VALIDATION ===")
print("Original rows:", len(rows))
print("Rejected:", dict(rejected))

for dataset in DATASETS:

    subset = stratified_sample(
        valid[dataset], N_PER_DATASET
    )

    selected.extend(subset)

    print("\nDataset:", dataset)
    print("Valid candidates:", len(valid[dataset]))
    print("Selected:", len(subset))

    print("Category distribution:")

    for category, count in Counter(
        r["category"] for r in subset
    ).most_common():
        print(f"  {category}: {count}")

output = OUT / "full_items.jsonl"

with output.open("w", encoding="utf-8") as f:
    for r in selected:
        f.write(
            json.dumps(r, ensure_ascii=False) + "\n"
        )

print("\n=== COMPLETE ===")
print("Total selected:", len(selected))
print("Unique video paths:", len(set(
    r["video_file"] for r in selected
)))
print("Saved:", output)
