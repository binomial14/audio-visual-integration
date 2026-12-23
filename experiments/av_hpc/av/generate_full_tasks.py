import os
import json
import random
from pathlib import Path
from collections import Counter

WORK = Path(os.environ["AV_ROOT"] + "/full")
rng = random.Random(42)

with (WORK / "data/full_items.jsonl").open() as f:
    items = [json.loads(line) for line in f]

tasks = []

for dataset in ["WorldSense", "AV-SpeakerBench"]:

    subset = [
        r for r in items
        if r["dataset"] == dataset
    ]

    assert len(subset) == 300

    positions = list("ABCD") * 75
    rng.shuffle(positions)

    true_positions = set(
        rng.sample(range(300), 150)
    )

    for i, (item, pos) in enumerate(
        zip(subset, positions)
    ):

        question = item["question"]
        gold = item[f"option_{item['answer']}"]

        wrong = [
            item[f"option_{c}"]
            for c in "ABCD"
            if c != item["answer"]
        ]

        base = {
            "item_id": item["item_id"],
            "dataset": dataset,
            "category": item["category"],
            "video_file": item["video_file"]
        }

        uid = f"{dataset}_{item['item_id']}"

        # Multiple Choice
        options = wrong.copy()
        rng.shuffle(options)
        options.insert("ABCD".index(pos), gold)

        choices = "\n".join(
            f"{c}. {v}"
            for c, v in zip("ABCD", options)
        )

        tasks.append({
            **base,
            "task_id": uid + "_mcq",
            "type": "MCQ",
            "prompt": (
                f"{question}\n{choices}\n"
                "Answer with one letter only: "
                "A, B, C or D."
            ),
            "expected": pos
        })

        # True/False
        is_true = i in true_positions

        proposed = (
            gold if is_true
            else rng.choice(wrong)
        )

        tasks.append({
            **base,
            "task_id": uid + "_tf",
            "type": "TrueFalse",
            "prompt": (
                f"Question: {question}\n"
                f"Proposed answer: {proposed}\n"
                "Is the proposed answer correct? "
                "Answer True or False only."
            ),
            "expected": (
                "True" if is_true else "False"
            )
        })

        # Short Answer
        tasks.append({
            **base,
            "task_id": uid + "_sa",
            "type": "ShortAnswer",
            "prompt": (
                f"{question}\n"
                "Answer in a short phrase only."
            ),
            "expected": gold
        })

assert len(tasks) == 1800

assert len({
    t["task_id"] for t in tasks
}) == len(tasks)

output = WORK / "data/full_tasks.jsonl"

with output.open("w", encoding="utf-8") as f:
    for task in tasks:
        f.write(
            json.dumps(task, ensure_ascii=False) + "\n"
        )

print("Total tasks:", len(tasks))

for dataset in ["WorldSense", "AV-SpeakerBench"]:

    group = [
        t for t in tasks
        if t["dataset"] == dataset
    ]

    print("\nDataset:", dataset)
    print("Total:", len(group))
    print("Types:", Counter(
        t["type"] for t in group
    ))
    print("MCQ:", Counter(
        t["expected"] for t in group
        if t["type"] == "MCQ"
    ))
    print("TrueFalse:", Counter(
        t["expected"] for t in group
        if t["type"] == "TrueFalse"
    ))

print("\nSaved:", output)
