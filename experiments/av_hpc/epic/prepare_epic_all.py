import os
import json
import tarfile
import shutil
from pathlib import Path
from collections import Counter

ROOT = Path(os.environ["EPIC_ROOT"])
BASE = Path(os.environ["AV_ROOT"])
SOURCE = Path(os.environ["EPIC_DATA"])
EXPORT = SOURCE / "export"

DATA = ROOT / "full/data"
VIDEOS = ROOT / "full/videos"
AUTO = ROOT / "auto"

for p in [DATA, VIDEOS, AUTO, ROOT / "full/results"]:
    p.mkdir(parents=True, exist_ok=True)

def load(p):
    return [
        json.loads(x)
        for x in p.read_text().splitlines()
        if x.strip()
    ]

tasks = load(DATA / "full_tasks.jsonl")

assert len(tasks) == 703
assert all(t["type"] == "MCQ" for t in tasks)

metadata = {}
archives = sorted(EXPORT.glob("fill_in_part*.tar"))
archives += sorted(EXPORT.glob("true_false_part*.tar"))

for archive in archives:
    with tarfile.open(archive, "r:") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith("/filter/items.jsonl"):
                tag = Path(m.name).parts[-3]
                assert tag not in metadata

                metadata[tag] = [
                    json.loads(x)
                    for x in tar.extractfile(m)
                    if x.strip()
                ]

assert set(metadata) == {"T3A", "T3B", "T4"}

needed = set()

def asset(path):
    relative = Path(path).relative_to(SOURCE)
    assert ".." not in relative.parts
    needed.add(str(relative))
    return str(VIDEOS / relative)

for tag, count in [("T3A", 316), ("T3B", 316), ("T4", 967)]:

    rows = metadata[tag]
    assert len(rows) == count

    for item in rows:

        if tag == "T4":
            qtype = "TrueFalse"
            assert isinstance(item["meta"]["match"], bool)
            expected = str(item["meta"]["match"])
            prompt = item["question"]
            prompt += "\nAnswer with True or False only."
            prompt += " True means Yes; False means No."

        else:
            qtype = "FillIn"
            expected = item["answer"]

            assert len(expected) == 4
            assert sorted(expected) == [1, 2, 3, 4]

            prompt = item["question"]

        task = {
            "item_id": item["item_id"],
            "task_id": item["item_id"] + "_" + qtype,
            "dataset": "EPIC-KITCHENS",
            "category": item["category"],
            "subtype": tag,
            "video_file": asset(item["video"]),
            "type": qtype,
            "prompt": prompt,
            "expected": expected
        }

        if tag == "T3A":
            assert len(item["audios"]) == 4
            task["audio_files"] = [
                asset(p) for p in item["audios"]
            ]

        tasks.append(task)

for task in tasks:
    task.setdefault("subtype", "T1")

assert len(tasks) == 2302
assert len({t["task_id"] for t in tasks}) == 2302

found = set()

for archive in archives:

    print("Extracting:", archive.name, flush=True)

    with tarfile.open(archive, "r:") as tar:
        for m in tar:

            name = str(Path(m.name))

            if name not in needed or not m.isfile():
                continue

            target = VIDEOS / name
            target.parent.mkdir(parents=True, exist_ok=True)

            if not target.exists() or target.stat().st_size != m.size:
                tmp = target.with_suffix(target.suffix + ".tmp")

                with tar.extractfile(m) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

                tmp.replace(target)

            found.add(name)

assert found == needed, f"Missing assets: {needed-found}"

for task in tasks:
    assert Path(task["video_file"]).is_file()

    for audio in task.get("audio_files", []):
        assert Path(audio).is_file()

target = DATA / "all_tasks.jsonl"
content = "".join(
    json.dumps(t, ensure_ascii=False) + "\n"
    for t in tasks
)

if target.exists():
    assert target.read_text() == content
else:
    target.write_text(content)

print("\n=== EPIC ALL TASKS READY ===")
print("Questions:", len(tasks))
print("Distribution:", Counter(t["subtype"] for t in tasks))
print("All assets verified:", len(found))

(ROOT / "PREPARED").write_text("2302\n")
