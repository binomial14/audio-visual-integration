import json
import zipfile
import tarfile
from pathlib import Path

downloads = Path.home() / "Downloads"

epic = downloads / "EPIC_Benchmark_Jason_final.zip"
av = downloads / "AV_Benchmark_Jason_final.tar.gz"

groups = {}

def analyze(read, prefix, tasks_path):
    names = ["qwen_av", "qwen_visual", "qwen_audio"]

    tasks = {
        r["task_id"]: r
        for r in read(tasks_path)
    }

    records = {}

    for name in names:
        rows = read(prefix + name + ".jsonl")
        records[name] = {
            r["task_id"]: r for r in rows
        }

        assert len(rows) == len(records[name])
        assert set(records[name]) == set(tasks)

    for task_id, task in tasks.items():
        dataset = task["dataset"]
        qtype = task.get("subtype", task["type"])

        av_correct = records["qwen_av"][task_id]["correct"]

        for modality in ["visual", "audio"]:
            single = records[
                "qwen_" + modality
            ][task_id]["correct"]

            for kind in ["All", qtype]:
                key = (dataset, kind, modality)

                if key not in groups:
                    groups[key] = {
                        "dataset": dataset,
                        "type": kind,
                        "comparison": modality,
                        "bothCorrect": 0,
                        "avOnly": 0,
                        "singleOnly": 0,
                        "bothIncorrect": 0,
                        "unparsed": 0,
                        "total": 0
                    }

                g = groups[key]
                g["total"] += 1

                if av_correct is None or single is None:
                    g["unparsed"] += 1
                elif av_correct and single:
                    g["bothCorrect"] += 1
                elif av_correct and not single:
                    g["avOnly"] += 1
                elif single and not av_correct:
                    g["singleOnly"] += 1
                else:
                    g["bothIncorrect"] += 1

with zipfile.ZipFile(epic) as z:
    def read_zip(name):
        return [
            json.loads(line)
            for line in z.read(name).splitlines()
            if line.strip()
        ]

    analyze(
        read_zip,
        "raw_results/",
        "dataset/all_tasks.jsonl"
    )

with tarfile.open(av, "r:gz") as t:
    def read_tar(name):
        with t.extractfile(name) as f:
            return [
                json.loads(line)
                for line in f
                if line.strip()
            ]

    analyze(
        read_tar,
        "full/results/",
        "full/data/full_tasks.jsonl"
    )

for g in groups.values():
    assert g["total"] == sum(
        g[k] for k in [
            "bothCorrect", "avOnly",
            "singleOnly", "bothIncorrect",
            "unparsed"
        ]
    )

output = Path("src/data/modality-pairs.json")

output.write_text(
    json.dumps(list(groups.values()), indent=2),
    encoding="utf-8"
)

print("Saved:", output)
print("Comparison groups:", len(groups))
print("Validation passed")
