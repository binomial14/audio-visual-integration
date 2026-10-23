"""WorldSense (Hong et al., ICLR 2026; https://huggingface.co/datasets/honglyhly/WorldSense), CC BY 4.0.

Layout: <AV_DATA_ROOT>/worldsense/raw/worldsense_qa.json and the unzipped worldsense_videos_*.zip under
worldsense/videos/ (<video_id>.mp4). Only questions on videos of at most 2 minutes are used (1,995 of 3,172).
"""
import json

from benchmarks.common import strip_letter, video_index
from paths import dataset_dir

NAME = "worldsense"
DURATIONS = ("<1min", "1-2min")


def load() -> list[dict]:
    root = dataset_dir(NAME)
    with open(root / "raw" / "worldsense_qa.json") as f:
        qa = json.load(f)
    videos = video_index(root / "videos")
    items = []
    for vid, v in qa.items():
        if v["duration"] not in DURATIONS:
            continue
        for key, t in v.items():
            if key.startswith("task"):
                items.append({"id": f"{vid}/{key}", "video_id": vid, "video": videos.get(vid), "type": t["task_type"],
                              "duration": v["duration"], "question": t["question"],
                              "choices": [strip_letter(c) for c in t["candidates"]],
                              "answer": "ABCD".index(t["answer"].strip()[0])})
    return items
