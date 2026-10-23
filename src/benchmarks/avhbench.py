"""AVHBench (Sung-Bin et al., ICLR 2025; https://github.com/kaist-ami/AVHBench). No license stated: do not redistribute.

Layout: <AV_DATA_ROOT>/avhbench/raw/qa_download (the QA json from the official Google Drive link) and the unzipped
videos under avhbench/videos/ (<video_id>.mp4). The three yes/no tasks are used; captioning is skipped.
"""
import json

from benchmarks.common import video_index
from paths import dataset_dir

NAME = "avhbench"
TASKS = ["Audio-driven Video Hallucination", "Video-driven Audio Hallucination", "AV Matching"]


def load() -> list[dict]:
    root = dataset_dir(NAME)
    with open(root / "raw" / "qa_download") as f:
        qa = json.load(f)
    videos = video_index(root / "videos")
    return [{"id": str(i), "video_id": q["video_id"], "video": videos.get(q["video_id"]), "type": q["task"],
             "question": q["text"], "label": q["label"]} for i, q in enumerate(qa) if q["task"] in TASKS]
