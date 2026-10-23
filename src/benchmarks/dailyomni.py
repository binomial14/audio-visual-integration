"""Daily-Omni (Zhou et al., 2025; https://huggingface.co/datasets/liarliar/Daily-Omni), CC BY-NC-SA 4.0.

Layout: <AV_DATA_ROOT>/dailyomni/raw/qa.json and the extracted Videos.tar under dailyomni/videos/, where each clip is
Videos/<video_id>/<video_id>_video.mp4 (with audio). All 1,197 four-choice questions are used.
"""
import json

from benchmarks.common import strip_letter, video_index
from paths import dataset_dir

NAME = "dailyomni"


def load() -> list[dict]:
    root = dataset_dir(NAME)
    with open(root / "raw" / "qa.json") as f:
        qa = json.load(f)
    videos = video_index(root / "videos", suffix="_video")
    return [{"id": f"{q['video_id']}/{i}", "video_id": q["video_id"], "video": videos.get(q["video_id"]),
             "type": q["Type"], "question": q["Question"], "choices": [strip_letter(c) for c in q["Choice"]],
             "answer": "ABCD".index(q["Answer"].strip()[0])} for i, q in enumerate(qa)]
