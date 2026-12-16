"""Benchmark items in one schema, and per-benchmark converters.

Item (dict):
  bench, id           benchmark name and item id (unique within the benchmark)
  task_type           the benchmark's own question category (summaries are split by it)
  question            verbatim question text
  options             option texts in the benchmark's order ([] for yes / no)
  gold                index into options (MC) or "yes" / "no" (yes / no)
  n_fixed             trailing options that keep their slot when orders are permuted (DAVE "none of the above")
  fmt                 "mc" or "yn"
  style               prompt style (prompts.STYLES)
  media               path of the clip (video with its audio track)
  frames              {"fps": f} (frames at f per second of clip) or {"n": n} (n frames spread over the clip)

To add a benchmark: write a function returning a list of items and add it to CONVERTERS. check_media drops items
whose clip is missing, has no video stream or no audio stream; the run logs every dropped item with its reason."""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path


def fourball(handoff_dataset: Path) -> list[dict]:
    """Unity four-ball bark binding (four-ball MCQ v3 handoff): 160 clips, 4 colour options, gold = the colour of the
    ball that lands with the bark. Frames at 10 fps as in the earlier four-ball runs (5 s clips)."""
    out = []
    for line in (handoff_dataset / "qa.jsonl").read_text().splitlines():
        it = json.loads(line)
        out.append(dict(bench="fourball", id=it["id"], task_type="bark_binding", question=it["question"],
                        options=list(it["choices"]), gold=int(it["answer_index"]), n_fixed=0, fmt="mc",
                        style="fourball", media=str(handoff_dataset / it["media"]), frames={"fps": 10.0}))
        assert out[-1]["options"][out[-1]["gold"]] == it["answer"], it["id"]
    return out


DAVE_Q = "What is the person in the video doing when {sound} is heard?"  # dataset card template (DAVE stores none)


def dave(root: Path) -> list[dict]:
    """DAVE audio-visual alignment task (EPIC + Ego4D splits, 2,426 samples): which action happens when the overlaid
    sound is heard; 5 options, the last "none of the above" kept last. Media: video_with_overlayed_audio_path (for
    none_of_the_above_no_sound samples the dataset points this at the clip without overlay). The sound name is put in
    the template as stored (e.g. "church_bells"), as in the dataset card's example."""
    out = []
    for split in ("epic", "ego4d"):
        for i, s in enumerate(json.loads((root / "raw" / f"{split}.json").read_text())):
            av = s["choice_metadata"]["audio_visual_alignment"]
            opts = list(av["choices"])
            n_fixed = 1 if opts[-1].strip().lower() == "none of the above" else 0
            out.append(dict(bench="dave", id=f"{split}/{i}", task_type=f"{split}/{s['type']}",
                            question=DAVE_Q.format(sound=s["audio_class"]), options=opts, gold=int(av["ground_truth"]),
                            n_fixed=n_fixed, fmt="mc", style="dave",
                            media=str(root / "extracted" / split / s["video_with_overlayed_audio_path"]),
                            frames={"n": 16}))
    return out


def dailyomni(root: Path) -> list[dict]:
    """Daily-Omni, all 1,197 four-option questions (loader: cv_final src/benchmarks/dailyomni.py logic, re-read here
    so the root comes from the caller). 16 frames over the clip, as the phase-3 runs."""
    qa = json.loads((root / "raw" / "qa.json").read_text())
    out = []
    for i, q in enumerate(qa):
        choices = [c[3:].strip() if len(c) > 2 and c[0] in "ABCD" and c[1] == "." else c.strip() for c in q["Choice"]]
        out.append(dict(bench="dailyomni", id=f"{q['video_id']}/{i}", task_type=q["Type"], question=q["Question"],
                        options=choices, gold="ABCD".index(q["Answer"].strip()[0]), n_fixed=0, fmt="mc",
                        style="dailyomni",
                        media=str(root / "videos" / "Videos" / q["video_id"] / f"{q['video_id']}_video.mp4"),
                        frames={"n": 16}))
    return out


CONVERTERS = {"fourball": fourball, "dave": dave, "dailyomni": dailyomni}


def probe_media(path: str) -> dict:
    """ffprobe: stream types and duration (s)."""
    if not Path(path).is_file():
        return {"ok": False, "reason": "missing file"}
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration",
                        "-of", "json", path], capture_output=True, text=True, timeout=60)
    try:
        info = json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "reason": f"ffprobe failed: {r.stderr.strip()[:200]}"}
    kinds = {s.get("codec_type") for s in info.get("streams", [])}
    dur = float(info.get("format", {}).get("duration", "nan"))
    if "video" not in kinds:
        return {"ok": False, "reason": "no video stream", "dur": dur}
    if "audio" not in kinds:
        return {"ok": False, "reason": "no audio stream", "dur": dur}
    return {"ok": True, "dur": dur}


def select(items: list[dict], ids: list[str] | None, limit: int, seed: int) -> list[dict]:
    """Items with the given ids (in that order), else `limit` items drawn with random.Random(seed) (0 = all),
    returned sorted by id so shards split them the same way on every restart."""
    if ids:
        by = {it["id"]: it for it in items}
        missing = [i for i in ids if i not in by]
        if missing:
            raise ValueError(f"unknown ids {missing[:5]}")
        return [by[i] for i in ids]
    if limit and limit < len(items):
        items = random.Random(seed).sample(items, limit)
    return sorted(items, key=lambda it: it["id"])
