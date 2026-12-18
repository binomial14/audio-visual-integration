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
  audio_files         optional: separate audio files used instead of the clip's own track (separate layout)
  frames              {"fps": f} (frames at f per second of clip) or {"n": n} (n frames spread over the clip)
  cluster             optional: items sharing a cluster are resampled together in bootstrap CIs
  group               optional: matched items scored together (summarize: a group is solved in a setting only if
                      all its items are; avbind_diverse: same video and direction over its 4 soundtracks)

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


FOURBALL_W2 = "Which ball lands at the same moment as the dog bark?"  # wording W2 (annot_reason/eval.py WORDINGS)


def fourball_w2(handoff_dataset: Path) -> list[dict]:
    """Four-ball with question wording W2 (the 2026-12-09 wording test, trials/annot_reason/eval.py --wording W2);
    same clips, options (in the dataset's order) and gold as fourball."""
    return [dict(it, bench="fourball_w2", question=FOURBALL_W2) for it in fourball(handoff_dataset)]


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


def _video_index(root: Path) -> dict[str, str]:
    videos = {}
    for p in sorted(root.rglob("*.mp4")):
        if p.stem in videos:
            raise ValueError(f"ambiguous video id {p.stem}")
        videos[p.stem] = str(p)
    return videos


def worldsense(root: Path) -> list[dict]:
    """WorldSense, all 3,172 questions on all 1,662 videos (adapted from this project's benchmarks/worldsense.py,
    without its two-minute filter); 188 questions have three options. 16 frames over the clip."""
    qa = json.loads((root / "raw" / "worldsense_qa.json").read_text())
    videos = _video_index(root / "videos")
    out = []
    for vid, video in qa.items():
        for key, q in video.items():
            if not key.startswith("task"):
                continue
            opts = [c[3:].strip() if len(c) > 2 and c[0] in "ABCDEFGH" and c[1] in ".)" else c.strip()
                    for c in q["candidates"]]
            gold = "ABCDEFGH".index(q["answer"].strip()[0])
            assert 0 <= gold < len(opts), (vid, key)
            out.append(dict(bench="worldsense", id=f"{vid}/{key}", task_type=q["task_type"],
                            question=q["question"], options=opts, gold=gold, n_fixed=0, fmt="mc",
                            style="default", media=videos.get(vid, str(root / "videos" / f"{vid}.mp4")),
                            frames={"n": 16}))
    return out


def avhbench(root: Path) -> list[dict]:
    """AVHBench (adapted from this project's benchmarks/avhbench.py): the three yes / no tasks (audio-driven video
    hallucination 1,136, video-driven audio hallucination 2,290, AV matching 1,876 = 5,302); AV captioning is not
    used. Asked as yes / no ("Answer yes or no.", one order); 16 frames over the clip."""
    tasks = {"Audio-driven Video Hallucination", "Video-driven Audio Hallucination", "AV Matching"}
    qa = json.loads((root / "raw" / "qa_download").read_text())
    videos = _video_index(root / "videos")
    out = []
    for i, q in enumerate(qa):
        if q["task"] not in tasks:
            continue
        answer = q["label"].strip().lower()
        assert answer in ("yes", "no"), (i, answer)
        vid = str(q["video_id"])
        out.append(dict(bench="avhbench", id=str(i), task_type=q["task"], question=q["text"],
                        options=[], gold=answer, n_fixed=0, fmt="yn", style="default",
                        media=videos.get(vid, str(root / "videos" / f"{vid}.mp4")), frames={"n": 16}))
    return out


def avbind_diverse(root: Path) -> list[dict]:
    """Animated audiovisual binding set (HF jl18853/av-binding-diverse-v1, <root>/raw): 576 five-second clips, two
    questions each (audio_to_visual, visual_to_audio) = 1,152 four-option MCQs over train / validation / test; tasks
    pitch, count, spatial. Gold from answer_letter. cluster = family_id (16 clips per family share questions and
    option order; summaries resample whole families). group = video_id/direction: the same video with its 4
    soundtracks, whose answers differ by construction. Frames at 10 fps (as four-ball)."""
    out = []
    for split in ("train", "validation", "test"):
        for line in (root / "raw" / "data" / split / "metadata.jsonl").read_text().splitlines():
            clip = json.loads(line)
            for q in clip["questions"]:
                gold = "ABCD".index(q["answer_letter"])
                assert q["choices"][gold] == q["answer"], clip["id"]
                out.append(dict(bench="avbind_diverse", id=f"{clip['id']}/{q['direction']}",
                                task_type=f"{clip['task']}/{q['direction']}", question=q["question"],
                                options=list(q["choices"]), gold=gold, n_fixed=0, fmt="mc", style="avbind",
                                media=str(root / "raw" / "data" / split / clip["file_name"]), frames={"fps": 10.0},
                                cluster=clip["family_id"], group=f"{clip['video_id']}/{q['direction']}",
                                split=split))
    return out


def avodyssey(root: Path) -> list[dict]:
    """AV-Odyssey Bench video tasks (Gong et al., arXiv 2412.02611; HF AV-Odyssey/AV_Odyssey_Bench), extracted by
    prep_avodyssey.py to <root>/extracted_video_tasks: task 13 meme humour (20), 16 melody-to-video (200), 21 action
    timing (200), 22 audio-video synchronisation (200). The audio is a separate file (tasks 16 and 22: four of them,
    the options name them), so av uses the separate layout; the question keeps its [video1] / [audio1] markers
    verbatim. The 22 image tasks are not used. 16 frames over the video."""
    out = []
    for line in (root / "extracted_video_tasks" / "items.jsonl").read_text().splitlines():
        r = json.loads(line)
        m = r["media"]
        audios = [m[k] for k in ("audio_1", "audio_2", "audio_3", "audio_4") if k in m]
        opts = list(r["options"])
        gold = "ABCD".index(r["answer"].strip()[0])
        assert gold < len(opts) and "video_1" in m and audios, r["question_id"]
        out.append(dict(bench="avodyssey", id=str(r["question_id"]),
                        task_type=f"{r['question_type_id']}/{r['subfield']}", question=r["question"],
                        options=opts, gold=gold, n_fixed=0, fmt="mc", style="default",
                        media=m["video_1"], audio_files=audios, frames={"n": 16}))
    return out


CONVERTERS = {"avodyssey": avodyssey, "fourball": fourball, "fourball_w2": fourball_w2, "dave": dave,
              "dailyomni": dailyomni, "worldsense": worldsense, "avhbench": avhbench, "avbind_diverse": avbind_diverse}


def probe_item(it: dict) -> dict:
    """probe_media of the item's clip; with separate audio files, the clip needs only a video stream and every
    audio file must have an audio stream."""
    if not it.get("audio_files"):
        return probe_media(it["media"])
    info = probe_media(it["media"], need_audio=False)
    for f in it["audio_files"]:
        a = probe_media(f, need_video=False)
        if not a["ok"]:
            return {"ok": False, "reason": f"audio file {Path(f).name}: {a['reason']}", "dur": info.get("dur")}
    return info


def probe_media(path: str, need_video: bool = True, need_audio: bool = True) -> dict:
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
    if need_video and "video" not in kinds:
        return {"ok": False, "reason": "no video stream", "dur": dur}
    if need_audio and "audio" not in kinds:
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
