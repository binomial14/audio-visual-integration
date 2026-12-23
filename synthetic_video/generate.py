#!/usr/bin/env python3
"""Validate JSON, render each scene with Blender, encode, and verify the videos."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SUPPORTED = {"ball": {"move", "drop"}, "person": {"move", "run", "speak"},
             "dog": {"move", "run", "bark"}}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate(config: dict[str, Any]) -> dict[str, Any]:
    """Reject unsupported semantics rather than quietly ignoring JSON fields."""
    def require(condition: bool, message: str) -> None:
        if not condition:
            raise ValueError(message)

    def vector(value: Any, context: str) -> None:
        require(isinstance(value, list) and len(value) == 3 and
                all(isinstance(x, (int, float)) and math.isfinite(x) for x in value),
                f"{context}: expected three finite coordinates [x, y, z]")

    require(config.get("schema_version") == 1, "schema_version must be 1")
    require(config.get("duration_s") == 5, "This pilot fixes duration_s to exactly 5")
    require(isinstance(config.get("fps"), int) and 1 <= config["fps"] <= 60,
            "fps must be an integer from 1 to 60")
    resolution = config.get("resolution")
    require(isinstance(resolution, list) and len(resolution) == 2 and
            all(isinstance(x, int) and x >= 64 and x % 2 == 0 for x in resolution),
            "resolution must contain two even integers >= 64")
    require(isinstance(config.get("seed"), int), "seed must be an integer")
    for axis in ["width", "depth", "height"]:
        require(isinstance(config.get("room", {}).get(axis), (int, float)) and
                math.isfinite(config["room"][axis]) and config["room"][axis] > 0,
                f"room.{axis} must be a positive number")
    for key in ["position", "look_at"]:
        vector(config["camera"][key], f"camera.{key}")
    require(config["camera"]["position"] != config["camera"]["look_at"],
            "camera position and look_at must differ")
    require(config["camera"]["orthographic_scale"] > 0, "camera scale must be positive")
    clips = config.get("clips")
    require(isinstance(clips, list) and bool(clips), "clips must be a nonempty list")
    ids = set()
    for clip in clips:
        cid = clip["id"]
        require(isinstance(cid, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", cid),
                "clip id must contain only letters, numbers, underscores, or hyphens")
        require(cid not in ids, f"Duplicate clip: {cid}")
        ids.add(cid)
        require(bool(clip.get("objects")), f"{cid}: objects cannot be empty")
        actors = {}
        for obj in clip["objects"]:
            require(obj["id"] not in actors, f"{cid}: duplicate object id")
            require(bool(re.fullmatch(r"[a-zA-Z0-9_-]+", obj["id"])),
                    f"{cid}: invalid object id")
            require(obj["type"] in SUPPORTED, f"{cid}: unsupported object type")
            vector(obj["position"], f"{cid}/{obj['id']}")
            require(abs(obj["position"][0]) < config["room"]["width"] / 2 - 0.8 and
                    abs(obj["position"][1]) < config["room"]["depth"] / 2 - 0.8,
                    f"{cid}: object too close to a wall")
            if obj["type"] == "ball":
                require(0.28 <= obj["position"][2] < config["room"]["height"] - 0.28,
                        f"{cid}: ball must start above the floor and below the ceiling")
            else:
                require(obj["position"][2] == 0, f"{cid}: person/dog roots must be on the floor")
            actors[obj["id"]] = obj
        intervals = {key: [] for key in actors}
        for action in clip["actions"]:
            actor = actors.get(action.get("actor"))
            require(actor is not None, f"{cid}: action references unknown actor")
            require(action["type"] in SUPPORTED[actor["type"]],
                    f"{cid}: {actor['type']} cannot {action['type']}")
            start, end = action["start_s"], action["end_s"]
            require(isinstance(start, (int, float)) and isinstance(end, (int, float))
                    and 0 <= start < end <= 5, f"{cid}: action interval must lie within [0, 5]")
            require(abs(start * config["fps"] - round(start * config["fps"])) < 1e-6,
                    f"{cid}: start_s must align to a video frame")
            require(all(end <= s or start >= e for s, e in intervals[action["actor"]]),
                    f"{cid}: overlapping actions on one actor are unsupported")
            intervals[action["actor"]].append((start, end))
            if action["type"] in {"move", "run"}:
                vector(action.get("to"), f"{cid}: to")
                require(action["to"][2] == actor["position"][2],
                        f"{cid}: move/run paths must be horizontal")
                require(abs(action["to"][0]) < config["room"]["width"] / 2 - 0.8 and
                        abs(action["to"][1]) < config["room"]["depth"] / 2 - 0.8,
                        f"{cid}: path endpoint too close to a wall")
                require(action["to"] != actor["position"], f"{cid}: movement must change position")
            if action["type"] == "drop":
                require(end == 5, f"{cid}: drop physics continues to clip end")
                require(len([a for a in clip["actions"] if a["actor"] == actor["id"]]) == 1,
                        f"{cid}: a dropping ball cannot also follow a scripted path")
                if "source" in action:
                    require(action["source"] in actors and actors[action["source"]]["type"] == "person",
                            f"{cid}: drop source must name a person")
    return config


def probe_video(path: Path) -> dict[str, Any]:
    command = ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
               "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_read_frames,duration:format=duration",
               "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True))


def verify_clip(config: dict[str, Any], clip: dict[str, Any], output: Path) -> dict[str, Any]:
    cid, expected = clip["id"], config["fps"] * 5
    video = output / "videos" / f"{cid}.mp4"
    probe = probe_video(video)
    streams = probe["streams"]
    assert len(streams) == 1 and streams[0]["codec_type"] == "video", f"{cid}: unexpected audio/streams"
    stream = streams[0]
    assert int(stream["nb_read_frames"]) == expected, f"{cid}: frame count mismatch"
    assert [stream["width"], stream["height"]] == config["resolution"]
    assert abs(float(probe["format"]["duration"]) - 5) < 0.001, f"{cid}: duration mismatch"
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    assert numerator / denominator == config["fps"]
    # Full decode catches damaged bitstreams that a header-only probe can miss.
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-i", str(video),
                    "-f", "null", "-"], check=True)
    metadata = json.loads((output / "annotations" / f"{cid}.json").read_text())
    assert metadata["requested"] == clip, f"{cid}: annotations do not match the requested scene"
    assert metadata["camera"] == config["camera"] and metadata["room"] == config["room"], f"{cid}: scene setup mismatch"
    rows = [json.loads(line) for line in (output / "trajectories" / f"{cid}.jsonl").read_text().splitlines()]
    assert len(rows) == expected
    assert all(row["frame_index"] == i and abs(row["time_s"] - i / config["fps"]) < 1e-6
               for i, row in enumerate(rows)), f"{cid}: trajectory timebase mismatch"
    checks = metadata["checks"]
    assert all(checks.values()), f"{cid}: failed scene checks: {checks}"
    return {"id": cid, "description": clip["description"], "video": f"videos/{cid}.mp4",
            "duration_s": 5.0, "frames": expected, "fps": config["fps"],
            "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
            "annotations": f"annotations/{cid}.json", "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scenes.json")
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--only", help="One clip id; default: render every clip")
    parser.add_argument("--engine", choices=["eevee", "cycles"], default="eevee")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = validate(json.loads(args.config.read_text()))
    clips = [c for c in config["clips"] if not args.only or c["id"] == args.only]
    if not clips:
        parser.error(f"Unknown clip id: {args.only}")
    if args.samples < 1:
        parser.error("samples must be positive")
    if args.validate_only:
        print(f"Valid: {len(config['clips'])} clips, 5 s each, {config['fps']} fps")
        return
    for tool in ["ffmpeg", "ffprobe"]:
        if not shutil.which(tool):
            parser.error(f"{tool} is required on PATH")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        reports = [verify_clip(config, c, output) for c in clips]
        write_json(output / "verification.json", {"passed": True, "clips": reports})
        print(f"Verified {len(reports)} five-second videos (full decode, motion, timing, and contact checks)")
        return
    write_json(output / "requested_spec.json", config)
    (output / "logs").mkdir(exist_ok=True)
    reports = []
    for clip in clips:
        cid = clip["id"]
        started = time.monotonic()
        print(f"Rendering {cid}: {clip['description']}", flush=True)
        with (output / "logs" / f"{cid}.log").open("w") as log:
            result = subprocess.run([sys.executable, str(HERE / "render_scene.py"),
                                     "--config", str(args.config.resolve()), "--clip", cid,
                                     "--output", str(output), "--engine", args.engine,
                                     "--samples", str(args.samples)], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            tail = (output / "logs" / f"{cid}.log").read_text(errors="replace")[-5000:]
            raise RuntimeError(f"Blender failed for {cid}; log:\n{tail}")
        frames = output / "frames" / cid
        video = output / "videos" / f"{cid}.mp4"
        video.parent.mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-framerate", str(config["fps"]), "-start_number", "0",
                        "-i", str(frames / "%04d.png"), "-frames:v", str(config["fps"] * 5),
                        "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
        report = verify_clip(config, clip, output)
        report["generation_seconds"] = round(time.monotonic() - started, 2)
        reports.append(report)
        if not args.keep_frames:
            shutil.rmtree(frames)
        print(f"OK {cid}: {report['frames']} frames, 5.000 s; {report['generation_seconds']} s to generate", flush=True)
    generated_times = {r["id"]: r.get("generation_seconds") for r in reports}
    reports = [verify_clip(config, c, output) for c in config["clips"]
               if (output / "videos" / f"{c['id']}.mp4").exists()]
    for report in reports:
        if report["id"] in generated_times:
            report["generation_seconds"] = generated_times[report["id"]]
    write_json(output / "manifest.json", {"schema_version": 1, "engine": "Blender",
               "renderer": args.engine, "audio": "none", "coordinate_system": "right-handed; +Z up; meters",
               "clips": reports})
    write_json(output / "verification.json", {"passed": True, "clips": reports})
    subprocess.run([sys.executable, str(HERE / "preview.py"), "--output", str(output)], check=True)
    print(f"Done: {output / 'preview.html'}", flush=True)


if __name__ == "__main__":
    main()
