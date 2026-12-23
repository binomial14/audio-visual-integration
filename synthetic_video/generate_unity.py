#!/usr/bin/env python3
"""Render the shared five-second JSON pilot with Unity, then encode and verify."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from generate import HERE, validate, verify_clip, write_json

PROJECT = HERE / "unity"


def find_editor(override: str | None = None) -> Path:
    if override:
        editor = Path(override).expanduser().resolve()
    else:
        installed = shutil.which("Unity")
        editor = Path(installed) if installed else None
    if editor is None or not editor.is_file():
        raise ValueError("Unity Editor not found. Set UNITY_EDITOR, pass --unity-editor, or add Unity to PATH.")
    return editor


def analyze(config: dict[str, Any], clip: dict[str, Any], rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, bool]]:
    events = []
    checks = {
        "all_objects_inside_camera_frame": all(obj["bounds_inside_frame"] for row in rows for obj in row["objects"]),
        "all_samples_finite": all(math.isfinite(v) for row in rows for obj in row["objects"] for v in obj["position_m"]),
    }
    fps = config["fps"]
    for i, action in enumerate(clip["actions"]):
        track = [(r["time_s"], next(o for o in r["objects"] if o["id"] == action["actor"])) for r in rows]
        # C# time_s is a double from integer frame indices; action intervals use the same grid.
        active = [(t, obj) for t, obj in track if action["start_s"] - 1e-8 <= t < action["end_s"] - 1e-8]
        event = {"id": f"action_{i}", "actor": action["actor"], "action": action["type"],
                 "scheduled_interval_s": [action["start_s"], action["end_s"]],
                 "sampled_active_interval_s": [active[0][0], round(active[-1][0] + 1 / fps, 6)],
                 "timing_resolution_s": 1 / fps, "audio_present": False,
                 "provenance": "scripted pose sampled from Unity scene transforms"}
        if action["type"] in {"move", "run"}:
            endpoint = track[-1][1]["position_m"]
            checks[f"action_{i}_reached_endpoint"] = math.dist(endpoint, action["to"]) < .03
            distances = [math.dist(a[1]["position_m"], b[1]["position_m"]) for a, b in zip(active, active[1:])]
            event["mean_sampled_speed_m_s"] = round(sum(distances) * fps / max(1, len(distances)), 6)
        elif action["type"] == "speak":
            heights = [obj["mouth_height_m"] for _, obj in active]
            checks[f"action_{i}_mouth_animated"] = max(heights) - min(heights) > .03
            moving = [t for t, obj in active if obj["mouth_height_m"] > .035]
            event["measured_mouth_motion_interval_s"] = [moving[0], round(moving[-1] + 1 / fps, 6)] if moving else None
            event["semantics"] = "visible mouth/gesture animation only; no spoken content or phoneme alignment"
        elif action["type"] == "bark":
            offsets = [obj["jaw_offset_m"] for _, obj in active]
            checks[f"action_{i}_jaw_animated"] = max(offsets) > .07
            moving = [t for t, obj in active if obj["jaw_offset_m"] > .01]
            event["measured_jaw_motion_interval_s"] = [moving[0], round(moving[-1] + 1 / fps, 6)] if moving else None
            event["semantics"] = "visible jaw/head animation only; no audible bark"
        else:
            heights = [obj["position_m"][2] for _, obj in active]
            checks[f"action_{i}_ball_fell"] = max(heights) - min(heights) > .3
            checks[f"action_{i}_no_floor_penetration"] = min(heights) >= .28 - .025
            contacts = [(t, obj) for t, obj in active if obj["position_m"][2] - .28 <= .025]
            checks[f"action_{i}_ground_contact_detected"] = bool(contacts)
            event["provenance"] = "Unity PhysX rigid-body trajectory, simulated with fixed substeps"
            event["source"] = action.get("source")
            moving = [t for t, obj in active if obj["position_m"][2] < track[0][1]["position_m"][2] - .002]
            event["first_sampled_downward_motion_s"] = moving[0] if moving else None
            if contacts:
                events.append({"id": f"contact_{i}", "type": "ground_contact", "actor": action["actor"],
                    "time_s": contacts[0][0], "timing_resolution_s": 1 / fps,
                    "detection": "evaluated sphere bottom within 0.025 m of floor; not a solver contact callback",
                    "position_m": contacts[0][1]["position_m"]})
        events.append(event)
    return events, checks


def annotate(config: dict[str, Any], clip: dict[str, Any], output: Path, build_info: dict[str, Any] | None = None) -> dict[str, Any]:
    cid = clip["id"]
    rows = [json.loads(line) for line in (output / "trajectories" / f"{cid}.jsonl").read_text().splitlines()]
    raw = json.loads((output / "raw" / f"{cid}.json").read_text())
    events, checks = analyze(config, clip, rows)
    verification_file = "replay_verification.json" if build_info else "scene_verification.json"
    reload_checks = json.loads((output / verification_file).read_text())["clips"]
    reload_check = next(check for check in reload_checks if check["id"] == cid)
    check_name = "runtime_reset_replay_verified" if build_info else "saved_scene_reload_verified"
    checks[check_name] = reload_check["passed"] and reload_check["frames"] == config["fps"] * 5
    script_sources = sorted((PROJECT / "Assets").rglob("*.cs"))
    implementation_hash = (build_info["implementation_sha256"] if build_info else
                           hashlib.sha256(b"".join(p.read_bytes() for p in script_sources)).hexdigest())
    metadata = {
        "schema_version": 1, "clip_id": cid, "description": clip["description"],
        "engine": "Unity", "unity_version": raw["unity_version"], "renderer": raw["render_pipeline"],
        "duration_s": 5, "fps": config["fps"], "frames": config["fps"] * 5, "resolution": config["resolution"],
        "coordinate_system": "public positions [x,y,z], right-handed +Z up, meters; zero yaw faces -Y",
        "unity_coordinate_mapping": "public [x,y,z] -> Unity [x,z,y]; native orientation stored as Unity XYZW quaternion",
        "frame_time_convention": "frame_index / fps; frames cover half-open interval [0, 5)",
        "seed": config["seed"], "randomization": "none; fixed scenes; seed reserved for future sampling",
        "camera": config["camera"], "room": config["room"], "requested": clip,
        "audio": {"present": False, "cues": [e for e in events if e.get("action") in {"speak", "bark"}]},
        "events": events, "checks": checks, "render_info": raw,
        "implementation_sha256": implementation_hash,
        "limitations": [
            "Stylized procedural meshes and scripted character gaits; no motion capture or physical agent policy.",
            "Speaking/barking are visual motions only; no audio, spoken content, or phoneme alignment.",
            "Projected boxes include hidden geometry; pixel occlusion is not measured.",
            "Floor contact is estimated from sphere height at video frame rate; not a contact callback.",
            "Unity PhysX and Blender Bullet trajectories may differ; identical pixels/physics across engines are not expected.",
            "Reproducibility is scoped to the pinned editor/platform, not bit identity across hardware.",
        ],
    }
    if build_info:
        metadata["runtime_replay_verification"] = reload_check
        metadata["build_info"] = build_info
        metadata["execution_mode"] = "standalone_player"
    else:
        metadata["saved_scene_verification"] = reload_check
        metadata["scene_asset"] = f"Assets/GeneratedScenes/{cid}.unity"
        metadata["execution_mode"] = "unity_editor"
    write_json(output / "annotations" / f"{cid}.json", metadata)
    if not all(checks.values()):
        raise RuntimeError(f"{cid}: Unity scene checks failed: {checks}")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "scenes.json")
    parser.add_argument("--output", type=Path, default=HERE / "output_unity")
    parser.add_argument("--unity-editor", default=os.environ.get("UNITY_EDITOR"))
    parser.add_argument("--player", type=Path, help="Compiled worker executable; does not launch the Editor")
    parser.add_argument("--graphics-api", choices=["auto", "metal", "vulkan"], default="auto")
    parser.add_argument("--graphics-device-index", type=int, help="Explicit Unity graphics device index, for controlled local tests")
    parser.add_argument("--require-hardware-gpu", action="store_true", help="Reject Null and known software renderers")
    parser.add_argument("--fresh-output", action="store_true", help="Reject a nonempty output directory")
    parser.add_argument("--worker-threads", type=int, default=3, help="Unity job worker threads (3 plus main thread for Slurm)")
    parser.add_argument("--only", help="Render just this clip; default: all ten")
    parser.add_argument("--keep-frames", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--timeout", type=int, default=900, help="Unity process time limit, in seconds")
    args = parser.parse_args()
    if not 1 <= args.worker_threads <= 64:
        parser.error("--worker-threads must be from 1 to 64")
    if args.graphics_device_index is not None and args.graphics_device_index < 0:
        parser.error("--graphics-device-index must be nonnegative")
    config = validate(json.loads(args.config.read_text()))
    clips = [c for c in config["clips"] if not args.only or c["id"] == args.only]
    if not clips:
        parser.error(f"Unknown clip id: {args.only}")
    if args.validate_only:
        print(f"Valid Unity input: {len(config['clips'])} scenes, 5 seconds each, {config['fps']} fps")
        return
    for tool in ["ffmpeg", "ffprobe"]:
        if not shutil.which(tool):
            parser.error(f"{tool} is required on PATH")
    output = args.output.resolve()
    if output == (HERE / "output").resolve():
        parser.error("Choose a separate output directory to preserve the Blender dataset")
    if args.verify_only:
        reports = [verify_clip(config, clip, output) for clip in clips]
        write_json(output / "verification.json", {"passed": True, "clips": reports})
        print(f"Verified {len(reports)} Unity videos")
        return
    if args.fresh_output and output.exists() and any(output.iterdir()):
        parser.error(f"Output is not empty: {output}; choose a fresh directory")
    build_info = None
    if args.player:
        executable = args.player.expanduser().resolve()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            parser.error(f"Worker is missing or not executable: {executable}")
        # Mac application binaries sit three levels below the build directory.
        build_root = executable.parents[3] if executable.parent.name == "MacOS" else executable.parent
        build_info = json.loads((build_root / "build_info.json").read_text())
        for relative, expected_hash in build_info["binary_sha256"].items():
            path = build_root / relative
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
                parser.error(f"Compiled worker hash mismatch: {path}; rebuild/retransfer the full bundle")
        editor = None
    else:
        editor = find_editor(args.unity_editor)
    started = time.monotonic()
    for directory in ["logs", "annotations", "videos"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    write_json(output / "requested_spec.json", config)
    if not args.player:
        dataset_asset = PROJECT / "Assets" / "Dataset" / "scenes.json"
        dataset_asset.parent.mkdir(parents=True, exist_ok=True)
        if dataset_asset.resolve() != args.config.resolve():
            shutil.copy2(args.config, dataset_asset)
    log_path = output / "logs" / "unity-render.log"
    command = ([str(executable), "-batchmode", "-syntheticWorker"] if args.player else
               [str(editor), "-batchmode", "-projectPath", str(PROJECT),
                "-executeMethod", "SyntheticVideo.Editor.DatasetBatch.Run"])
    command += ["-logFile", str(log_path),
               "-syntheticConfig", str(output / "requested_spec.json"), "-syntheticOutput", str(output)]
    if args.only:
        command += ["-syntheticOnly", args.only]
    graphics = args.graphics_api if args.graphics_api != "auto" else ("metal" if platform.system() == "Darwin" else "vulkan")
    command += [f"-force-{graphics}"]
    if args.graphics_device_index is not None:
        command += ["-force-device-index", str(args.graphics_device_index)]
    command += ["-job-worker-count", str(args.worker_threads)]
    print(f"Unity: {args.player or editor}\nRendering {len(clips)} clips; log: {log_path}", flush=True)
    try:
        result = subprocess.run(command, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Unity exceeded {args.timeout} seconds; see {log_path}") from None
    if result.returncode:
        if log_path.exists():
            lines = log_path.read_text(errors="replace").splitlines()
            relevant = [line for line in lines if any(s in line for s in ["Exception", "error CS", "SYNTHETIC_", "No valid Unity", "Aborting"])]
            tail = "\n".join(relevant[-25:]) or "\n".join(lines[-20:])
        else:
            tail = "No log was created"
        raise RuntimeError(f"Unity failed (exit {result.returncode}); see {log_path}\n{tail}")
    generated = {}
    for clip in clips:
        cid = clip["id"]
        raw = annotate(config, clip, output, build_info)
        if args.require_hardware_gpu:
            device = raw["graphics_device"].lower()
            if raw["graphics_api"].lower() == "null" or any(name in device for name in
                    ["llvmpipe", "lavapipe", "swiftshader", "softpipe", "software", "basic render"]):
                raise RuntimeError(f"Hardware GPU required, got {raw['graphics_device']} / {raw['graphics_api']}")
        frames = output / "frames" / cid
        expected = config["fps"] * 5
        assert all((frames / f"{i:04d}.png").is_file() for i in range(expected)), f"{cid}: missing rendered frames"
        video = output / "videos" / f"{cid}.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-framerate", str(config["fps"]), "-start_number", "0", "-i", str(frames / "%04d.png"),
                        "-frames:v", str(expected), "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                        "-threads", "4",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
        report = verify_clip(config, clip, output)
        if not args.player:
            report["scene"] = os.path.relpath(PROJECT / "Assets" / "GeneratedScenes" / f"{cid}.unity", output)
        report["render_seconds"] = round(raw["render_seconds"], 3)
        generated[cid] = report
        if not args.keep_frames:
            shutil.rmtree(frames)
        print(f"OK {cid}: {expected} frames, 5.000 s; Unity render {report['render_seconds']} s", flush=True)
    reports = []
    for clip in config["clips"]:
        cid = clip["id"]
        if cid in generated:
            reports.append(generated[cid])
        elif (output / "videos" / f"{cid}.mp4").exists():
            report = verify_clip(config, clip, output)
            if not args.player:
                report["scene"] = os.path.relpath(PROJECT / "Assets" / "GeneratedScenes" / f"{cid}.unity", output)
            reports.append(report)
    write_json(output / "manifest.json", {"schema_version": 1, "engine": "Unity", "renderer": "built-in",
               "audio": "none", "coordinate_system": "public coordinates +Z up, meters; Unity [x,z,y]",
               "clips": reports})
    write_json(output / "verification.json", {"passed": True, "clips": reports})
    subprocess.run([sys.executable, str(HERE / "preview.py"), "--output", str(output)], check=True)
    first_metadata = json.loads((output / "annotations" / f"{reports[0]['id']}.json").read_text())
    write_json(output / "run_report.json", {"clip_count": len(reports), "duration_s_each": 5,
               "fps": config["fps"], "resolution_each": config["resolution"],
               "engine": "Unity", "unity_editor": str(editor) if editor else None,
               "execution_mode": "standalone_player" if args.player else "unity_editor",
               "player": str(args.player) if args.player else None, "build_info": build_info,
               "unity_version": first_metadata["unity_version"],
               "graphics_device": first_metadata["render_info"]["graphics_device"],
               "graphics_api": first_metadata["render_info"]["graphics_api"],
               "python": sys.version.split()[0], "platform": platform.system(), "architecture": platform.machine(),
               "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
               "elapsed_seconds": round(time.monotonic() - started, 2),
               "audio": "none", "verification": "All listed clips passed full decode, timing, framing, and action checks."})
    print(f"Done: {output / 'preview.html'}", flush=True)


if __name__ == "__main__":
    main()
