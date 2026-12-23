#!/usr/bin/env python3
"""Acceptance gate for the exact ten-clip Cloud Bursting experiment."""
import json
import argparse
from pathlib import Path


def check(root: Path, software: bool = False) -> None:
    load = lambda name: json.loads((root / name).read_text())
    spec = load("requested_spec.json")
    manifest = load("manifest.json")
    verification = load("verification.json")
    replay = load("replay_verification.json")
    run = load("run_report.json")
    expected = {clip["id"] for clip in spec["clips"]}
    assert len(expected) == 10 and spec["duration_s"] == 5 and spec["fps"] == 30
    assert spec["resolution"] == [640, 360]
    assert verification["passed"] is True
    for records in [manifest["clips"], verification["clips"], replay["clips"]]:
        assert len(records) == 10 and {record["id"] for record in records} == expected
        assert all(record["frames"] == 150 for record in records)
    assert all(record["passed"] and record["max_position_error_m"] <= .002 for record in replay["clips"])
    assert run["execution_mode"] == "standalone_player" and run["clip_count"] == 10
    assert run["graphics_api"] == "Vulkan"
    device = run["graphics_device"].lower()
    if software:
        assert any(name in device for name in ("llvmpipe", "lavapipe"))
    else:
        assert "nvidia" in device
    for clip in manifest["clips"]:
        assert clip["duration_s"] == 5 and all(clip["checks"].values())
        assert (root / clip["video"]).is_file()
    marker = "CLOUDBURST_SOFTWARE_PILOT_PASSED" if software else "CLOUDBURST_PILOT_PASSED"
    backend = "CPU/Mesa/Vulkan" if software else "NVIDIA/Vulkan"
    print(f"{marker}: 10 x 5 seconds, 150 frames each, {backend}; {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("nvidia", "software"), default="nvidia")
    args = parser.parse_args()
    check(args.output.resolve(), software=args.mode == "software")
