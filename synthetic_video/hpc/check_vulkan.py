#!/usr/bin/env python3
"""Validate the explicitly requested Vulkan backend; never infer it from CUDA."""
import argparse
from pathlib import Path
import re


def check(text: str, software: bool = False) -> None:
    devices = re.split(r"(?m)^GPU\d+:\s*$", text)[1:]
    names = [re.search(r"deviceName\s*=\s*(.+)", device) for device in devices]
    names = [match.group(1).strip() for match in names if match]
    if software:
        if len(names) != 1 or not any(name in names[0].lower() for name in ("llvmpipe", "lavapipe")):
            raise RuntimeError(f"Expected only the explicitly selected Mesa CPU Vulkan device; found {names}.")
        print(f"Software Vulkan preflight (CPU): {names[0]}")
        return
    nvidia = [name for name in names if "nvidia" in name.lower()]
    if len(nvidia) != 1:
        detail = ("No NVIDIA graphics device is available. A100 does not support this graphics backend; "
                  "use the explicit software mode or a graphics-capable GPU. Also check driver/ICD passthrough."
                  if not nvidia else
                  "CUDA_VISIBLE_DEVICES does not isolate Vulkan devices. Ask HPC support about graphics device isolation.")
        raise RuntimeError(f"Expected exactly one Slurm-isolated NVIDIA Vulkan device; found {nvidia}. {detail}")
    print(f"Vulkan preflight: {nvidia[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--mode", choices=("nvidia", "software"), default="nvidia")
    args = parser.parse_args()
    check(args.summary.read_text(), software=args.mode == "software")
