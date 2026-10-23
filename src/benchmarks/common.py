"""Helpers shared by the benchmark loaders."""
import os
from pathlib import Path


def strip_letter(choice: str) -> str:
    """"B. some answer" -> "some answer"."""
    return choice[3:].strip() if len(choice) > 2 and choice[0] in "ABCD" and choice[1] == "." else choice.strip()


def video_index(folder: Path, suffix: str = "") -> dict[str, str]:
    """Map video id -> path for every .mp4 under folder (macOS "._" files skipped). suffix is removed from the file
    stem, e.g. "_video" for Daily-Omni's <id>_video.mp4."""
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            if f.endswith(".mp4") and not f.startswith("._"):
                out[f[:-4].removesuffix(suffix)] = os.path.join(d, f)
    return out
