"""Where the data lives. Every path is read from the AV_DATA_ROOT environment variable, never hardcoded.

Expected layout under AV_DATA_ROOT (one folder per dataset, as downloaded):
  avhbench/raw/qa_download, avhbench/videos/...
  dailyomni/raw/qa.json, dailyomni/videos/...
  worldsense/raw/worldsense_qa.json, worldsense/videos/...
Probe outputs are written next to the data, e.g. <AV_DATA_ROOT>/dailyomni/probe.csv.
"""
import os
from pathlib import Path


def data_root() -> Path:
    root = os.environ.get("AV_DATA_ROOT")
    if not root:
        raise RuntimeError("Set AV_DATA_ROOT to the folder that holds the datasets (see src/paths.py).")
    return Path(root)


def dataset_dir(name: str) -> Path:
    return data_root() / name
