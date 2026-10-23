"""Cheap signal-level audio/visual statistics for every .mp4 under a directory.

Video: frames decoded with ffmpeg at 4 fps, 64x64 grayscale.
  motion_mean / motion_max : mean / max over time of mean |frame[t+1] - frame[t]| (0-255 scale)
  n_cuts                   : consecutive-frame differences above CUT_THRESH (hard scene changes)
  frac_uniform             : fraction of frames with spatial std < UNIFORM_STD (black/blank frames)
Audio: mono 16 kHz, 100 ms frames.
  rms_db       : overall RMS level in dBFS
  frac_silent  : fraction of 100 ms frames below SILENCE_DB
Per-second (first 10 s): motion_s0..motion_s9 and rms_s0..rms_s9.

Usage: python -I src/analysis/signals.py <video_dir> <out_csv> [num_workers]
"""
import csv
import os
import subprocess
import sys
from multiprocessing import Pool

import numpy as np

FPS = 4
SIZE = 64
SR = 16000
CUT_THRESH = 40.0
UNIFORM_STD = 4.0
SILENCE_DB = -50.0
N_SEC = 10

FIELDS = (["clip_id", "ok", "error", "n_frames", "motion_mean", "motion_max", "n_cuts", "frac_uniform",
           "audio_sec", "rms_db", "frac_silent"]
          + [f"motion_s{i}" for i in range(N_SEC)] + [f"rms_s{i}" for i in range(N_SEC)])


def to_db(power: np.ndarray | float) -> np.ndarray | float:
    return 10 * np.log10(power + 1e-10)


def video_stats(path: str) -> dict:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", f"fps={FPS},scale={SIZE}:{SIZE},format=gray",
           "-f", "rawvideo", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    frames = np.frombuffer(out, np.uint8)
    frames = frames[: len(frames) // (SIZE * SIZE) * SIZE * SIZE].reshape(-1, SIZE, SIZE).astype(np.float32)
    if len(frames) < 2:
        raise RuntimeError(f"only {len(frames)} video frames decoded")
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    stats = {
        "n_frames": len(frames),
        "motion_mean": float(diffs.mean()),
        "motion_max": float(diffs.max()),
        "n_cuts": int((diffs > CUT_THRESH).sum()),
        "frac_uniform": float((frames.std(axis=(1, 2)) < UNIFORM_STD).mean()),
    }
    # diff t compares frame t and t+1; assign it to the second containing frame t+1.
    sec = (np.arange(1, len(frames)) // FPS)
    for i in range(N_SEC):
        m = diffs[sec == i]
        stats[f"motion_s{i}"] = float(m.mean()) if len(m) else None
    return stats


def audio_stats(path: str) -> dict:
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, timeout=300).stdout
    x = np.frombuffer(out, np.float32)
    if len(x) < SR // 10:
        raise RuntimeError("no audio decoded")
    hop = SR // 10
    n = len(x) // hop
    power = (x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)
    stats = {
        "audio_sec": len(x) / SR,
        "rms_db": float(to_db((x ** 2).mean())),
        "frac_silent": float((to_db(power) < SILENCE_DB).mean()),
    }
    for i in range(N_SEC):
        p = power[i * 10:(i + 1) * 10]
        stats[f"rms_s{i}"] = float(to_db(p.mean())) if len(p) >= 5 else None
    return stats


def process(path: str) -> dict:
    row = {k: None for k in FIELDS}
    row["clip_id"] = os.path.splitext(os.path.basename(path))[0]
    try:
        row.update(video_stats(path))
        row.update(audio_stats(path))
        row["ok"] = True
    except Exception as e:
        row["ok"] = False
        row["error"] = str(e)[:200]
    return row


def main() -> None:
    video_dir, out_csv = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else os.cpu_count()
    paths = sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(video_dir)
        for f in files
        if f.lower().endswith(".mp4")
    )
    print(f"processing {len(paths)} files from {video_dir} with {workers} workers", flush=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with Pool(workers) as pool, open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(process, paths, chunksize=32), 1):
            writer.writerow(row)
            if i % 10000 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
