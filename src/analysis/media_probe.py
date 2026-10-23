"""Run ffprobe on every .mp4 under a directory and write one CSV row per file.

Usage: python -I src/analysis/media_probe.py <video_dir> <out_csv> [num_workers]
"""
import csv
import json
import os
import subprocess
import sys
from multiprocessing import Pool

FIELDS = [
    "clip_id", "path", "size_bytes", "ok", "error", "container_duration",
    "has_video", "v_codec", "width", "height", "fps", "v_duration",
    "has_audio", "a_codec", "sample_rate", "channels", "a_duration",
]


def parse_rate(rate: str) -> float:
    if not rate or rate == "0/0":
        return None
    num, den = rate.split("/")
    return float(num) / float(den) if float(den) else None


def probe(path: str) -> dict:
    row = {k: None for k in FIELDS}
    row["clip_id"] = os.path.splitext(os.path.basename(path))[0]
    row["path"] = path
    row["size_bytes"] = os.path.getsize(path)
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        row.update(ok=False, error="timeout", has_video=False, has_audio=False)
        return row
    if res.returncode != 0 or not res.stdout.strip():
        row.update(ok=False, error=res.stderr.strip()[:200] or "ffprobe failed", has_video=False, has_audio=False)
        return row

    info = json.loads(res.stdout)
    fmt = info.get("format", {})
    row["container_duration"] = float(fmt["duration"]) if "duration" in fmt else None
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)

    row["has_video"] = v is not None
    if v:
        row["v_codec"] = v.get("codec_name")
        row["width"] = v.get("width")
        row["height"] = v.get("height")
        row["fps"] = parse_rate(v.get("avg_frame_rate")) or parse_rate(v.get("r_frame_rate"))
        row["v_duration"] = float(v["duration"]) if "duration" in v else None
    row["has_audio"] = a is not None
    if a:
        row["a_codec"] = a.get("codec_name")
        row["sample_rate"] = int(a["sample_rate"]) if "sample_rate" in a else None
        row["channels"] = a.get("channels")
        row["a_duration"] = float(a["duration"]) if "duration" in a else None
    row["ok"] = True
    row["error"] = res.stderr.strip()[:200] or None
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
    print(f"probing {len(paths)} files from {video_dir} with {workers} workers", flush=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with Pool(workers) as pool, open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(pool.imap_unordered(probe, paths, chunksize=64), 1):
            writer.writerow(row)
            if i % 5000 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    print(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
