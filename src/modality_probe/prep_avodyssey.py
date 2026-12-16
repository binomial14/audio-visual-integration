"""Extract AV-Odyssey's video tasks from its parquet files (media are embedded as bytes) for the modality probe.

Tasks kept: every task whose items carry a video (question_type_id 13 meme humour, 16 melody-to-video matching,
21 action timing, 22 audio-video synchronisation); their options are text. The 22 other tasks are image-based (options
name images, or the input is a still image) and are not used. Per item, video_1 and audio_1..audio_4 are written to
<out>/<question_id>/ with an extension from the file's magic bytes, and one line per item goes to <out>/items.jsonl
(question, options, answer letter, paths). Reads only the needed columns of each parquet file.

Usage: python -I src/modality_probe/prep_avodyssey.py <AV_Odyssey_Bench dir with *.parquet> <out dir>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

VIDEO_TASKS = {13, 16, 21, 22}
META = ["question_id", "question_type_id", "data_type", "subfield", "question", "options", "answer"]
MEDIA = ["video_1", "audio_1", "audio_2", "audio_3", "audio_4"]


def ext(b: bytes) -> str:
    if b[4:8] == b"ftyp":
        return ".mp4"
    if b[:4] == b"RIFF":
        return ".wav"
    if b[:3] == b"ID3" or (len(b) > 1 and b[0] == 0xFF and b[1] & 0xE0 == 0xE0):
        return ".mp3"
    if b[:4] == b"fLaC":
        return ".flac"
    if b[:4] == b"OggS":
        return ".ogg"
    if b[:4] == b"\x1aE\xdf\xa3":
        return ".webm"
    return ".bin"


def payload(v) -> bytes | None:
    """Parquet media cells are bytes or {"bytes": ..., "path": ...} structs."""
    if v is None:
        return None
    if isinstance(v, dict):
        v = v.get("bytes")
    return bytes(v) if v else None


def main() -> None:
    import pyarrow.parquet as pq

    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    lines, n_by_task = [], {}
    for f in sorted(src.glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            ids = pf.read_row_group(g, columns=["question_type_id"]).column(0).to_pylist()
            if not any(int(t) in VIDEO_TASKS for t in ids):
                continue
            cols = [c for c in META + MEDIA if c in pf.schema_arrow.names]
            for r in pf.read_row_group(g, columns=cols).to_pylist():
                if int(r["question_type_id"]) not in VIDEO_TASKS:
                    continue
                d = out / str(r["question_id"])
                d.mkdir(exist_ok=True)
                paths = {}
                for m in MEDIA:
                    b = payload(r.get(m))
                    if b:
                        p = d / (m + ext(b))
                        p.write_bytes(b)
                        paths[m] = str(p)
                lines.append({k: r[k] for k in META} | {"media": paths, "source_file": f.name})
                n_by_task[int(r["question_type_id"])] = n_by_task.get(int(r["question_type_id"]), 0) + 1
    (out / "items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    print("items per task", dict(sorted(n_by_task.items())), "total", len(lines))


if __name__ == "__main__":
    main()
