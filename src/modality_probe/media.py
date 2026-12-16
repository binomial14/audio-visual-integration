"""Frames and audio of one clip, with ffmpeg.

Copied from cv_final src/media.py as it stands in the working tree on 2026-12-16 (functions duration, frame_times,
frame_count, decode_frames, decode_audio, fit_audio, decode_timed; project code, uncommitted there at the time), so this
package does not depend on uncommitted changes. Behaviour is unchanged; checked equal on real clips (see the commit
message). Frames are scaled to 448x252 (16 x 9 patches of 28 px)."""
from __future__ import annotations

import subprocess

import numpy as np

SR = 16000
FRAME_W, FRAME_H = 448, 252


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 10.0


def frame_times(n_frames: int, dur: float, where: str = "centre") -> list[float]:
    """Times (s) of n_frames frames, one per equal interval of the clip: at the interval centres or starts ("start":
    frame j at j * dur / n_frames, the time Qwen2.5-Omni's TMRoPE gives frame j when fps = n_frames / dur)."""
    offset = {"centre": 0.5, "start": 0.0}[where]
    return [(j + offset) * dur / n_frames for j in range(n_frames)]


def frame_count(dur: float, fps: float, default: int) -> int:
    """`default` when fps is 0, else fps * dur rounded to an even number (the Qwen vision encoders merge frame pairs),
    at least 2."""
    return default if fps <= 0 else max(2, 2 * round(fps * dur / 2))


def decode_frames(path: str, n_frames: int, dur: float, where: str = "centre") -> np.ndarray:
    """(n_frames, H, W, 3) uint8. Unreadable frames repeat the previous one; no readable frame gives black frames."""
    frames = []
    for t in frame_times(n_frames, dur, where):
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
               "-an", "-vf", f"scale={FRAME_W}:{FRAME_H}:flags=bicubic", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        buf = subprocess.run(cmd, capture_output=True, timeout=120).stdout
        if len(buf) >= FRAME_W * FRAME_H * 3:
            frames.append(np.frombuffer(buf[: FRAME_W * FRAME_H * 3], np.uint8).reshape(FRAME_H, FRAME_W, 3))
        elif frames:
            frames.append(frames[-1])
    frames = frames or [np.zeros((FRAME_H, FRAME_W, 3), np.uint8)]
    frames += [frames[-1]] * (n_frames - len(frames))
    return np.stack(frames)


def decode_audio(path: str, max_audio_s: float) -> np.ndarray:
    """The first max_audio_s seconds of audio, mono float32 at SR; 1 s of silence if there is (almost) none."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SR), "-t", str(max_audio_s),
           "-f", "f32le", "-"]
    audio = np.frombuffer(subprocess.run(cmd, capture_output=True, timeout=300).stdout, np.float32).copy()
    return audio if len(audio) >= SR // 10 else np.zeros(SR, np.float32)


def fit_audio(audio: np.ndarray, dur: float) -> np.ndarray:
    """The waveform cut or zero-padded to exactly dur seconds (the span of the frames)."""
    n = int(round(dur * SR))
    return audio[:n] if len(audio) >= n else np.pad(audio, (0, n - len(audio)))


def decode_timed(path: str, n_frames: int, max_audio_s: float,
                 where: str = "centre") -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Frames, the first max_audio_s seconds of audio, the audio over exactly the clip's span, the duration and the
    frames' fps."""
    dur = duration(path)
    audio = decode_audio(path, max(max_audio_s, dur + 1.0))
    return (decode_frames(path, n_frames, dur, where), audio[: int(max_audio_s * SR)], fit_audio(audio, dur), dur,
            n_frames / dur)
