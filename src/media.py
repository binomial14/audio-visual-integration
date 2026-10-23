"""Decode a video into evenly spaced RGB frames and a mono 16 kHz waveform, with ffmpeg."""
import subprocess

import numpy as np

SR = 16000
FRAME_W, FRAME_H = 448, 252  # 16 x 9 patches of 28 px for the Qwen vision encoders


def duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 10.0


def decode_frames(path: str, n_frames: int, dur: float) -> np.ndarray:
    """n_frames frames at the centres of n_frames equal intervals of a dur-second video -> (n_frames, H, W, 3) uint8.
    Unreadable frames repeat the previous one; a video with no readable frame gives black frames."""
    frames = []
    for j in range(n_frames):
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{(j + 0.5) * dur / n_frames:.3f}", "-i", path, "-frames:v", "1",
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


def decode(path: str, n_frames: int, max_audio_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Frames and audio of one video (decode_frames + decode_audio)."""
    return decode_frames(path, n_frames, duration(path)), decode_audio(path, max_audio_s)
