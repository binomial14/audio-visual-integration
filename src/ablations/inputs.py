"""The four input conditions of the modality probe. Pure functions: they choose which media the model sees and how the
prompt describes it; the question text is the same in every condition.

  text    question and choices only, no media
  vision  frames only, audio removed
  audio   audio only, frames removed
  av      frames and audio (full input)
"""
import numpy as np

CONDITIONS = ["text", "vision", "audio", "av"]

PREFACE = {
    "text": "You cannot see or hear the video; answer from the question alone. ",
    "vision": "These are frames from the video; you cannot hear its audio. ",
    "audio": "This is the audio of the video; you cannot see it. ",
    "av": "These are frames from the video and its audio. ",
}


def media(condition: str, frames: np.ndarray, audio: np.ndarray) -> dict:
    """The media a condition keeps: {"video": frames} and / or {"audio": audio}."""
    out = {}
    if condition in ("vision", "av"):
        out["video"] = frames
    if condition in ("audio", "av"):
        out["audio"] = audio
    return out
