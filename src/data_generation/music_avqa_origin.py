
import json
from pathlib import Path


def load_video_origins(data_root: Path) -> dict[str, str]:
    origin_map = {}

    for split in ("train", "val", "test"):
        for origin in ("real", "fake"):
            path = (
                data_root
                / "json"
                / f"avqa-{split}_{origin}.json"
            )

            with path.open("r", encoding="utf-8") as f:
                items = json.load(f)

            for item in items:
                video_id = str(item["video_id"])

                if video_id in origin_map:
                    if origin_map[video_id] != origin:
                        raise ValueError(
                            f"Conflicting video origin: {video_id}"
                        )

                origin_map[video_id] = origin

    return origin_map
