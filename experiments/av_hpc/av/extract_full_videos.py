import json
import tarfile
import shutil
import os
from pathlib import Path

WORK = Path(os.environ["AV_ROOT"])
SOURCE = Path(os.environ["AV_DATA"] + "/export")
DEST = WORK / "full/videos"

DEST.mkdir(parents=True, exist_ok=True)

with (WORK / "full/data/full_items.jsonl").open() as f:
    items = [json.loads(line) for line in f]

needed = {r["video_file"] for r in items}

print("Original questions:", len(items))
print("Required unique videos:", len(needed))

# Reuse existing pilot videos
reused = 0

for relative in sorted(needed):

    target = DEST / relative
    pilot = WORK / "videos" / relative

    if target.exists() and target.stat().st_size > 0:
        continue

    if pilot.exists() and pilot.stat().st_size > 0:
        target.parent.mkdir(parents=True, exist_ok=True)

        try:
            os.link(pilot, target)
        except OSError:
            shutil.copy2(pilot, target)

        reused += 1

print("Reused pilot videos:", reused)

remaining = {
    p for p in needed
    if not (DEST / p).exists()
    or (DEST / p).stat().st_size == 0
}

archives = sorted(
    SOURCE.glob("WorldSense_part*.tar")
) + sorted(
    SOURCE.glob("AV-SpeakerBench_part*.tar")
)

for archive in archives:

    if not remaining:
        break

    print("\nScanning:", archive.name, flush=True)

    dataset = (
        "WorldSense"
        if archive.name.startswith("WorldSense")
        else "AV-SpeakerBench"
    )

    extracted = 0

    with tarfile.open(archive, "r:") as tar:

        for member in tar:

            if not member.isfile():
                continue

            if not member.name.lower().endswith(".mp4"):
                continue

            relative = f"{dataset}/{Path(member.name).name}"

            if relative not in remaining:
                continue

            target = DEST / relative
            target.parent.mkdir(parents=True, exist_ok=True)

            source_file = tar.extractfile(member)

            if source_file is None:
                continue

            temporary = target.with_suffix(".mp4.partial")

            with source_file, temporary.open("wb") as out:
                shutil.copyfileobj(source_file, out)

            if temporary.stat().st_size != member.size:
                temporary.unlink()
                raise RuntimeError(f"Incomplete file: {relative}")

            temporary.replace(target)

            remaining.remove(relative)
            extracted += 1

    print("Extracted:", extracted, flush=True)
    print("Remaining:", len(remaining), flush=True)

missing = sorted(
    p for p in needed
    if not (DEST / p).exists()
    or (DEST / p).stat().st_size == 0
)

print("\n=== EXTRACTION COMPLETE ===")
print("Required:", len(needed))
print("Found:", len(needed) - len(missing))
print("Missing:", len(missing))

if missing:
    for p in missing:
        print("MISSING:", p)

    raise SystemExit(1)

print("All videos ready!")
