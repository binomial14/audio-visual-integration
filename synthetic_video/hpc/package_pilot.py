#!/usr/bin/env python3
"""Package only portable sources and, when built, the Linux worker; exclude local caches."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "synthetic-video-cloudburst-v5-offline.tar.gz")
    parser.add_argument("--source-only", action="store_true", help="Allow packaging before the Linux build is available")
    parser.add_argument("--include-runtime", action="store_true", help="Include the checked SIF and its validation record")
    args = parser.parse_args()
    if args.include_runtime and args.source_only:
        parser.error("A complete runtime bundle requires the compiled worker")
    if not args.source_only and not (ROOT / "builds/linux/build_info.json").is_file():
        parser.error("Build the Linux worker first: python3 build_unity_worker.py; or use --source-only")
    files = {ROOT / name for name in ["scenes.json", "generate.py", "generate_unity.py", "preview.py",
             "build_unity_worker.py", "requirements-unity.txt", "README.md", "README_Unity.md", "THIRD_PARTY.md", "run_unity.sh", "START_HERE.md", ".dockerignore", ".gitignore"]}
    for folder in ["docs", "specs", "hpc", "unity/Assets", "unity/Packages", "unity/ProjectSettings"]:
        files.update(p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts and "legacy_torch" not in p.parts
                     and p.name != "software-patch-files.sha256"
                     and not p.name.startswith("APPLY_"))
    if not args.source_only:
        files.update(p for p in (ROOT / "builds/linux").rglob("*") if p.is_file() and p.name != "build.log")
    if args.include_runtime:
        image = ROOT / "containers/unity-runtime.sif"
        checksum = image.with_name(image.name + ".sha256")
        record = ROOT / "containers/local-image-validation.json"
        if not all(p.is_file() for p in [image, checksum, record]):
            parser.error("The checked SIF, checksum, and local-image-validation.json are required")
        expected = checksum.read_text().split()[0]
        sha = hashlib.sha256()
        with image.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        digest = sha.hexdigest()
        validation = json.loads(record.read_text())
        if (digest != expected or validation.get("sif_sha256") != digest
                or validation.get("sif_architecture") != "amd64"
                or not validation.get("sif_extracted_rootfs_dependencies_passed")):
            parser.error("SIF checksum or dependency-validation record does not match")
        files.update([image, checksum, record])
    with tarfile.open(args.output.resolve(), "w:gz") as archive:
        for path in sorted(files):
            archive.add(path, arcname="synthetic_video/" + str(path.relative_to(ROOT)), recursive=False)
    print(f"Packaged {len(files)} files: {args.output.resolve()}")
    sha = hashlib.sha256()
    with args.output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    args.output.with_name(args.output.name + ".sha256").write_text(f"{sha.hexdigest()}  {args.output.name}\n")
    if args.source_only:
        print("SOURCE ONLY: build the Linux worker on a licensed development machine before submitting the GPU job.")
    elif not args.include_runtime:
        print("No runtime image included. For the complete upload bundle, use --include-runtime.")


if __name__ == "__main__":
    main()
