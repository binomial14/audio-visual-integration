#!/usr/bin/env python3
"""Build a standalone worker and record its source/binary provenance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from generate import HERE, write_json
from generate_unity import PROJECT, find_editor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["linux", "mac"], default="linux")
    parser.add_argument("--unity-editor", default=os.environ.get("UNITY_EDITOR"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    editor = find_editor(args.unity_editor)
    if args.target == "linux" and sys.platform == "darwin":
        support = editor.parents[1] / "PlaybackEngines" / "LinuxStandaloneSupport"
        if not support.is_dir():
            parser.error("Linux Build Support (Mono) is missing. In Unity Hub > Installs > "
                         "2021.3.30f1 > Add modules, install Linux Build Support (Mono), then rerun. "
                         "Do not choose Dedicated Server. No Editor installation is required on the compute node.")
    output = (args.output or HERE / "builds" / args.target).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Build output is nonempty: {output}. Use a new --output directory.")
    output.mkdir(parents=True, exist_ok=True)
    # Build a disposable project copy, preserving the original project's editor state and settings.
    project = output / "build-project"
    project.mkdir()
    for folder in ["Assets", "Packages", "ProjectSettings"]:
        shutil.copytree(PROJECT / folder, project / folder)
    log = output / "build.log"
    binary = output / ("SyntheticVideo.x86_64" if args.target == "linux" else "SyntheticVideo.app")
    command = [str(editor), "-batchmode", "-projectPath", str(project),
               "-executeMethod", "SyntheticVideo.Editor.StandaloneBuild.Run",
               "-syntheticTarget", args.target, "-syntheticBuildOutput", str(binary), "-logFile", str(log)]
    print(f"Building {args.target} worker; log: {log}", flush=True)
    try:
        result = subprocess.run(command, timeout=900)
        if result.returncode or not binary.exists():
            raise RuntimeError(f"Unity build failed (exit {result.returncode}); see {log}\n" +
                               (log.read_text(errors="replace")[-5000:] if log.exists() else "No build log"))
        sources = sorted((project / "Assets").rglob("*.cs"))
        binaries = ([binary, output / "UnityPlayer.so", output / "SyntheticVideo_Data/Managed/Assembly-CSharp.dll"]
                    if args.target == "linux" else
                    [binary / "Contents/MacOS/SyntheticVideo", binary / "Contents/Resources/Data/Managed/Assembly-CSharp.dll"])
        hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in binaries}
        write_json(output / "build_info.json", {
            "schema_version": 1, "target": args.target,
            "unity_project_version": (PROJECT / "ProjectSettings/ProjectVersion.txt").read_text().strip(),
            "implementation_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest(),
            "source_sha256": {str(p.relative_to(project)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            "binary_sha256": hashes,
        })
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Build timed out; see {log}") from None
    finally:
        # The compiled player is self-contained; omit the temporary project and its large Library.
        shutil.rmtree(project)
    executable = binary if args.target == "linux" else binary / "Contents/MacOS/SyntheticVideo"
    executable.chmod(executable.stat().st_mode | 0o111)
    print(f"Worker ready: {executable}", flush=True)


if __name__ == "__main__":
    main()
