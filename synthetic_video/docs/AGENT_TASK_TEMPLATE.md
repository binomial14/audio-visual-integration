# Copy this task to a teammate's AI agent

Fill in the three inputs, then give this task to an agent with access to the
source repository. A JSON file and this prompt alone do not contain the Unity
renderer implementation.

```text
Objective: create a portable synthetic-video bundle for the attached specification,
using this repository's working Unity v5 pipeline as the baseline.

Inputs:
- Source repository and commit: <REPOSITORY_URL and BASE_COMMIT>
- Specification file: <PATH_TO_JSON, or attach the file>
- Execution target: <e.g. NYU Cloud Bursting, CPU-only n2c48m24>
- Reference artifacts: <RELEASE_URL or LOCAL_PATH, including checksum>
- Required outputs: <clip count, duration, resolution, frame rate; silent video or audio plan>
- New content semantics, if any: <precise object/action/relation definitions>

Read docs/TEAM_HANDOFF.md relative to synthetic_video/ first. Inspect the actual
code and repository instructions. The existing five-second v1 spec supports
ball/person/dog and move/run/speak/bark/drop only. Unknown JSON keys do not
implement new features. Classify this request as either a v1 configuration
change or a schema/engine extension before editing.

For a compatible configuration, validate against docs/scenes-v1-pilot.schema.json
and generate.validate, stage the input as scenes.json in a clean experiment
checkout, and reuse the matching compiled Linux player and runtime SIF. The
current Slurm acceptance profile requires exactly 10 clips, 5 seconds, 30 fps,
640x360. Generate a uniquely named full bundle with hpc/package_pilot.py
--include-runtime --output <NEW_NAME>.tar.gz; do not overwrite the reference release.

For an extension, first describe the requested semantics and unsupported fields.
Define a versioned contract and update Python validation, C# data types, actor/
scene implementation, trajectory/annotation generation, acceptance checks, and
relevant tests together. Rebuild the Linux player after changing C# or Unity
assets. Rebuild the runtime image only if dependencies change. Preserve v1
compatibility or provide an explicit migration. Do not implement an extension
by weakening checks or silently dropping unsupported fields.

Keep source/specs/docs in Git. Keep compiled workers, SIF images, full bundles,
rendered datasets, Unity caches, and credentials outside normal Git history.
Use a team release or shared artifact store with checksums for binaries. Do
not publish or message anyone unless I explicitly authorize that action.

Validate a fresh extraction: worker and SIF hashes, executable permissions,
unit tests, configuration validation, and appropriate render checks. Attempt a
small native Linux render if the environment permits it. Distinguish schema,
mocked tests, dependency checks, actual rendering, and Slurm execution. If you
cannot execute a stage, leave it explicitly unverified and provide the command.
Do not copy a previous run's success metadata onto a new specification.

Return the full bundle and checksum, exact build/run commands, a source-change
summary, and truthful provenance including source commit/dirty state, spec hash,
worker hashes, runtime hash, and measured verification results. Preserve audio
as absent unless explicitly requested; speaking/barking in v1 are visual motion.

Proceed with routine implementation choices. Ask only when missing content
semantics, required assets, or access actually blocks the requested outcome.
```

For the initial collaboration exercise, use
[examples/teammate-v1.json](examples/teammate-v1.json), which keeps the known
animations and changes their IDs/descriptions. It does not add new actions.
