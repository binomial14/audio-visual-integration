# Team handoff: specification → Unity video bundle

Updated 2026-11-05. Read paths and commands below relative to `synthetic_video/`
unless a step explicitly says repository root.

This is the reproduction and extension guide for the working v5 pilot. The
project owner reported on 2026-11-05 that v5 works. That is a user-reported
result; this guide does not include new remote logs or a measured NYU runtime.
The October build/validation records describe their original checks and remain
historical evidence in the owner-held binary release, outside this Git source
contribution. See [repository review](REPOSITORY_REVIEW.md).

Give a teammate's AI agent **this guide, the source repository/commit, and the
requested JSON/specification**. Supply matching build artifacts, or a development
machine able to build them. A JSON file and a prose objective alone do not
contain the renderer's implementation. A copyable task is in
[AGENT_TASK_TEMPLATE.md](AGENT_TASK_TEMPLATE.md).

## 1. What the pipeline actually does

```text
versioned JSON specification
  → Python validation
  → compiled Linux Unity player constructs procedural actors and room
  → fixed-frame animation / PhysX drops
  → PNG frames + sampled object trajectories + replay checks
  → Python annotations + FFmpeg silent H.264 MP4s
  → video/action/backend validation + HTML preview
  → outputs saved on persistent scratch
```

Unity is a local executable, not a hosted generation API. The worker reads JSON
at runtime; the example scenes are not permanently baked into the binary.

There are three different artifacts:

| Artifact | Contents | When it changes |
|---|---|---|
| Source repository | Python, C#, Unity project settings/assets, schemas, specs, docs | Normal collaboration |
| Linux worker | `builds/linux/` including `SyntheticVideo.x86_64`, `UnityPlayer.so`, data, and `build_info.json` | C#/Unity assets/settings change |
| Dependency runtime | `containers/unity-runtime.sif`, checksum, validation record | OS/Python/FFmpeg/Vulkan dependencies change |

The full upload bundle combines source, the worker, and the SIF. It does not
need Unity Hub or an Editor installation/activation on the compute node. Building
a new player does require a suitable activated Editor on the build machine.

## 2. Put source in Git; distribute binaries as release artifacts

Do not commit the full 252 MB upload archive or the SIF to normal Git history.
GitHub blocks regular Git files larger than 100 MiB and recommends release
assets for distributing binaries. See [GitHub's large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
Use a private team release/shared artifact store if the project is private.

Recommended repository structure:

```text
.gitignore                         optional repository-wide rules
synthetic_video/
  .gitignore                       portable project exclusions
  scenes.json                      canonical config embedded in a bundle
  generate.py, generate_unity.py, preview.py
  build_unity_worker.py, run_unity.sh, requirements-unity.txt
  .dockerignore
  docs/                            this guide, agent prompt, schema, example
  specs/                           team-authored inputs, if added
  hpc/                             Slurm, image build, acceptance, packaging
  unity/Assets/                    C#, procedural assets and their .meta files
  unity/Packages/
  unity/ProjectSettings/
  builds/linux/                    artifact; ignored by Git
  containers/                      artifacts/cache; ignored by Git
```

Keep Unity `.meta` files with their assets. Preserve `.dockerignore`; it limits
what goes into the Docker build context. Exclude `Library`, `Temp`, `Logs`,
`Obj`, `UserSettings`, virtual environments, `__pycache__`, render outputs,
`scratch` runs, archives, caches, and license/credential files. The repository's
root `.gitignore` already excludes the main build/output/cache directories.
The included project-local `.gitignore` also works if you make
`synthetic_video/` the new repository root. If copying only the old parent
ignore file, adapt its paths: patterns starting with `synthetic_video/` would
otherwise no longer apply.

Use an explicit source allowlist when initially staging this workspace. There
are old archives and an extracted `unity-pilot/` directory beside the source;
do not accidentally add that entire directory tree. From the repository root:

```bash
git add synthetic_video/.gitignore \
  synthetic_video/.dockerignore \
  synthetic_video/scenes.json \
  synthetic_video/generate.py synthetic_video/generate_unity.py \
  synthetic_video/preview.py synthetic_video/build_unity_worker.py \
  synthetic_video/run_unity.sh synthetic_video/requirements-unity.txt \
  synthetic_video/README_Unity.md synthetic_video/START_HERE.md \
  synthetic_video/docs synthetic_video/hpc \
  synthetic_video/unity/Assets synthetic_video/unity/Packages \
  synthetic_video/unity/ProjectSettings
git diff --cached --stat
```

Add `specs/` explicitly once it exists, and stage any repository-wide ignore
file separately. Review staged files before committing.
These commands are instructions; this handoff does not create or publish a
GitHub repository.

For a lightweight initial handoff, create a source-only archive:

```bash
python3 hpc/package_pilot.py --source-only \
  --output synthetic-video-team-source.tar.gz
```

Extracting it gives the `synthetic_video/` layout above. It deliberately cannot
run on NYU until the matching worker and SIF are obtained or built. The packager
includes `docs/` and `specs/` when those directories exist. A source-only archive
is an alternative way to share sources; Git branches/PRs remain the normal way
to co-work.

Keep these release assets outside Git: the original complete bundle plus its
SHA256 sidecar, or separately versioned worker/runtime archives with hashes.
In the repository, record the release URL, source commit, spec hash, worker
hashes, runtime hash, and actual test results. Never share an activated Editor's
license file or account credentials. Each teammate building with the Editor
uses their own eligible license; see [Unity's licensing guidance](https://unity.com/pages/license-compliance).

## 3. Classify the requested specification before implementing it

| Requested change | JSON only? | Rebuild player? | Rebuild SIF? |
|---|---|---|---|
| IDs, descriptions, valid positions/timings, supported actors/actions | Yes, within the v1 contract | No | No |
| Room/camera values within existing behavior | Yes, followed by framing verification | No | No |
| Different clip count/fps/resolution | Not in the current Slurm acceptance profile; audit Python/C#/preview/checks | Only if Unity code/assets change | Usually no |
| Different duration | No; five seconds is hardcoded in multiple places | Yes | Usually no |
| New actor type, asset/material fields, action, relation, path controller | No; implement semantics first | Yes when Unity consumes it | Only for new dependencies |
| New Python annotation logic only | Python change | No, unless engine measurements also change | Only for new libraries |
| Audio attachment/alignment | Separate new stage and contract | Only if engine behavior changes | If tools/libraries change |

Do not add arbitrary keys and assume Unity understands them. `DatasetTypes.cs`
has a fixed field list, Unity's JSON serializer uses structured serializable
classes, and the existing Python validator does not exhaustively reject every
unknown key. The new strict authoring schema rejects unknown keys, but it is
**not automatically invoked by the existing runner**. Run it explicitly during
specification preparation. See [Unity JSON serialization](https://docs.unity3d.com/2021.3/Documentation/Manual/JSONSerialization.html).

For the smallest collaboration exercise, first pass an alternative v1 JSON
through the existing pipeline. Extend the contract/engine after that baseline
works for the teammate.

## 4. Current JSON contract: v1 pilot

Machine-readable authoring schema:
[scenes-v1-pilot.schema.json](scenes-v1-pilot.schema.json).
Complete ten-clip example:
[examples/teammate-v1.json](examples/teammate-v1.json).
Canonical original: [../scenes.json](../scenes.json).

This schema targets the **v5 Slurm pilot profile**: exactly 10 clips, 5 seconds,
30 fps, 640×360. The lower-level Python validator allows other nonempty clip
counts, fps 1–60, and even image dimensions ≥64. Passing that validator alone
does not make those alternatives pass `hpc/check_pilot.py`.

| Field | Type / meaning |
|---|---|
| `schema_version` | Integer `1`; this is the data format version, separate from bundle version `5` |
| `seed` | C# 32-bit integer; recorded, but changing it alone does not sample new scenes |
| `duration_s` | `5` |
| `fps` | `30` for the Slurm profile |
| `resolution` | `[640, 360]`, width then height |
| `room` | Positive numeric `width`, `depth`, `height`, in meters |
| `camera` | `position`, `look_at`: three-number vectors; `orthographic_scale`: positive scalar |
| `clips` | Ten clip objects, with unique filesystem-safe IDs |
| `clip.id` | Letters, digits, `_`, `-`; used in filenames |
| `clip.description` | Human-readable string; does not control behavior |
| `clip.objects` | Nonempty list of `{id, type, position}` |
| `clip.actions` | List of `{type, actor, start_s, end_s}` plus applicable `to` or `source` |

Public positions are `[x,y,z]` in meters with **+Z up**. Unity maps them to
`[x,z,y]`, where +Y is up. The floor is public `z=0`. In v1, camera
`orthographic_scale` is the horizontal span of the orthographic view. Unity's
vertical half-height is `orthographic_scale / (2 * aspect_ratio)`; this is not
a perspective field-of-view value.

Supported combinations:

| Object type | Supported actions |
|---|---|
| `ball` | `move`, `drop` |
| `person` | `move`, `run`, `speak` |
| `dog` | `move`, `run`, `bark` |

Object IDs are unique within a clip; the same ID can be used in another clip.
Object appearance, radius, mass/material choices, and rigs are code-defined.
`color`, `size`, `asset_id`, `rotation`, `velocity`, and `relations` are not
implemented v1 input fields.

Example **clip fragment**, not a complete input file:

```json
{
  "id": "person_releases_ball",
  "description": "A person releases a ball at 1.5 seconds.",
  "objects": [
    {"id": "p1", "type": "person", "position": [-1, 0, 0]},
    {"id": "b1", "type": "ball", "position": [-0.35, 0, 1.35]}
  ],
  "actions": [
    {"type": "drop", "actor": "b1", "source": "p1", "start_s": 1.5, "end_s": 5}
  ]
}
```

Action semantics and cross-field rules:

- `actor` must name an object in that clip; its type must permit the action.
- Times are seconds with `0 <= start_s < end_s <= 5`. Start times must lie on
  the frame grid. Align end times too when authoring; the current validator
  explicitly enforces the start grid only. Sample timestamps are `frame/fps`
  over `[0,5)`, not an extra sample at exactly 5 seconds.
- Actions on the same actor cannot overlap. Different actors can act at once.
- `move`/`run` require `to: [x,y,z]`, a different horizontal endpoint with the
  same z as the actor's initial position. Use an end time before the last
  sample when a fully reached endpoint must appear in the video.
- Keep v1 to at most one move/run segment per actor. Although validation allows
  disjoint intervals, current Python analysis compares every movement endpoint
  to the final clip pose. Multiple segments with different endpoints therefore
  need analyzer/controller work; they are not a verified path feature.
- Person/dog root z must be 0. Ball center z starts at least 0.28 and below
  `room.height - 0.28`; its radius is fixed at 0.28 m.
- Initial x/y and movement endpoints must stay strictly inside half the room
  width/depth minus 0.8 m. This is a wall margin, not proof of camera visibility.
- `drop` is a ball action and must end at 5. A dropping ball has exactly one
  action; it cannot also have a scripted path. Optional `source` must name a
  person in the same clip. It creates a release gesture, not a general grasp
  constraint; place the ball beside the hand as in the example.
- `speak` animates a person's mouth/gestures; `bark` animates a dog's jaw/head.
  Neither produces audio, words, phonemes, or verified lip synchronization.
- Very short intervals can pass structural validation but fail sampled-motion
  checks. Camera framing, endpoint, fall/contact, and visible-motion checks are
  validated during rendering, not guaranteed by a syntactically valid JSON.

## 5. Recipe A: produce a new bundle from compatible JSON

Use a clean checkout/experiment directory; do not edit a directory with a
running batch job. Commands below assume the repository retains the
`synthetic_video/` directory.

### A1. Set up the development Python environment

```bash
cd synthetic_video
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-unity.txt
# Optional authoring validator used by the next command; not a runtime dependency.
python3 -m pip install 'jsonschema==4.23.0'
```

`requirements-unity.txt` pins Pillow 12.3.0. Validation/build/packaging need
Python; local video encoding also needs FFmpeg/ffprobe. The supplied SIF already
contains the server-side dependencies. Blender is not required for this Unity path.

### A2. Choose and validate the teammate's input

```bash
mkdir -p specs
cp docs/examples/teammate-v1.json specs/team_demo.json
VIDEO_SPEC=specs/team_demo.json
python3 - "$VIDEO_SPEC" <<'PY'
import json, sys
from jsonschema import Draft202012Validator
schema = json.load(open('docs/scenes-v1-pilot.schema.json'))
Draft202012Validator.check_schema(schema)
Draft202012Validator(schema).validate(json.load(open(sys.argv[1])))
print('V1 pilot authoring schema passed')
PY
python3 generate_unity.py --config "$VIDEO_SPEC" --validate-only
```

For a real input, replace the copied example with the teammate's spec. Schema
validation handles field/types/profile rules; Python handles ID references,
actor/action compatibility, intervals and geometry. Both are required before a
new render, followed by render verification.

### A3. Obtain matching worker/runtime artifacts

If only the JSON changed, reuse the trusted v5 worker and SIF. Download the
team's matching full release and its checksum, verify them, then extract just
the binary directories into the clean source checkout. From repository root:

```bash
# Put the verified release archive in this directory first.
sha256sum -c synthetic-video-cloudburst-v5-offline.tar.gz.sha256
tar -xzf synthetic-video-cloudburst-v5-offline.tar.gz \
  synthetic_video/builds/linux synthetic_video/containers
cd synthetic_video
```

On macOS, `shasum -a 256 -c FILE.sha256` is the equivalent checksum command if
`sha256sum` is unavailable. The reference v5 archive SHA256 is
`7d86a32a34361377e3230eb6d10d7690d0b46b5870fc0e5b27c8e4dbe2e97bea`.
The reference SIF SHA256 is
`af256812b42ed270ddb13d870359fa2917e907fe6a04337e7477f0c6423a4064`.
These identify the October reference artifacts; changed releases get new hashes.

Do not extract source files from an old release over current code. If Unity
source/assets/settings changed relative to the worker, use Recipe B instead.
Changing JSON alone does not require rebuilding either binary artifact.

### A4. Stage the spec and package

The local runner supports `--config`, but the current Slurm scripts and
packager use project-root `scenes.json`. Stage the chosen input there in the
clean experiment checkout; there is no implemented Slurm `--config` switch.

```bash
cp "$VIDEO_SPEC" scenes.json
python3 generate_unity.py --validate-only
python3 -m unittest discover -s hpc -p 'test_*.py' -v
python3 hpc/package_pilot.py --include-runtime \
  --output synthetic-video-team-demo.tar.gz
```

The packager produces the archive plus `.tar.gz.sha256`, containing a top-level
`synthetic_video/` directory. It checks SIF bytes against both the checksum and
runtime validation record. Preserve all of `builds/linux/`, not only the small
executable. The runner also checks the worker binary hashes at launch.

Before a team release, update `hpc/release.json` for the new archive/config and
attach an experiment manifest with source commit/dirty state, spec SHA256,
worker and SIF hashes, backend, and actual checks. Do not copy old runtime/
render success flags onto new bytes. `package_pilot.py` does not automatically
refresh release metadata or run the full validation suite for you.

For publication, rerun packaging after updating included release metadata.
Choose a new output name; preserve the owner-confirmed v5 archive unchanged.

### A5. Validate a fresh extraction, then run on NYU

Extract into a new temporary directory and check, from that copy:

```bash
python3 generate_unity.py --validate-only
python3 -m unittest discover -s hpc -p 'test_*.py' -v
```

Check `build_info.json` binary and source hashes, SIF checksum, shell syntax,
and executable permissions. Unit tests mock scheduler/container operations;
they are not evidence that Unity rendered new video. If using a matching native
Linux environment, run the small render before publishing; otherwise mark that
stage unverified until the teammate's NYU run.

Upload the new archive and checksum to a fresh NYU scratch folder. Extract and
enter `synthetic_video/`, then:

```bash
bash hpc/submit_pilot.sh setup
```

Wait for setup `COMPLETED`, `0:0`, and `RUNTIME_READY`; then:

```bash
bash hpc/submit_pilot.sh render-cpu
```

CPU-only mode requests 4 CPUs, 8 GB, no GPU, and 30 minutes on `n2c48m24`.
For the supplied course, account is `csci_ga_2271-2026fa`. Teammates use their
own NetID/scratch paths and confirm their account/partition access. These are
course-specific settings, not defaults for every cluster. If they change, edit
the relevant `.sbatch` directives; the helper intentionally clears inherited
`SBATCH_*` settings. A CPU Jupyter terminal can submit this independent batch
job. Closing the browser does not stop an accepted `sbatch` job.

Monitor using the actual printed job ID:

```bash
squeue -j JOB_ID
sacct -j JOB_ID --format=JobID,State%40,ExitCode,Elapsed
tail -n 80 unity-cpu-JOB_ID.out
cat runs/cloudburst-JOB_ID/latest-success.txt
```

The pointer appears only after all checks pass. Success requires `COMPLETED`,
`0:0`, and `CLOUDBURST_SOFTWARE_PILOT_PASSED`, with the expected new clip IDs.
Retain the job log, output reports, and manifest as release evidence. Setup is
per transferred runtime copy, not per Jupyter reconnection.

Alternative modes remain `render` for L4 hardware Vulkan, and
`render-a100-cpu` for software Vulkan on the CPUs of an A100 node. The latter
leaves the A100 unused. It is not A100-accelerated Unity rendering. CPU-only is
the collaboration baseline. See [../START_HERE.md](../START_HERE.md).

## 6. Recipe B: rebuild the Unity worker after engine changes

Use Unity **2021.3.30f1**, matching `unity/ProjectSettings/ProjectVersion.txt`,
with **Linux Build Support (Mono)**. This is a Player build, not Dedicated
Server; video rendering needs a graphics backend. The Linux target is x86-64,
Mono, Vulkan-only. The macOS worker uses Metal.

In Unity Hub, install that version/module and activate an appropriate Editor
license on the build machine. Linux development machines can pass the explicit
Editor path; automatic discovery uses PATH, while `UNITY_EDITOR` and `--unity-editor` select an explicit installation.

```bash
# From synthetic_video/, with the real Editor path for this machine:
UNITY_EDITOR=/absolute/path/to/Unity
# Preserve an earlier build rather than overwriting it.
if [ -e builds/linux ]; then
  mv builds/linux "builds/linux.backup.$(date -u +%Y%m%dT%H%M%SZ)"
fi
python3 build_unity_worker.py --target linux \
  --unity-editor "$UNITY_EDITOR" --output builds/linux
```

The builder refuses nonempty output directories, builds a temporary project
copy, and writes source/binary hashes in `build_info.json`. The temporary
`Library` is not shipped. Read `build.log` if the build fails. Running the
Linux worker under Apple Silicon Docker emulation previously crashed in Mono;
that is not a substitute for a native Linux test. Keep QEMU-only settings out
of NYU production scripts.

Run relevant tests and a native smoke render, then continue Recipe A packaging.
A local single-clip test may use `generate_unity.py --only ...` with a compiled
player, but the full pilot acceptance gate still expects ten clips.

## 7. Runtime image: reuse it normally; rebuild only for dependency changes

Reference environment: Ubuntu 22.04 amd64; Python, Pillow 12.3.0, FFmpeg/libx264,
Xvfb/xauth, Vulkan tools/loader, Mesa software Vulkan, and Unity shared-library
dependencies. See [../hpc/Dockerfile](../hpc/Dockerfile),
[../hpc/install_runtime.sh](../hpc/install_runtime.sh), and
[../hpc/LOCAL_IMAGE.md](../hpc/LOCAL_IMAGE.md).

For source-only reproduction without the published SIF, a maintainer can
rebuild it on a development machine. Docker needs network access during the
package build; NYU setup never installs packages.

```bash
# Docker Desktop on this Mac:
bash hpc/build_local_image.sh --context desktop-linux
# On native Linux using the configured default Docker context, use instead:
# bash hpc/build_local_image.sh
```

This builds/checks `synthetic-video-runtime:pilot-amd64` and exports
`containers/unity-runtime.docker.tar` with a checksum and validation record.
It does not itself create the final SIF or complete its validation metadata.
It also overwrites `containers/local-image-validation.json`; preserve a trusted
release elsewhere before rebuilding. `ubuntu:22.04` and apt repositories are
not snapshot-pinned, so a later rebuild is not guaranteed byte-identical.

On a **native Linux development host with SingularityCE 4.5**, convert the archive
and check it. Use a new filename/output directory if one already exists:

```bash
singularity build containers/unity-runtime.sif \
  "docker-archive:$PWD/containers/unity-runtime.docker.tar"
singularity sif list containers/unity-runtime.sif
singularity exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" \
  containers/unity-runtime.sif sh hpc/check_runtime.sh
# Also check an extracted root filesystem, matching the existing record's field:
singularity build --sandbox containers/runtime-validation-rootfs \
  containers/unity-runtime.sif
singularity exec --cleanenv --bind "$PWD:$PWD" --pwd "$PWD" \
  containers/runtime-validation-rootfs sh hpc/check_runtime.sh
```

Use these on a development host, not inside the course Jupyter image. If inherited
Singularity/Apptainer bind/fakeroot variables interfere, clear them in the build
process as the existing Slurm scripts do. See [Singularity's Docker-archive
conversion](https://docs.sylabs.io/guides/4.5/user-guide/singularity_and_docker.html#containers-in-docker-archive-files).

After **both checks actually succeed** and `sif list` confirms amd64, compute
`containers/unity-runtime.sif.sha256` and update the real
`containers/local-image-validation.json` with `sif_sha256`,
`sif_architecture: "amd64"`, `sif_extracted_rootfs_dependencies_passed: true`,
and the actual validation method/time. These are required by the current
packager. Do not fill them with success values before running the checks.
The Docker-on-Mac conversion and extraction/check method is documented in
[LOCAL_IMAGE.md](../hpc/LOCAL_IMAGE.md) for hosts without native Singularity.
Build/dependency checks do not establish that Unity rendered a complete video.

Keep the image out of Git. Publish the checked SIF once for the team and reuse
it across specifications; every spec change should not trigger an image build.

## 8. How to add richer objects, actions, and relations

Treat this as a separate versioned change. Do not just write `schema_version: 2`
into JSON: current Python/C# readers only support version 1. A proposed v2 must
be implemented end-to-end, with a v1 migration/compatibility decision.

Before coding, define the semantics for each new field. For example:

| Concept | Definition required |
|---|---|
| Object type | Procedural rig or asset ID, dimensions/units, collider, mass, material, permitted actions |
| Motion path | Waypoints, interpolation, coordinate frame, facing direction, speed/acceleration, end behavior |
| Concurrent actions | Which channels can overlap (locomotion, mouth, hands), conflict/priority rules |
| Interaction | Contact/grasp/release mechanism, actor/target roles, constraints and failure criteria |
| Relation | Predicate, subject/object, distance/frame convention, time interval, tolerance, measured evidence |
| Randomization | Parameters/distributions and an actually used seeded sampler; not only a recorded seed |
| Camera | Static/moving path, optics, framing requirements, intended occlusion/off-screen behavior |
| Audio cue | Source identity, interval/sample clock, audio asset/transcript and alignment policy |

A relation like `near(A,B)` is a label/predicate; `follow(A,B)` may be a motion
controller. Decide whether a relation requests a constraint to generate, or is
computed from the generated trajectories, or both. Store requested and measured
relations separately. A description string is not ground truth. Pixel occlusion
also needs visibility/depth/segmentation measurements; current projected boxes
include hidden geometry.

Implementation map:

| Layer | Files to inspect/change |
|---|---|
| Authoring contract | New schema alongside `docs/scenes-v1-pilot.schema.json`, examples, migration |
| Python semantics | `generate.py:validate` and `SUPPORTED` |
| Unity data types/coordinate mapping | `unity/Assets/Scripts/DatasetTypes.cs` |
| Object geometry/assets/camera/room | `unity/Assets/Scripts/PilotSceneFactory.cs` |
| Poses/gaits/mouth/jaw | `unity/Assets/Scripts/SyntheticActor.cs` |
| Temporal playback and physics | `unity/Assets/Scripts/SyntheticClipPlayer.cs` |
| Frame capture/engine measurements | `unity/Assets/Scripts/DatasetCapture.cs` |
| Worker orchestration/replay | `unity/Assets/Scripts/StandaloneDatasetRunner.cs` |
| Editor path, if retained | `unity/Assets/Editor/DatasetBatch.cs`, `PilotSceneBuilder.cs` |
| Annotation/action verification | `generate_unity.py:analyze`, `annotate`, `main`; `generate.py:verify_clip` |
| Preview/gallery | `preview.py` |
| Slurm acceptance and execution | `hpc/check_pilot.py`, `run_worker.sh`, `render_in_display.sh`, batch headers |
| Build/provenance/packaging | `build_unity_worker.py`, `hpc/package_pilot.py`, release manifests |

Changing duration, fps, clip count, or resolution needs an audit of literals
such as `5`, `150`, `640`, `360`, and `10` across those layers. Replace them
with validated configuration-driven values where appropriate; do not perform
an indiscriminate text replacement. Some literals are physical constants or
animation frequencies, not dataset dimensions.

For a new action, add a positive scene that visibly demonstrates it, a scene
with another concurrent actor, a rejected invalid actor/action pair, interval
edge cases, measured behavior checks, and replay validation. For a new relation,
include both satisfying and non-satisfying scenes and test its measured predicate.
Do not declare an extension successful because the output MP4 merely exists.

Recommended scaling order: versioned schema → one new feature → small golden
set → render/annotation regression → shard the dataset. For larger batches,
make clip count acceptance configuration-driven, add per-clip progress/resume,
use independent output/config paths per Slurm task, and size CPU/GPU/time/disk
requests from measurements. The current requeue starts a fresh full attempt;
it does not resume individual completed clips. Job arrays and per-task config
selection are future changes, not current implemented features.

For future audio-visual experiments, preserve the video frame clock and stable
clip/object/action IDs. Add audio as a separately versioned stage with sample
rates, start/stop times, source identity, and actual alignment evidence. Keep
visual-only speaking/barking distinct from audible content and from semantic
speech. Audio swaps or timing perturbations should retain provenance of both
source streams. The current silent-video verifier explicitly rejects audio
streams, so adding audio also requires a separate appropriate validation profile.

## 9. Definition of done for the receiving agent

The handoff should return:

1. Source changes and an explicit classification: v1 configuration or implemented extension.
2. Versioned input spec/schema, with unsupported semantics rejected or explained.
3. A newly named full upload archive plus SHA256, and exact setup/render commands.
4. Source commit/dirty state, spec/worker/runtime hashes, asset/tool versions.
5. Evidence separated into schema/semantic validation, mocked tests, dependency
   checks, actual native rendering, and actual Slurm execution.
6. For a successful run: correct new clip IDs, full decode/timing/action/backend
   checks, replay agreement, output reports, preview inspection, and job log.
7. Explicit remaining limitations; no invented cloud run, timing, or success flags.

Preserve the owner-confirmed v5 baseline and its release bytes. New source docs
and a new spec do not require overwriting that artifact. This guide is a build
and collaboration contract, not a claim that arbitrary JSON animations are
already supported.
