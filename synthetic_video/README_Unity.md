# Unity five-second synthetic video pilot

For team collaboration, reproducing a bundle from a new JSON specification,
and extending the content schema, start with
[the team handoff guide](docs/TEAM_HANDOFF.md) and
[the receiving agent's task template](docs/AGENT_TASK_TEMPLATE.md).

This implementation uses the activated **Unity 2021.3.30f1** editor to generate the same ten scenes as the Blender pilot. Both engines read the shared `scenes.json`. Unity writes to `output_unity/`; the existing Blender output stays in `output/`.

Scope: a blank indoor room; procedural ball, person, and dog; move/run/speak/bark/drop actions; **ten silent videos, each 5.000 seconds, 30 fps, 150 frames, 640 × 360**. There are no captions or question/answer labels inside the videos. Speaking and barking are visible mouth/jaw animations with timing cues, ready for future audio attachment.

For the same pilot on **NYU HPC Cloud Bursting / Slurm**, see [hpc/README.md](hpc/README.md) and the [first-run checklist](hpc/TODO_CloudBursting.md). The remote path uses a compiled Linux standalone player and a Singularity/Apptainer dependency image, so the compute node does not need an Editor installation or Editor activation. The Fall 2026 course guide requires coursework to run on Cloud Bursting.

## Run

From this directory:

```sh
./run_unity.sh
./run_unity.sh --only 09_person_drop_ball
./run_unity.sh --validate-only
./run_unity.sh --verify-only
```

Open `output_unity/preview.html` in a browser. `output_unity/overview.mp4` shows all ten animations simultaneously over five seconds. The contact sheet and gallery put labels outside the individual clips.

To use another installed editor or a separate experiment directory:

```sh
./run_unity.sh --unity-editor /absolute/path/to/Unity
./run_unity.sh --output /absolute/path/to/new-output
./run_unity.sh --keep-frames
```

`UNITY_EDITOR=/absolute/path/to/Unity` is also supported. Use Unity 2021.3.30f1 for this baseline and configure its path with `UNITY_EDITOR`, `--unity-editor`, or PATH; other releases need their own compatibility check. Launch without `-nographics`, because video generation needs a graphics device. The runner selects Metal on macOS.

## Scene definitions

Edit the shared `scenes.json` and rerun. Its ten clip definitions and supported combinations match the Blender implementation:

| Object | Actions |
|---|---|
| ball | move, drop |
| person | move, run, speak |
| dog | move, run, bark |

The configuration fixes duration to five seconds. Action start times must fall on the frame grid. Actions on the same actor cannot overlap in this pilot. A dropping ball cannot also follow a scripted movement path. `source` on a drop identifies a person making the holding/releasing gesture; the ball's initial position must be placed beside their hand as in scene 09. Finger grasping is not physically simulated.

The seed is recorded, but this initial set contains fixed scenes rather than randomly sampled assets or actions. Changing only the seed does not create new scenarios.

## Open and preview the Unity project

1. In Unity Hub, add/open the `unity/` project folder.
2. Open one of the generated scenes under `Assets/GeneratedScenes/`.
3. Press **Play** to preview the five-second loop. The `FiveSecondClip` object contains the shared playback controller; disable its `loop` field to stop at the last frame.

The same controller drives batch rendering and Play mode. Native `.unity` scenes reference saved `.mat`, mesh, and physics-material assets in `Assets/GeneratedAssets/`. Keep the project and its `.meta` files together; a scene file alone is not a complete Unity project.

The editor menu **Synthetic Video → Export frames and trajectories** provides the Unity export stage. Use `run_unity.sh` for the full workflow including JSON validation, MP4 encoding, annotations, checks, and gallery generation. The menu reads the last copied `Assets/Dataset/scenes.json`; the CLI synchronizes that copy from the canonical input file before running.

## Pipeline and source files

```text
scenes.json
  -> Python validation
  -> Unity batch-mode scene construction
  -> fixed-frame animation + fixed-substep PhysX drops
  -> PNG frames + sampled transforms
  -> annotations and event estimates
  -> FFmpeg MP4 encoding
  -> verification, gallery, contact sheet, overview
```

| File | Role |
|---|---|
| `generate_unity.py` | Validate input, launch Unity, build annotations, encode and verify videos |
| `generate.py` | Shared configuration validation and video verification; no Blender import is needed to use these helpers |
| `preview.py` | Shared gallery/contact sheet/tiled video builder |
| `unity/Assets/Scripts/DatasetTypes.cs` | JSON types, trajectory types, coordinate mapping |
| `unity/Assets/Scripts/SyntheticActor.cs` | Object rigs, poses, sampled state, projected boxes |
| `unity/Assets/Scripts/SyntheticClipPlayer.cs` | Five-second fixed-frame playback and physics controller |
| `unity/Assets/Editor/PilotSceneBuilder.cs` | Procedural meshes, materials, room, camera, lights, saved assets |
| `unity/Assets/Scripts/PilotSceneFactory.cs` | Shared scene construction for Editor and standalone execution |
| `unity/Assets/Scripts/DatasetCapture.cs` | Shared frame capture and actual trajectory sampling |
| `unity/Assets/Scripts/StandaloneDatasetRunner.cs` | Standalone worker and reset/replay checks |
| `build_unity_worker.py` | Build and hash a portable Linux worker using a temporary project copy |
| `unity/Assets/Editor/DatasetBatch.cs` | Render frames, save scenes, reload and verify them |

## Outputs

```text
output_unity/
  videos/*.mp4                Ten standalone silent videos
  annotations/*.json          Requested scene, events, checks, rendering information
  trajectories/*.jsonl        Evaluated per-frame positions, native rotations, boxes, mouth/jaw state
  raw/*.json                  Unity/editor/GPU/renderer information and render timings
  thumbnails/*.png            Midpoint images
  previews/*.png              Five time samples from each clip
  scene_verification.json     Saved-scene reload and replay checks
  requested_spec.json         Input snapshot
  manifest.json               Paths, hashes, frame counts, and validation results
  verification.json           Machine-readable video and scene checks
  run_report.json             Run timing and editor path
  preview.html                Local gallery
  contact_sheet.jpg           Labeled static overview
  overview.mp4                Five-second synchronized overview
  logs/unity-render.log       Unity compilation, graphics, licensing, and export log
unity/Assets/GeneratedScenes/  Editable native Unity scenes
unity/Assets/GeneratedAssets/  Persistent generated materials, ball stripe mesh, contact material
```

Intermediate PNG frames are removed after successful encoding/verification unless `--keep-frames` is set. Rendering and encoding run locally. The `bpy` package used by the Blender implementation is not imported or required for Unity rendering.

## Coordinates and timing

- Public JSON positions and `position_m` trajectories retain the Blender pilot's **[x, y, z], +Z up, meters** convention. Unity internally uses **[x, z, y], +Y up**. Native transforms are also exported as `unity_position_m` and `unity_rotation_quaternion_xyzw`. Native rotation quaternions use Unity axes; do not interpret them as Blender Euler angles.
- Camera `orthographic_scale` retains the public horizontal view width. Unity's vertical half-height is derived as `orthographic_scale / (2 * aspect_ratio)`, keeping framing consistent across the two engines.
- Frame `i` samples time `i / fps`. Frames cover `[0, 5)`; the final frame displays until 5.000 seconds. Action intervals are half-open.
- Drops use PhysX with eight fixed substeps per video frame: **1/240 second** at 30 fps. The controller releases the ball at the configured boundary before advancing subsequent simulation time.
- Positions and rendered object boxes are sampled from actual Unity transforms. A requested drop is checked against actual downward motion and floor approach.
- A `ground_contact` timestamp is estimated when the sphere bottom is within **0.025 m** of the floor, sampled at video frame rate. This is explicitly not a solver callback or a sub-frame collision timestamp. Unity does not deliver normal contact callbacks when physics is simulated in the Editor outside Play mode: https://docs.unity3d.com/2021.3/Documentation/ScriptReference/PhysicsScene.Simulate.html

## Verification and limits

The pipeline checks exact duration, frame count, FPS, resolution, full video decoding, absence of audio, finite positions, complete projected bounds within the camera frame, movement endpoints, speaking/barking pose changes, and drop motion/floor approach. It also reloads the saved scenes and replays every frame without rendering, checking mesh/material/controller references and matching positions to within **0.002 m**, plus mouth/jaw states.

The controller reapplies native contact-offset and solver overrides when it resets, because these overrides are not retained in this editor's saved Rigidbody/Collider scene data. This was checked with the saved-scene replay test; the initial dropped-ball mismatch was resolved before accepting the final dataset.

The per-run batch verifier checks saved-scene replay; it does not automatically enter Play mode on every export. Keep any manual Play-mode verification as an external run artifact rather than treating it as an automatic pipeline guarantee.

Projected boxes include hidden geometry. They do not measure pixel occlusion or prove that the whole actor is visible. The person/dog use scripted gaits, and the holding gesture is scripted. Only the dropping ball/floor interaction is a physical simulation. Audio and phoneme synchronization are not generated.

Unity and Blender use different renderers, primitives, and physics engines. Matching JSON controls the requested experiment, not pixel equality or identical bounce times. Treat each engine's realized trajectory and contact estimates as its own record. Cross-platform bit identity is not promised.

## Dependencies and cost

For local rendering, configure an activated Unity Editor and FFmpeg, and install
Python/Pillow in a project environment:

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-unity.txt
# Install FFmpeg/FFprobe separately and activate the Unity Editor through Unity Hub.
./run_unity.sh --unity-editor /absolute/path/to/Unity
```

No Unity Perception package, Asset Store models, cloud rendering, paid API, or downloaded motion library is used. All actors are built from primitives and the included mesh/pose code. The development Editor needs an appropriate activated license. Current Personal/Industry/academic eligibility and the Terms of Service's AI-use authorization language must be checked for research deployment; successful activation is not proof of permission for a particular use. See [Unity pricing](https://unity.com/products), [academic licensing](https://unity.com/products/unity-education-grant-license), and [Terms of Service](https://unity.com/legal/terms-of-service).

Generation has no per-video service charge. Local compute, storage, and electricity are the operating resources. The editor can create normal local package/shader/license caches; its cache folders are excluded from the deliverable archive.
