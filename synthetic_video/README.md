# Synthetic video generation

Source-only Unity pipeline for controlled, silent video clips. The baseline
defines procedural ball/person/dog actors, movement and mouth/jaw animations,
and physical ball drops in a blank room. It exports video, sampled trajectories,
annotations, and replay checks from a shared JSON specification.

Start with the [team handoff guide](docs/TEAM_HANDOFF.md). Give another AI agent
the [task template](docs/AGENT_TASK_TEMPLATE.md), the source commit, and the desired
specification. The [authoring schema](docs/scenes-v1-pilot.schema.json) and
[example](docs/examples/teammate-v1.json) document the supported pilot contract.
New object/action/relation fields require implementation in the engine and
verification layers; JSON keys alone do not add capabilities.

## Local checks

```bash
python3 generate_unity.py --validate-only
python3 generate_unity.py --config docs/examples/teammate-v1.json --validate-only
python3 -m unittest discover -s hpc -p 'test_*.py' -v
```

For local rendering, install `requirements-unity.txt` and FFmpeg, then configure
`UNITY_EDITOR`/`--unity-editor` or obtain a matching compiled player. For NYU,
obtain or build the external Linux worker and runtime SIF before following
[START_HERE.md](START_HERE.md). The files in this directory are sources, not a
ready-to-run binary bundle. Artifact identities are in
[hpc/release.json](hpc/release.json); the owner must provide the download location.

Builds, images, videos, caches, and historical experiment results are excluded
from Git. Subsequent audio-visual model evaluations must follow repository-root
`AGENTS.md`: log to W&B project `av-integration`, include the required ablations,
and link documentation metrics to their runs. This contribution does not add
model evaluation results.

See [repository review](docs/REPOSITORY_REVIEW.md) for verification scope and
[dependency attribution](THIRD_PARTY.md) for external components.
