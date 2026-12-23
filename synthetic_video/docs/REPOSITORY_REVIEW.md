# Review against repository AGENTS.md

This source contribution was reviewed for the team repository. It adds a
synthetic-video generator and its handoff contract, not an audio-visual model
evaluation or benchmark-results table.

## Scope and portability

- Work is published to the existing `synthesis` branch because the human owner
  explicitly requested that branch. Shared `main` is not modified. Review the
  branch through a PR before merging this component.
- Python function signatures have annotations. Dataset/output/player paths are
  CLI/config driven. Editor discovery uses an explicit argument, `UNITY_EDITOR`,
  or PATH rather than a particular user's installation directory.
- JSON seed is explicitly supplied by the input. The current fixed scenes do
  not sample randomized content; changing the seed alone creates no new scenario.
- Binary workers, containers, generated media, historical logs/results, and
  copied course HTML are not part of this source submission. The release
  manifest contains artifact identities and an unset download location that
  the maintainer must fill after making the artifact available.
- Dependency provenance is in [THIRD_PARTY.md](../THIRD_PARTY.md). No external
  dataset, model weight, PRoot implementation, or Unity runtime is vendored.

## Verification scope

The proposed sources were exercised with the included unit tests, configuration
validation, shell syntax checks, and a native macOS/Metal standalone-worker run
using the teammate JSON example. The worker's recorded C# source hashes matched
the included Unity sources. The render produced the requested clips, full-decode
checks, framing/action checks, trajectories, and reset/replay checks. Its contact
sheet was visually inspected. Generated videos/reports remain external artifacts.

The added editor-configuration test initially failed because macOS resolves
`/var` to `/private/var`. Its expected value was corrected to the canonical path,
preserving the equality check. No existing test or acceptance condition was
removed, skipped, or relaxed.

Reproduce source checks from `synthetic_video/`:

```bash
python3 generate_unity.py --validate-only
python3 generate_unity.py --config docs/examples/teammate-v1.json --validate-only
python3 -m unittest discover -s hpc -p 'test_*.py' -v
```

For a native render, configure your own matching player and fresh output path:

```bash
python3 generate_unity.py --config docs/examples/teammate-v1.json \
  --player "$VIDEO_PLAYER" --graphics-api metal \
  --output "$VIDEO_OUTPUT" --fresh-output
```

That command is for macOS. Linux Slurm mode selects Vulkan through the supplied
batch scripts. A macOS run does not establish native Linux/Mesa/NVIDIA execution.
No new NYU Slurm job, native Linux render, runtime-image rebuild, or model
evaluation was performed during this repository submission review. The owner
previously reported the reference v5 release works; no new remote logs were
collected to extend that report.

## Research evaluation remains separate

The test/render checks above are engineering validation, not model accuracy or
audio-visual integration findings. There are no invented scores, benchmark
measurements, or performance claims in this contribution. Future evaluation
runs must log config, per-example tables, metrics, and artifacts to W&B project
`av-integration` and implement every condition required by repository AGENTS.md.
Link documentation metrics to their originating runs. Do not add a hand-copied
results table or treat silent-video generation as evidence of audio capability.
