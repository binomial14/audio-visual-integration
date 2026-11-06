# CSCI-GA 2271 Computer Vision

## Working together

**Branches.** Everyone develops on their own branch (`<initials>/<topic>`, e.g. `lw/vggsound-loader`). `main` holds the shared stuff, data manifests, loaders, pipeline, evaluation code.

```bash
git checkout main && git pull
git checkout -b lw/vggsound-loader
```

**Merging to main.** Be careful — `main` is what everyone else builds on. Pull and test against the latest `main` before merging. For anything beyond a small, self-contained change, **open a pull request instead of merging directly** so someone else can look at it first.

**Large files.** Raw video, checkpoints, and extracted features stay out of git. Commit the manifest that points to them.

**Agents.** If you use an AI coding agent here, see [AGENTS.md](AGENTS.md).

## Components

- [Synthetic video generation](synthetic_video/README.md): Unity sources, JSON contract,
  CPU Slurm pipeline, and [teammate handoff guide](synthetic_video/docs/TEAM_HANDOFF.md).
