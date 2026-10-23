# AGENTS.md

For AI coding agents (Claude Code, Cursor, Copilot) working in this repo. Humans: see [README.md](README.md).

Research project on audio–visual integration failures in video models. It's coursework, and the benchmark will be released publicly.

## Don't push unverified or dirty code

- **Verified means you ran it.** Not "should work," not "types check." If you couldn't run it (no GPU, dataset missing), say so explicitly in the PR and to the user.
- **Never claim a test passed that you didn't see pass.** Report failures with the output. Don't skip, delete, or loosen a failing test to get a push through.
- **Review the diff before committing.** No `git add -A` without looking. Nothing unrelated, no debug prints, no commented-out blocks, no scratch paths.
- **No bypasses.** No `--no-verify`, no force-push to `main`, no disabling CI. Force-pushing your own branch is fine.
- **Never commit credentials** (API keys, `.env`, HF tokens). If one is committed, say so immediately — rewriting history doesn't un-leak a key.
- **Don't commit or push unless asked.** Making a change and publishing it are separate acts.

## Attribution and licensing

Copied work that isn't attributed is plagiarism, whether a person or a model did the copying.

- **Attribute code you didn't write**, inline: `# Adapted from https://github.com/x/y (MIT License)`.
- **Check the license before copying.** GPL/AGPL imposes obligations; no license means no permission; some weights and datasets are research-only. Unclear or copyleft → ask first.
- **Keep third-party LICENSE files** when vendoring. Don't strip copyright headers.
- **Flag recitation.** If you write a known implementation from memory rather than from a source in front of you, say so — don't present recalled code as original.
- **Datasets have terms.** Check redistribution rights before adding a source; record the license in its manifest. Generated clips inherit the source's license.
- **Prose too.** README, docs, and report text must be written for this project. Cite prior work in our own words — don't paste from related-work sections.

## Never fabricate results

- No placeholder numbers in tables or docs, not even as examples. `TBD` is always correct; an invented number can survive into a paper.
- Report crashes, OOMs, and suspiciously high accuracy plainly. A suspiciously high score is usually a leak, not a finding.

## Code

- Research code, not product code. Concrete and readable beats abstractions for use cases we don't have. No config systems or base classes until three real cases exist.
- Type hints on signatures. Seeded RNG passed explicitly, never global `random`. Paths from config, never hardcoded.
- `src/models/` — one file per model, shared inference interface. `src/ablations/` — pure transforms, not model-aware.
- Large binaries (video, checkpoints, features) stay out of git; commit the manifest.
- Check the local cache before re-downloading datasets.

## Experiments and evaluation

Experiment results go to Weights & Biases (project `av-integration`), not into the repo. Each run logs:

- **config**: model revision, seed, data subset, prompt, and every preprocessing setting (frames, audio length).
- **per-example results** as a `wandb.Table` (one row per item, every condition), not just aggregates.
- **summary metrics** computed from that table, and the raw output file as an artifact.

Numbers in docs (e.g. `BENCHMARKS.md`) link to the run they came from and are never hand-transcribed. Keep API keys in `~/.netrc` or the environment, never in the repo. If a compute node has no internet, log with `WANDB_MODE=offline` and `wandb sync` from a login node.

The ablation conditions (`full`, `mute`, `single-frame`, `frame-only`, `shuffle`) are this project's core instrument:

- Report **all** conditions. A `full` number alone is meaningless.
- Verify the ablation took effect — that muted audio is actually silent. A no-op ablation gives a wrong conclusion that looks reasonable.
- Keep the prompt identical across conditions; only the media changes.

## Branches and PRs

Everyone works on `<initials>/<topic>` branches. `main` holds shared code. Stay on the branch you're on — if that's `main`, ask before committing rather than creating a branch yourself.

Anything beyond a small self-contained change goes through a PR, not a direct merge to `main`.

Before opening one:

1. Ran end-to-end on a small subset.
2. New eval paths checked against a known answer.
3. Diff reviewed; third-party code attributed.
4. PR says what changed, what it was verified against, and **what wasn't**.

## When unsure

Ask about research decisions (which datasets, what counts as a failure case, whether a license permits reuse). Just decide implementation details and note the choice in the PR.

"I wrote this but couldn't run it without the VGGSound download" is a useful report. "Done!" over untested code is not.
