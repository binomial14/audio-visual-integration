# Do Omni Models Integrate What They See and Hear?

CSCI-GA 2271 Computer Vision, NYU, final project.

Do audio-visual video models actually combine what they hear with what they see? This repo holds the code for the
three parts of the report:

1. **What do AV benchmarks measure?** A modality probe asks every question of five benchmarks (DAVE, Daily-Omni,
   WorldSense, AV-Odyssey video, AVHBench) with the question only, audio only, video only, and audio + video, under
   several answer orders. It labels each question by the inputs it needs.
2. **Controlled diagnosis.** A synthetic four-ball task (four balls land, a dog barks at one landing) splits AV
   reasoning into cue recognition and reasoning over the cues.
3. **Data augmentation.** `avgen` turns existing audio and visual labels (LLP, UnAV-100, VGGSounder,
   AVA-ActiveSpeaker, Urbansas, AVSBench-MS3) into questions with step-by-step reasoning chains. `avgen_train`
   fine-tunes Qwen2.5-Omni-7B on them with LoRA and evaluates the result.

Models: Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B.

## Code

```
src/
  modality_probe/   part 1: Q / A / V / AV probe with answer permutations
  fourball/         part 2: four-ball decomposition and evaluation
  avgen/            part 3: training-data generator (see its README)
  avgen_train/      part 3: LoRA fine-tuning and evaluation
tests/              CPU unit tests
```

The other folders in `src/` are earlier exploration, summarised in [BENCHMARKS.md](BENCHMARKS.md). Each script
describes its inputs, outputs and usage in its top docstring. Data is not in the repo; set `AV_DATA_ROOT` to the
dataset folder. Run the tests with `python -m unittest discover -s tests`.

## Other branches

- [`synthesis`](https://github.com/binomial14/cv_final/tree/synthesis): Unity pipeline that renders the four-ball clips.
- [`jc/data-generation`](https://github.com/binomial14/cv_final/tree/jc/data-generation): benchmark adapters and
  filtering, plus a small-model evaluation on AV-SpeakerBench, WorldSense and EPIC-KITCHENS.
- [`jc/research-website`](https://github.com/binomial14/audio-visual-integration/tree/jc/research-website): Interactive research website. [Live Demo](https://av-research-2026.vercel.app/).

## Working together

**Branches.** Everyone develops on their own branch (`<initials>/<topic>`, e.g. `lw/vggsound-loader`). `main` holds
the shared stuff, data manifests, loaders, pipeline, evaluation code.

**Merging to main.** For anything beyond a small, self-contained change, open a pull request instead of merging
directly.

**Large files.** Raw video, checkpoints, and extracted features stay out of git.

**Agents.** If you use an AI coding agent here, see [AGENTS.md](AGENTS.md).

## Components

- [Synthetic video generation](synthetic_video/README.md): Unity sources, JSON contract,
  CPU Slurm pipeline, and [teammate handoff guide](synthetic_video/docs/TEAM_HANDOFF.md).
