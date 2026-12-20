# EPIC-KITCHENS Visual Shortcut Filtering

## Objective

Identify questions that can be consistently answered
using visual information alone.

## Method

- Model: Qwen3-VL-4B-Instruct
- Input: silent video and multiple-choice question
- Video sampling: 1 FPS, maximum 32 frames
- Three deterministic answer-option permutations per question
- Random seed: 42
- Greedy decoding
- Remove questions answered correctly in all three trials
- Flag missing or unparsed predictions for review

## Results

| Category | Original | Kept | Removed | Removal Rate |
|---|---:|---:|---:|---:|
| Before a sound | 292 | 264 | 28 | 9.59% |
| During a sound | 292 | 190 | 102 | 34.93% |
| After a sound | 292 | 249 | 43 | 14.73% |
| Total | 876 | 703 | 173 | 19.75% |

Completed inference trials: 2,628.
Pending review: 0.

The during-sound category showed the highest removal rate.
Retained questions may still be solvable without audio.

## Reproduction

Requires a CUDA-enabled GPU, PyTorch, Transformers 4.57.3,
torchvision, and qwen-vl-utils 0.0.14.

Prepare items.jsonl and the corresponding clips/ directory
under EPIC_SHORTCUT_ROOT before running.

On Linux or HPC:

    export EPIC_SHORTCUT_ROOT=/path/to/epic_shortcut
    python run_epic_qwen3vl.py

The script supports resuming completed trials.
Use the same dataset and configuration when resuming.

The original media and question-level records are excluded
from this repository. Aggregate results are provided in
filtering_summary.csv.
