# Benchmarks

What existing audio–visual datasets and benchmarks test, what they miss, and why we are building something new. Written
to feed the related-work section. Our own measurements are evidence for the claims; each links to its W&B run
(project `av-integration`). `TBD` means not measured yet.

## The gap in one paragraph

A benchmark for audio–visual *integration* needs questions that (1) can only be answered by combining what is heard
with what is seen, (2) on natural, unedited clips, (3) with answers that are verifiably correct, and (4) about how the
two streams relate (which visible thing makes the sound, when, whether it belongs to the scene), not just what is
present. Existing benchmarks give up at least one of these. Classification and QA sets built on VGGSound are answerable
from one modality: in AVQA only 4 of 16,799 questions need both. Hallucination benchmarks ask about one modality while
the other is a distractor, so by design they need only one. The sets that do force both modalities, ours included,
create the mismatch artificially by swapping or shifting audio. Recent omni benchmarks that aim at both modalities are
still mostly solved from one input or from the question: 72% of Daily-Omni and 58% of WorldSense (clips up to 2 min),
with only 4.1% and 2.3% needing both. Where
models do have to relate the streams, they fail: Qwen2.5-Omni is at chance on sync, splices and event timing, and
follows the picture when the sound disagrees with it.

## Overview

| Benchmark | Clips | Task | Labels | Tests | Main gap | Needs both (our probe) |
|---|---|---|---|---|---|---|
| VGGSound [1] | YouTube, 10 s | 310-way classification | audio class, visual check | what makes the sound | class is usually visible; no relation or timing | n/a (classification) |
| AVE [2] | YouTube, 10 s | event class + per-second AV event mask | human | is the source seen and heard at second t | 28 classes; events mostly span the whole clip | n/a (localization) |
| AVQA [3] | VGGSound clips | 4-way MC QA | human | sound source, event, location | one modality answers almost everything | 4 / 16,799 |
| AVQA-Hard [4] | AVQA subset | 4-way MC QA | GPT-4o failure filter | hard AVQA items | many items are invalid, not hard | 1 of 1,678 passes all checks |
| AVHBench [5] | VALOR, AudioCaps | yes/no + captions | GPT-4 + human check | cross-modal hallucination | single-modality by design; fixed templates | 31 / 3,426 (+ matching) |
| Daily-Omni [6] | YouTube, 30–60 s | 4-way MC QA | LLM-written from captions, one human reviewer | event sequence, AV alignment, reasoning | filtered for text-only shortcuts, not single-modality ones; 72% solved by one input or the question | 49 / 1,197 |
| WorldSense [7] | YouTube, up to >8 min | 3–4-way MC QA | expert annotators | 26 task types across 8 domains | hard through counting, spatial and temporal detail and long clips, not integration; 58% solved by one input or the question | 45 / 1,995 (≤ 2 min) |
| MixCards [8] | synthetic soundscapes | cards per AudioSet clip | generated | sound-event description | not aligned to the source videos | n/a |

**How to read "needs both":** the question is solved with full input and not by the question alone, frames alone or
audio alone. Multiple-choice questions count as solved only when the gold answer wins in at least 3 of 4 orderings of
the choices, so our solve rates sit below the accuracies the papers report. AVQA uses seven 7B probes; AVHBench,
Daily-Omni and WorldSense use Qwen3-Omni-30B-A3B for all four inputs. A stronger single-modality model would solve more
questions, so these counts are upper bounds on how much of each benchmark needs both modalities.

## Per benchmark

### VGGSound [1]

- **What it is:** about 200k 10-second YouTube clips in 310 sound classes, chosen so the sound source is visible
  (Chen et al., ICASSP 2020). The standard pool for audio–visual pretraining and the source of AVQA's videos.
- **What it tests:** recognizing the sound class.
- **What it lacks:** the class is usually recoverable from the picture alone. Zero-shot CLIP vision beats CLAP audio
  (42.6% vs 33.0% top-1), and 102 classes are vision-dominant against 59 audio-dominant
  ([Phase B](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/ifpvbcp7)). Clips almost always show one
  source that is on screen and sounding, so there are few off-screen sounds, silent visible objects or edited
  soundtracks to reason about. In our measured-question pipeline, 1,945 sudden on-screen reactions yielded only 8 with
  an off-screen sound just before them ([avr2](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/mzh6y2tu)).
- **Data issues:** 881 clips have all-zero audio; 3.9% have a still image instead of video; 22.3% are heavily edited
  ([Phase A](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/e5fjw139)).
- **License:** CC BY 4.0 annotations; videos are YouTube content.

### AVE (Audio-Visual Event localization) [2]

- **What it is:** 4,143 10-second clips in 28 event classes, each second labeled as an audio–visual event (sound
  source both visible and audible) or not (Tian et al., ECCV 2018).
- **What it tests:** temporal localization of events that are both seen and heard. It is one of the few datasets with
  a per-second audio–visual label.
- **What it lacks:** 66% of events cover the full 10 s, so "always say the whole clip" is a strong baseline. Alignment
  depends on the source type (instruments about 95%, animals about 50–60%). The best simple cue still fails on about 24%
  of videos ([Phase A](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/e5fjw139)). Only 28 classes,
  and 868 videos overlap with VGGSound, 78 of them in AVE test.
- **What models do on it:** with the AVE timing turned into a question (when is the sound heard?), every probed model
  sits at 25–38% and mostly answers "throughout"
  ([S4](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/063cwoex)).
- **License:** TBD.

### AVQA [3]

- **What it is:** 57k multiple-choice questions on VGGSound clips about sound sources, events and locations (Yang et
  al., ACM MM 2022). Not MUSIC-AVQA.
- **What it tests in principle:** audio–visual question answering. Most questions are tagged as needing both
  modalities.
- **What it tests in practice:** naming the source of the sound. The answer shares a word with the VGGSound class name
  in 62.5% of questions, and the class label alone answers 68.4%. A question + choice prior gets 54.6%, and matching the
  choices to the frames without reading the question gets 80.4%
  ([Phase A](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/e5fjw139),
  [Phase B](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/ifpvbcp7)).
- **Evidence:** with seven 7B probes, a single input solves 97.8% of val; only 4 of 16,799 questions need both
  ([probe](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/4v6y48wc),
  [filter](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/mbxpt2xx)). Adding audio raises
  Qwen2.5-Omni by only 3 points over frames (87.5% vs 84.6%).
- **Other issues:** 15,411 of 16,773 val videos are VGGSound *train* clips, so pretraining on VGGSound leaks into
  evaluation. 44% of val items fail a validity check (duplicate choices, gold not supported by the clip)
  ([judge](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/tbgs3zni)).
- **License:** TBD.

### AVQA-Hard [4]

- **What it is:** 1,696 AVQA val items that GPT-4o answers wrongly from the centre frame alone, without audio. Released
  with an audit of whether video-LLMs need to listen [4]; that paper is the closest prior work to our analysis, so
  compare our findings with its own before writing related work.
- **What it lacks:** filtering on one model's failure keeps broken items. 17.6% are refusals, 67% fail our validity
  check (against 44% for all of AVQA val), and only 1 item passes every step of our pipeline
  ([judge](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/tbgs3zni)).
- **Lesson for us:** a "hard" filter needs an independent check that the label is right, or it selects for label errors.
  Our own generated sets hit the same problem.

### AVHBench [5]

- **What it is:** cross-modal hallucination benchmark (Sung-Bin et al., ICLR 2025) on VALOR and AudioCaps clips.
  Released subset: 2,136 videos, 5,302 yes/no questions, 1,106 captions.
- **What it tests:** whether one modality makes a model misperceive the other. "Is X visible?" for something heard,
  "Is X making sound?" for something seen, plus "Do the audio and video match?" over audio-swapped videos.
- **What it lacks for integration:** the hallucination tasks are single-modality by design. A correct model answers
  from the modality asked about and ignores the other. Frames alone match full input on "visible" (85.1% vs 85.7%),
  audio alone matches full input on "making sound" (84.2% vs 84.8%), and only 31 of 3,426 questions need both. The
  "making sound" task is 70.7% solvable from the question text, because the object name predicts the answer. Questions
  are fixed templates with balanced yes/no. Matching needs both, but it is one fixed question and the negatives are
  artificial swaps ([run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/ef9asoy9)).
- **Use for us:** robustness evaluation after training, not a source of integration questions.
- **License:** none stated. Point to the official download; do not redistribute.

### Daily-Omni [6]

- **What it is:** 1,197 multiple-choice questions on 684 YouTube clips of 30 or 60 s (Zhou et al., 2025), in six types:
  Event Sequence, AV Event Alignment, Context understanding, Reasoning, Inference, Comparative.
- **How it was built:** Gemini 2.0 Flash captioned each segment's video and audio, an LLM aligned the audio and visual
  events, and DeepSeek-R1 wrote questions from those captions. Questions that GPT-4o and DeepSeek-V3 both answered from
  the text alone were dropped (about 47%), and one annotator reviewed the rest and kept about 30%.
- **What it tests:** event order and audio–visual alignment over a short clip, plus general reasoning.
- **What it lacks:** questions were screened for text-only shortcuts but not for frames-only or audio-only ones, and
  the labels come from captions rather than from the clips directly.
- **Evidence:** with Qwen3-Omni-30B-A3B, the question alone solves 31.7% despite the text filter, frames alone 48.1%,
  audio alone 54.6% and full input 65.3%. One input or the question solves 860 of 1,197 (72%), and 49 need both, half
  of them (25) in AV Event Alignment, the type closest to integration. Reasoning and Inference are the most
  audio-solvable (75% and 72%) ([run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/zlors2ey)).
- **License:** CC BY-NC-SA 4.0.

### WorldSense [7]

- **What it is:** 3,172 multiple-choice questions on 1,662 videos in 8 domains and 26 task types (Hong et al., ICLR
  2026). Annotated by experts and stated to require both modalities. We probe the 1,995 questions on videos of at most
  2 minutes.
- **What it tests:** broad omni-modal understanding: recognition, counting, spatial relations, causality, emotion,
  audio change and audio source localization.
- **What it lacks:** many clips run several minutes, so long-context understanding is mixed in with integration. Being
  "stated to require both" is not borne out per question.
- **Evidence:** on the ≤ 2 min subset with Qwen3-Omni-30B-A3B, the question alone solves 21.0%, frames alone 36.7%,
  audio alone 39.9% and full input 46.2%. One input or the question solves 1,159 of 1,995 (58%); 45 need both. Full
  input adds only 6 points over audio, and is below a single input on several types (Temporal Prediction, Human
  Emotions, Object Existence). Of the 836 questions no single input solves, full input solves only 45, so most of the
  rest are beyond this model (counting types are at 15–31% even with full input) or have unclear labels
  ([run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/u2bowm34)).
- **Why it is hard:** not because of our setup. Plain accuracy averaged over choice orderings is 50.6% with full input
  (16 frames at 448×252 plus full audio), against 54.0% that Qwen3-Omni's report gives on the full benchmark; the
  WorldSense paper's best model reaches 65.1%. Clip length barely matters (49% under 1 min, 52% at 1–2 min). The hard
  types are fine visual and temporal perception: action counting 24%, object counting 33%, spatial relation 38% and
  temporal localization 40% with full input, where audio adds at most a few points over frames. Audio alone often
  matches full input (causal reasoning 68% vs 69%), most likely through speech. Types named after audio–visual skills
  rarely need both: audio source localization 3 of 92, audio change 1 of 66. Relation reasoning is the one clear case
  (full input 69% vs 50% frames and 55% audio; 4 of 47 need both). Adding audio hurts on hallucination questions (51%
  frames only, 41% full). All percentages in this bullet are plain accuracy, logged per type in the run summary.
- **Suitability for us:** a poor measure of integration. A model can gain a lot on WorldSense through denser visual
  perception and long-video handling without combining modalities any better, and its clips run past 8 minutes.
  Use it at most as a broad generalization check reported per type (Relation Reasoning, Audio Counting and AV-named
  types separately), not as evidence about integration.
- **License:** CC BY 4.0 (arXiv listing).

### MixCards [8]

- **What it is:** 4,884 synthetic soundscapes modeled on AudioSet clips, each with a description card.
- **What we checked:** whether its sound-event cards can label the original videos. They cannot: their timing does not
  follow the real audio (envelope correlation 0.09 vs a 0.02 baseline, and no loudness difference inside the labeled
  segments).
- **License:** CC BY-NC.

### Read about, not tested

| Benchmark | What it tests | Gap for us |
|---|---|---|
| MUSIC-AVQA [9] | QA on music performances: counting sounding instruments, which instrument plays first, left/right location | music only; known answer biases |
| AVTrace [10] | 44,614 examples on onset and span grounding, sync verification, event order and cross-modal localization; models score below the majority baseline on sync | silver-standard labels, partly model-refined |
| CG-AV-Counting [11] | 1,027 counting questions with annotated clues on 497 videos; about 40% need both modalities | every video is over 10 minutes; counting only |
| HLR-AVSceneQA [12] | hear, localize and reason about sources, including visible versus hidden ones, with spatial audio | spatial-audio setting; size and release TBD |

## Our own sets so far

These are diagnostic probes rather than benchmarks; they show where models break.

| Set | Construction | Finding | Run |
|---|---|---|---|
| S1 audio swap | VGGSound video with another class's audio | Omni names the swapped sound correctly only 55.5% of the time (100% on originals); "is the source visible?" is at chance for every model | [run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/z291ehx4) |
| S3 sync shift / splice | audio shifted ±2 s, or half replaced | every model at chance | [shift](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/h8gnhc0c), [splice](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/7vqgzu48) |
| S4 AVE timing | when is the event heard | every model at 25–38% | [run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/063cwoex) |
| LLM-drafted questions | per-modality descriptions → LLM-written questions | varied, but 41 of 592 survive the blind test and many answers are speculative | [run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/71ltvaj0) |
| Measured-card questions | tagger + detector facts → templates | reliable only for simple facts; repetitive; relation labels (which one, timing) are noisy | [run](https://forge.coreweave.com/wandb/binomail14/av-integration/runs/mzh6y2tu) |

The synthetic sets show the failure clearly but are not natural clips. The generated natural sets show that getting
correct labels for relational questions is the hard part.

## Reproducing the results

The code is in `src/`. Data, job scripts and environments are not in the repo; every script finds the data through
the `AV_DATA_ROOT` environment variable and writes its outputs next to the data. Run scripts as
`python -I src/<path>.py`; each one describes its inputs, outputs and options at the top.

**Setup**

```bash
export AV_DATA_ROOT=/path/to/datasets          # one folder per dataset, layout in src/paths.py
export IMAGEBIND_CKPT=/path/to/imagebind_huge.pth   # only for src/analysis/embeddings.py
```

ffmpeg and ffprobe must be on `PATH`. Three Python environments were used: vLLM 0.24 for Qwen3-Omni-30B
(`probing/mcq.py`, `probing/yesno.py`, `hardset/`), transformers 4.53 with the Qwen2.5 family for the 7B probes
(`probing/items.py`), and torch 2.5 with ImageBind, CLIP and CLAP for the embedding probes (`analysis/embeddings.py`).
The analysis scripts need only pandas, numpy and matplotlib. `wandb_log.py` needs `wandb` and a W&B login.

**Benchmark probes** (AVHBench, Daily-Omni, WorldSense rows of the comparison; one GPU with 80 GB)

| Step | Command | Writes |
|---|---|---|
| AVHBench yes/no tasks | `src/probing/yesno.py` | `avhbench/probe.csv`, `probe_summary.json` |
| Daily-Omni | `src/probing/mcq.py dailyomni` | `dailyomni/probe.csv`, `probe_summary.json` |
| WorldSense (≤ 2 min) | `src/probing/mcq.py worldsense` | `worldsense/probe.csv`, `probe_summary.json` |
| Log to W&B | `src/wandb_log.py avhbench-probe dailyomni-probe worldsense-probe` | W&B runs |

Add `--limit N` to run on the first N videos when checking a change.

**AVQA, VGGSound, AVE and the synthetic sets** (in this order; later steps read earlier outputs)

| Step | Command | Writes |
|---|---|---|
| AVQA annotations | `src/benchmarks/fetch_avqa.py $AV_DATA_ROOT/avqa/meta` | `avqa/meta/` |
| Media properties | `src/analysis/media_probe.py <video_dir> <out_csv>` for VGGSound and AVE | `analysis/probe_*.csv` |
| Per-second signal statistics | `src/analysis/signals.py <video_dir> <out_csv>` for VGGSound and AVE | `analysis/signal_*.csv` |
| Phase A | `src/analysis/dataset_stats.py`, then `src/analysis/av_relations.py` | `analysis/`, `analysis/phaseA/` |
| Phase B embeddings (GPU) | `src/analysis/embeddings.py`, then `src/analysis/phase_b.py` | `embeddings/`, `analysis/phaseB/` |
| Probe items and synthetic sets | `src/synthetic/build_items.py all` | `probe_items/`, `synth/` |
| 7B probes (GPU) | `src/probing/items.py <probe> <family>` for each of the 7 probes and 6 families | `probe_results/` |
| Shortcut filter | `src/analysis/shortcut_filter.py` | `analysis/filter/` |
| AVQA-Hard pipeline (GPU) | `src/hardset/describe.py`, `src/hardset/judge.py`, then `src/hardset/analyze.py` | `hardset/`, `analysis/hardset/` |
| Log to W&B | `src/wandb_log.py probe-avqa_val probe-s1_swap ... phaseA-baselines phaseB-embeddings avqa-shortcut-filter avqa-hard-judge` | W&B runs |

The 7B probe families are `avqa_val`, `s1_swap`, `s2_distract`, `s3_shift`, `s3_splice` and `s4_ave`; the probes are
listed in `src/models/qwen25_probes.py`.

## References

1. H. Chen, W. Xie, A. Vedaldi, A. Zisserman. VGGSound: A Large-scale Audio-Visual Dataset. ICASSP 2020. <https://arxiv.org/abs/2004.14368>
2. Y. Tian, J. Shi, B. Li, Z. Duan, C. Xu. Audio-Visual Event Localization in Unconstrained Videos. ECCV 2018. <https://arxiv.org/abs/1803.08842>
3. P. Yang, X. Wang, X. Duan, H. Chen, R. Hou, C. Jin, W. Zhu. AVQA: A Dataset for Audio-Visual Question Answering on Videos. ACM MM 2022. <https://mn.cs.tsinghua.edu.cn/avqa/>
4. G. Kim, M. Seo. Do Modern Video-LLMs Need to Listen? A Benchmark Audit and Scalable Remedy. Interspeech 2026. <https://arxiv.org/abs/2509.17901>; data <https://huggingface.co/datasets/gwkrsrch/avqa_hard>
5. K. Sung-Bin, O. Hyun-Bin, J. Lee, A. Senocak, J. S. Chung, T.-H. Oh. AVHBench: A Cross-Modal Hallucination Benchmark for Audio-Visual Large Language Models. ICLR 2025. <https://arxiv.org/abs/2410.18325>
6. Z. Zhou, R. Wang, Z. Wu, Y.-G. Jiang. Daily-Omni: Towards Audio-Visual Reasoning with Temporal Alignment across Modalities. 2025. <https://arxiv.org/abs/2505.17862>
7. J. Hong, S. Yan, J. Cai, X. Jiang, Y. Hu, W. Xie. WorldSense: Evaluating Real-world Omnimodal Understanding for Multimodal LLMs. ICLR 2026. <https://arxiv.org/abs/2502.04326>
8. MixCards (anonymous submission). <https://anonymous-hf.com/a/ulc8cq7dkqge/>
9. G. Li, Y. Wei, Y. Tian, C. Xu, J.-R. Wen, D. Hu. Learning to Answer Questions in Dynamic Audio-Visual Scenarios (MUSIC-AVQA). CVPR 2022. <https://arxiv.org/abs/2203.14072>
10. L. Zhang, P. S. Mahendra, C. Wei, N. Zhang, L. M. Chong, S. He, A. T. Aw. AVTrace: Diagnosing Audio-Visual Temporal Reasoning in Omni Models. 2026. <https://arxiv.org/abs/2609.19991>
11. L. Lu, G. Chen, Z. Li, Y. Liu, T. Lu. AV-Reasoner: Improving and Benchmarking Clue-Grounded Audio-Visual Counting for MLLMs (CG-AV-Counting). CVPR 2026. <https://arxiv.org/abs/2506.05328>
12. Hear, Localize, and Reason: Spatially Aware Scene Understanding for Audio-visual LLMs (HLR-AVSceneQA). NeurIPS 2026. <https://neurips.cc/virtual/2026/poster/154862>
