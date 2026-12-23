# avgen: audio-visual reasoning data from labels

Builds short-answer questions with checkable reasoning chains from datasets that label **what is heard** and **what is
seen** separately. Labels become a per-clip **event table**. Small **programs** over the table produce the answer and
a step trace, and the trace written out in words is the chain. Wrong answers are made by **breaking one step** of the
program. Design: Nezha `projects/av-integration/plan-trainset-v3-2026-12-16.md` §3–3d.

```
src/avgen/
  schema.py      Event / Table dataclasses, position bins
  vocab.py       class ids, heard / seen phrases, synonyms
  converters.py  labels -> tables: llp, ava (+ cut_ava), avsbench_s4, avsbench_ms3, urbansas, vggsounder, unav100
  splits.py      our held-out split over the pooled clips, by video / movie / location
  ops.py         operators (stream-tagged), validity checks, renderer, executor with one-step overrides
  families.py    the 12 families: candidate programs, templates, negatives per type
  answers.py     answer rendering, accepted answers, scorer
  generate.py    items, text-prior and right-answer-wrong-chain negatives, balancing, MC view
  report.py      stats.md / stats.json / samples.md
  build.py       CLI
tests/test_avgen.py   CPU unit tests on hand-made tables: python -I tests/test_avgen.py
```

## Commands
```
export AV_DATA_ROOT=/scratch/lw4051/datasets
python -I src/avgen/build.py cut-ava --output_dir OUT --ava-clips CLIPS --workers 28 --ffmpeg <ffmpeg>
python -I src/avgen/build.py tables --output_dir OUT --ava-clips CLIPS --seed 0   # --n-per-split N for a sample
python -I src/avgen/build.py items  --output_dir OUT --seed 0
python -I src/avgen/build.py report --output_dir OUT
```
Defaults: <= 2 items per family per clip; <= 4 wrong-answer negatives per item, plus one right-answer-wrong-chain;
balance `--min-n 3 --min-frac 0.01 --ratio 1.5 --max-discard 0.85 --big-group 500 --max-discard-big 0.95` (an
answer value needs >= max(3, 1% of its group) items; groups of >= 500 items may discard up to 95%), cue-equals-answer
cap on, family cap 0.2 on the train pool (`--family-cap`); MC view on 15% of the kept items.
CPU sbatch wrappers (not in git): `~/cv_workspace/trials/avgen/avgen_full.sbatch` (cut + build), `avgen_pool.sbatch`.

## Splits (user decisions 2026-12-16)
All labelled clips of every source are pooled (LLP val + test, VGGSounder = VGGSound test, AVA train + val, all
Urbansas, MS3 train + test, UnAV-100 train + val + test), and about 20% is held out **by group** (`splits.py`,
`tables/split.json`): YouTube id for LLP, VGGSounder, AVSBench and UnAV-100 (the same video gets the same split in
every source); whole movies for AVA; whole locations for Urbansas. `split` is ours; `src_split` is the dataset's.
Note: VGGSounder clips are VGGSound test videos, which AVQA (our negative-control benchmark) also draws from, and
UnAV-100 videos are untrimmed VGGSound videos (2,012 of 10,790 share a YouTube id with VGGSounder). Pure Python plus numpy, PIL and
scipy (AVSBench masks only).

## Event table (`OUT/tables/<source>.jsonl`, one per line)
| field | meaning |
|---|---|
| id, source, clip | `<source>/<clip>` |
| split | `train` or `test`: our held-out split (`splits.py`) |
| src_split | the dataset's own split (`val`, `test`, `train`, `location:<id>` for Urbansas, ...) |
| media | `{video, audio}` paths (audio null when it is inside the video) |
| duration | seconds |
| events[] | `{id, stream: A\|V, cls, start, end, src, pos, track, reliable, note}`; `start`/`end` null for clip-level labels; A `src` = id of the visible source event, `off-screen`, or null (unknown / ambiguous); V `pos` = left/centre/right when stable, `track` = `[[t, cx]]` |
| closed | `{A, V}`: true when that stream's labels are exhaustive over the source vocabulary (absence answers allowed) |
| meta | per-source extras (Urbansas city/location/night, AVA movie/window/speech_complete, VGGSounder flags) |

| source | heard | seen | link |
|---|---|---|---|
| LLP | per-second events, 25 classes (val + test only; train has weak video-level labels, unusable) | per-second events | same class with >= 80% overlap; no overlap -> off-screen; partial -> unknown |
| AVA-ActiveSpeaker | SPEAKING_AUDIBLE runs >= 0.5 s per face, in non-overlapping 15 s windows where every speaking face is visible >= 80% of the window (cut with `cut-ava`) | faces visible >= 60%; named by the third they occupy in >= 70% of frames (no name if two faces share it); position at a queried time from the track | the speaking face |
| AVSBench S4 | the category, whole clip | sounding-object mask | the object (converter only: used by no family) |
| AVSBench MS3 | "a sound", whole clip (no class labels) | binary mask per second; clips kept only if every mask is one blob | the mask |
| Urbansas | vehicle events, off-screen class, non-identifiable flag -> `reliable: false` | vehicle tracks (2 fps boxes) | **heuristic**: the unique same-class track visible when the sound starts |
| VGGSounder | labels with modality A or AV (no times) | V or AV | AV -> same label; A-only -> off-screen |
| UnAV-100 | audio-visual events (class, start, end), 100 classes; untrimmed, ~42 s | the same events (each is heard and seen together); open-world, no positions | the same event |

## Item (`OUT/items.jsonl` kept; `OUT/items_all.jsonl` every valid item)
| field | meaning |
|---|---|
| id | `<table id>#<family>#<j>` |
| source, split, src_split, clip, media, duration | from the table (`split` ours, `src_split` the dataset's) |
| family, depth, answer_type | family name; 1-3; time / class / position / yesno / count / order |
| streams, stream_seq, uses_both | stream of each step (`['A','V','V']`), collapsed (`A>V`), whether both A and V are read |
| question, template | rendered question; `<family>/<source or default>/<index>` |
| answer, answer_value, accepted_answers | canonical short answer, raw value, strings the scorer accepts (times: +-1 s) |
| chain, chain_tokens | one sentence per step + `Answer: <answer>.`; token count = words + punctuation (regex) |
| negatives[] | `{type, answer, value, chain, broken: {step, args\|out\|shown}}`; types: wrong_stream, wrong_time, wrong_source, text_prior, slip, right_answer_wrong_chain |
| mc | null, or `{options, gold (letter), question}` |
| program, program_str, trace | the steps, a one-line form, and the executed trace (args, output and sentence per step) |
| facts | the table events the program read |
| balance_key, kept, discard_reason | balancing value (times bucketed per 2 s); kept after balancing; `rare_value` / `over_cap` / `group_unbalanceable` / `cue_match_cap` |
| cue_match | seen_when_heard / heard_when_appears: the answer is the class named in the question (capped at 1 / number of answer values per group) |

## Families
| depth | family | program (streams) | sources |
|---|---|---|---|
| 1 | when_heard | nth(A, X, 1) -> start | LLP, AVA, UnAV-100 |
| 1 | seen_at | what_at(V, t) | LLP, UnAV-100 |
| 1 | visible_ever | exists(V, X) for a heard X | LLP, VGGSounder |
| 1 | where_sounding | nth(A) -> source_of -> position (one source in the clip) | MS3, AVA |
| 2 | seen_when_heard | nth(A, X, k) -> what_at(V, onset) | LLP, UnAV-100 |
| 2 | heard_when_appears | nth(V, Y, 1) -> what_at(A, onset) | LLP, UnAV-100 |
| 2 | heard_visible | nth(A, X, k) -> source_of -> is_visible | LLP, Urbansas |
| 2 | source_at_t | event_at(A, t) -> source_of -> position(t) | AVA, MS3, Urbansas |
| 2 | cross_order | nth(A, X, 1), nth(V, Y, 1) -> order | LLP, Urbansas, UnAV-100 |
| 3 | next_source_pos | cue -> next_after(A) -> source_of -> position | AVA, Urbansas |
| 3 | count_heard_not_seen | heard(A) -> not_seen(V) -> count | LLP, Urbansas, VGGSounder |
| 3 | same_source_first_last | nth(A,1) -> source_of; nth(A,-1) -> source_of -> same | AVA |
| 3 | between_events | nth(A, X, 1), nth(A, Y, 1) -> between(V, end of X, start of Y) | LLP, UnAV-100 |
| 3 | count_occurrences | occurrences(A, X) -> visible_only (V) -> count | LLP, UnAV-100 |
| 3 | after_ends | nth(A, X, 1) -> next_after(A, end of X, other class) -> source_of -> class_of | LLP, UnAV-100 |

On UnAV-100 (heard and seen events coincide) cross_order keeps one orientation per class pair (deterministic coin
flip), so mirrored items do not appear; seen phrases keep the whole event ("a dog howling"); mass nouns and
plural subjects are worded accordingly ("thunder", "people sneezing appear").

Urbansas is used only in off-screen / position / count / order families (user decision 2026-12-16).

Validity checks (ops.py docstring): temporal gap >= 2 frame intervals at 16 frames per clip; stable state around the
queried time; unique answer; reliable labels only; known links; stable positions (centroid >= 0.04 of the width
from a third boundary); closed world for absence; count 0–5; chain <= 60 tokens.

## Negatives
Each wrong-answer negative re-runs the program with exactly one step overridden. Steps before it are identical, and
steps after it run faithfully on the broken value, so the chain differs from the correct one from that step on.
It is kept only if the scorer marks its answer wrong.
- wrong_stream: read the other stream, or answer from one stream only (e.g. the longest-visible thing, every heard sound).
- wrong_time: another occurrence (1st vs 2nd / last), a neighbouring event, or another time.
- wrong_source: a different visible entity as the source, or an off-screen sound given an on-screen source (and vice versa).
- text_prior: the last step's value replaced by the prior (the class that goes with the cue, or the family's most
  frequent gold answer on that source before balancing).
- wrong_time also covers visible_ever with gold "yes": "X is not on screen between a and b s" (its longest absence).
- slip: count +-1, left <-> right, yes <-> no, before <-> after, time +-2 s.
- right_answer_wrong_chain: same answer, one earlier step states a wrong end time or a wrong class (`broken.kind`).
