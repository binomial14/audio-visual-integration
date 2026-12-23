# Agent Log — Unified Dataset Schema v1

**Date:** 2026-11-09
**Contributor:** Jason
**AI Tool:** ChatGPT
**Branch:** `jc/data-generation`

## Objective

Develop a unified dataset schema and validator that supports multiple audio-visual question-answering datasets.

## Interaction 001 — Schema Design

**Original Prompt:**

> 先建立資料集能夠透過Filter處理成理想的資料格式

**AI Assistance:**

- Recommended separating dataset adapters from filtering logic.
- Proposed a unified schema supporting multiple-choice and open-ended questions.
- Suggested preserving source dataset, original video IDs, modality labels, and verification status.

**Human Action:**

Decided to build a unified validator before implementing dataset-specific adapters.

## Interaction 002 — Initial Implementation

**Original Prompt:**

> reminds me

**AI Assistance:**

- Reviewed the previous Data Generation implementation.
- Provided the initial implementation of `validate_unified.py`.
- Suggested two test records representing different question formats.

**Human Action:**

- Created `src/data_generation/validate_unified.py`.
- Created `src/data_generation/test_unified_items.jsonl`.

## Interaction 003 — Local Testing

**Original Prompt:**

> what can I do now?

**AI Assistance:**

Explained how to execute the validator and verify the results.

**Observed Command:**

```powershell
python -I src/data_generation/validate_unified.py src/data_generation/test_unified_items.jsonl
```

**Observed Output:**

```text
Valid items: 2
Invalid items: 0
```

**Verification Status:** Passed basic positive tests.

## Limitations

- Only manually constructed examples have been tested.
- No real public dataset has been loaded.
- No audio or video content has been analyzed.
- Joint audio-visual necessity has not been verified.
- Invalid-input tests remain incomplete.

## Next Steps

1. Add negative tests for invalid unified records.
2. Implement a public dataset adapter.
3. Apply metadata filtering to normalized records.
4. Integrate the existing shortcut-analysis results.

## Interaction 004 — Unified Validator Negative Testing

**Date:** 2026-11-09
**AI Tool:** ChatGPT

### Original Prompt

This interaction was a continuation of the Unified Validator development conversation. The AI suggested a negative-testing procedure; the user then executed the commands locally.

No separate user-authored prompt initiated the test command. Do not fabricate one.

### AI Assistance

- Suggested creating three intentionally invalid JSONL records.
- Provided test cases for invalid multiple-choice indices, empty open-ended answers, and duplicate item IDs.
- Provided the expected validation errors.

### Human Actions

- Created `src/data_generation/test_unified_invalid.jsonl`.
- Executed the unified validator against the invalid test dataset.
- Compared the actual errors with the expected results.

### Verification

**Command:**

`python -I src/data_generation/validate_unified.py src/data_generation/test_unified_invalid.jsonl`

**Observed Output:**

```text
Line 1: Answer index out of range
Line 2: Open-ended answer must be nonempty text
Line 3: Duplicate item_id
Valid items: 0
Invalid items: 3
```

**Result:** PASS — All three intentionally invalid records were correctly rejected.

### Limitations

- The tests cover only three invalid-input cases.
- The validator checks data structure, not audio-visual reasoning correctness.
- No real public dataset has been processed yet.

### Next Step

Implement a dataset adapter that converts actual public dataset annotations into the unified schema.



## Full Split Conversion — Verification

Date: 2026-11-09

Observed Results:
- Train: 31,927 converted, 31,927 valid
- Validation: 4,568 converted, 4,568 valid
- Test: 9,129 converted, 9,129 valid
- Total: 45,624 converted, 45,624 valid

Human Verification:
Executed music_avqa_adapter.py and validate_unified.py
for all three splits in Windows PowerShell.

Limitations:
- Schema correctness only
- No media-level verification
- No cross-split leakage audit completed yet
- No audio-only / visual-only probe integration

Status:
Full-split normalization and schema validation passed.

## Cross-Split Video ID Audit

Date: 2026-11-09

Observed Results:
- Train: 9,277 unique video IDs
- Validation: 3,815 unique video IDs
- Test: 6,399 unique video IDs
- Train/Val overlap: 3,808 IDs
- Train/Test overlap: 6,389 IDs
- Val/Test overlap: 2,296 IDs

Finding:
Substantial video ID overlap was detected across
the original QA splits.

Risk:
Potential video-level data leakage if repeated IDs
refer to the same underlying video.

Verification Status:
ID overlap confirmed.
Media identity not yet verified.

Decision:
Preserve official splits and investigate video identity
before changing any split assignments.

## Cross-Split Video ID Investigation

Date: 2026-11-09

Observed Example:
- Video ID: 00000024
- Train: 3 questions
- Validation: 1 question
- Test: 1 question
- Questions differ across splits.

Finding:
The official QA splits share source_video_id values.

Risk:
Potential video-level leakage if these IDs refer
to identical underlying media.

Next Action:
Inspect the official video-loading implementation
to confirm media identity.

Verification:
ID overlap confirmed; media identity pending.

## Investigation — MUSIC-AVQA Media Identity

Finding:
The same source_video_id appears in train, validation,
and test annotations.

Observed Example:
video_id = 00000024
Train: 3 QA
Validation: 1 QA
Test: 1 QA

AI Assistance:
Suggested examining the official dataloader to
identify how video IDs map to media files.

Status:
Media identity verification pending.


## MUSIC-AVQA Video Origin Mapping Audit

Date: 2026-11-09

Observed Results:
- Real QA: 36,799
- Fake QA: 8,825
- Unknown QA: 0
- Updated annotations: 45,624

Finding:
All updated QA records can be mapped to the original
Real/Fake video classifications using source_video_id.

Human Verification:
Executed the mapping coverage audit locally.

Next Action:
Add video_origin metadata and filtering support.

## Adapter Import Error

Error:
ModuleNotFoundError: No module named 'music_avqa_origin'

Cause:
Python isolated mode (-I) excluded the script
directory from the module search path.

Fix:
Run the adapter without -I.

Verification:
Pending rerun.

## Real AV Candidate Filtering — Verified

Date: 2026-11-09

Input:
MUSIC-AVQA normalized train annotations with video_origin.

Filtering Criteria:
- modality_label = Audio-Visual
- video_origin = real
- split = train

Observed Results:
- Input: 31,927
- Modality mismatch: 14,112
- Video origin mismatch: 3,353
- Candidates retained: 14,462
- Validation passed: 14,462
- Validation failed: 0

Limitations:
- Source modality labels are not probe-verified.
- Cross-split video overlap remains unresolved.
- No human audit or media inspection completed.

Status:
Metadata filtering and schema validation passed.


## MUSIC-AVQA Candidate ID Audit

Date: 2026-11-09

Dataset:
Real Audio-Visual Train candidates

Observed Results:
- Total items: 14,462
- Unique item IDs: 14,462
- Duplicate item IDs: 0

Human Verification:
Executed item ID uniqueness audit locally.

Limitation:
This audit does not test question duplication,
video duplication, or cross-split leakage.

Next:
Probe join validation and coverage checks.
## Final Verification - 2026-11-09

Implemented:
- MUSIC-AVQA adapter and origin mapping
- Unified schema validation
- Metadata filtering
- MCQ probe result adapter
- Probe join validator

Observed results:
- 45,624 MUSIC-AVQA records normalized and validated
- 14,462 Real Audio-Visual train candidates retained
- 15 unit tests passed, 0 failed

Remaining work:
- Confirm dataset scope and model input/output contracts
- Integrate real Qwen probe results
- Support open-ended probe evaluation
- Review cross-split video overlap
- Complete human verification
