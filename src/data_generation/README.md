# Data Generation Pipeline

This module provides initial validation and candidate filtering for the Computer Vision joint audio-visual reasoning project.

## Current Features

**1. Dataset Validation**

`validate_items.py` checks the basic JSONL schema, required fields, and answer indices.

**2. Candidate Filtering**

`filter_candidates.py` selects potential joint audio-visual samples from shortcut-analysis labels.

Current selection criteria:
- `label == "needs-both"`
- `duplicate_choices == False`

## Run

```powershell
python -I src/data_generation/validate_items.py src/data_generation/test_items.jsonl
```

```powershell
python -I src/data_generation/filter_candidates.py src/data_generation/test_shortcut_labels.csv src/data_generation/test_candidates.csv
```

## Status

Prototype v0. Tested locally using small manually created fixtures.

## Limitations

- No integration with real datasets yet.
- No automatic verification of joint audio-visual necessity.
- No training-ready manifest export yet.
- The output contains candidates requiring further verification.

## Next Steps

Integrate the existing benchmark pipeline, add quality checks and rejection reasons, and generate training-ready manifests.