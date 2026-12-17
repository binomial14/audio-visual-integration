"""Supervised fine-tuning of Qwen2.5-Omni-7B on avgen items (plan-finetune-v3b-2026-12-17).

  data.py       item reader, input setting, prompt / target, media decoding (the modality probe's pipeline), scoring
  train_sft.py  LoRA trainer (thinker LM only), per-token loss, checkpoints at 25/50/75/100%, resumable
  eval_sft.py   greedy generation on a fixed held-out validation slice, avgen scorer, per input setting
Unit tests (CPU): python -I tests/test_avgen_train.py
"""
