"""Modality probe: which input does a benchmark item need?

Every item is asked with question only (t), audio only (a), frames only (v) and audio + frames (av), under a set of
option orders, with greedy generation; an item is solved in a setting if the gold option is chosen in at least 2/3 of
the orders. Labels: TEXT, A, V, A|V, A+V, UNSOLVED (labels.py).

  items.py         item schema, benchmark converters (fourball, dave, dailyomni), media checks
  orders.py        option orders (all permutations / cyclic / random, fixed trailing options)
  prompts.py       per-setting user text (benchmark wording kept)
  media.py         frame and audio decoding (ffmpeg)
  parse.py         generated reply -> option slot / yes / no
  labels.py        solved rule, labels, bootstrap CIs, luck floor
  qwen_omni_hf.py  Qwen2.5-Omni / Qwen3-Omni backend (transformers), media prefix reused across orders
  run.py           runner (resumable, sharded, jsonl rows); summarize.py: tables and metrics
Unit tests (CPU): python -I tests/test_modality_probe.py
"""
