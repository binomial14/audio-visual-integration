"""Four-ball task (160 synthetic clips: four balls land in turn, one landing sounds a dog bark, the others beep):
evaluation code behind the report's four-ball results.

  decomp.py       GPU: option probabilities under every input condition of the four-ball table (direct, cue recognition
                  A-only / V-only / AV, describe-then-answer, oracle text with / without media), 4 cyclic option orders
  analyze.py      CPU: accuracies with world-bootstrap CIs, cue recognition, p_comp = sum_j P_A(j) P_V(j, y), gaps
  handcheck.py    CPU: prints free descriptions with their keyword parse, for hand-checking the parser
  cpu_check.py    CPU: data, prompts and processor token counts without model weights
  eval_protob.py  GPU: protocol-B four-ball evaluation of the base model and LoRA adapters (letter / cot style);
                  summarised by src/avgen_train/protob.py

The data, model loaders and container come from a teammate's four-ball MCQ v3 bundle (not in this repo; see
decomp.py's docstring). The GPU scripts run inside that container as plain scripts (python3 -I src/fourball/<file>.py).
"""
