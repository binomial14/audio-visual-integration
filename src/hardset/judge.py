"""Hard-set funnel, stage 2: a text-only LLM judge (Qwen3-30B-A3B-Instruct-2507, vLLM) answers each AVQA val
question from the per-modality descriptions of stage 1.

Conditions: none (no description), visual (visual description only), audio (audio description only),
both (both descriptions). Options are the 4 choices plus "E. cannot tell from the information given"; the
4 real choices are scored under all 4 cyclic rotations (E stays last). The judge's answer is read from the
next-token log-probabilities of the letters (one token, greedy), so nothing is parsed.

Validity, from both descriptions: for every choice separately, "is '<choice>' a correct answer?" (probability
of "yes" vs "no"). Asking about all other choices in one question made the judge say "yes" almost always, so
each choice gets its own question.
  p_supported      p(yes) for the gold choice
  p_other_correct  max p(yes) over the other choices

Output: <root>/hardset/judge.csv, one row per item:
  item_id, <cond>_n_correct, <cond>_n_cannot, <cond>_p_gold (mean over rotations) for each condition,
  p_supported, p_other_correct

Usage: python -I src/hardset/judge.py [limit]
"""
import csv
import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import data_root  # noqa: E402

ROOT = str(data_root())
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0
HS = os.path.join(ROOT, "hardset")
OUT = os.path.join(HS, "judge.csv")
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
CONDS = ["none", "visual", "audio", "both"]
LETTERS = "ABCDE"
CANNOT = "cannot tell from the information given"
SYSTEM = ("You answer multiple-choice questions about a video that you cannot watch or hear yourself. You only "
          "get the information written in the message. Use only that information; if it is not enough to choose "
          "an option, choose the 'cannot tell' option.")
CHUNK = 2000


def context(cond: str, desc: dict) -> str:
    if cond == "none":
        return "No description of the video is available."
    parts = []
    if cond in ("visual", "both"):
        parts.append(f"Description of what can be seen in the video (from the frames only):\n{desc['visual']}")
    if cond in ("audio", "both"):
        parts.append(f"Description of what can be heard in the video (from the audio only):\n{desc['audio']}")
    return "\n\n".join(parts)


def letter_probs(out, letters: str) -> list[float]:
    """Softmax over the given letters from the top log-probs of the first generated token."""
    lp = {}
    for cand in out.outputs[0].logprobs[0].values():
        tok = cand.decoded_token.strip()
        if tok in letters:
            lp[tok] = max(lp.get(tok, -math.inf), cand.logprob)
    vals = [math.exp(lp[L]) if L in lp else 0.0 for L in letters]
    s = sum(vals)
    return [v / s for v in vals] if s > 0 else [1.0 / len(letters)] * len(letters)


def yes_prob(out) -> float:
    p = {"yes": 0.0, "no": 0.0}
    for cand in out.outputs[0].logprobs[0].values():
        tok = cand.decoded_token.strip().lower()
        if tok in p:
            p[tok] += math.exp(cand.logprob)
    return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] > 0 else 0.5


def main() -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(os.path.join(HS, "descriptions.jsonl")) as f:
        desc = {d["video_name"]: d for d in map(json.loads, f)}
    with open(os.path.join(ROOT, "probe_items", "avqa_val.jsonl")) as f:
        items = [it for it in map(json.loads, f) if it["meta"]["video_name"] in desc]
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            done = {r["item_id"] for r in csv.DictReader(f)}
    items = [it for it in items if it["item_id"] not in done]
    if LIMIT:
        items = items[:LIMIT]
    print(f"items to judge: {len(items):,} ({len(done):,} already done)", flush=True)
    if not items:
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    import torch
    llm = LLM(model=MODEL, max_model_len=4096, gpu_memory_utilization=0.9, enable_prefix_caching=True,
              tensor_parallel_size=torch.cuda.device_count(), seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    def chat(user: str) -> str:
        return tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True)

    fields = ["item_id"] + [f"{c}_{m}" for c in CONDS for m in ("n_correct", "n_cannot", "p_gold")] + \
             ["p_supported", "p_other_correct"]
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fout:
        w = csv.DictWriter(fout, fieldnames=fields)
        if new:
            w.writeheader()
        for c0 in range(0, len(items), CHUNK):
            chunk = items[c0: c0 + CHUNK]
            prompts, index = [], []
            for i, it in enumerate(chunk):
                d = desc[it["meta"]["video_name"]]
                ch, k = it["choices"], len(it["choices"])
                for cond in CONDS:
                    for r in range(k):
                        rot = [(r + j) % k for j in range(k)]
                        opts = "\n".join(f"{LETTERS[j]}. {ch[rot[j]]}" for j in range(k)) + f"\nE. {CANNOT}"
                        prompts.append(chat(f"{context(cond, d)}\n\nQuestion: {it['question']}\nOptions:\n{opts}\n"
                                            "Answer with the letter of the correct option only."))
                        index.append((i, cond, rot))
                both = context("both", d)
                for j, c in enumerate(ch):
                    prompts.append(chat(f"{both}\n\nQuestion: {it['question']}\nBased only on these descriptions, "
                                        f"is '{c}' a correct answer to the question? Answer yes or no."))
                    index.append((i, "support", j))
            outs = llm.generate(prompts, sp, use_tqdm=False)
            rows = [{"item_id": it["item_id"], **{f"{c}_{m}": 0 for c in CONDS for m in ("n_correct", "n_cannot")},
                     **{f"{c}_p_gold": 0.0 for c in CONDS}, "p_other_correct": 0.0} for it in chunk]
            for out, (i, cond, rot) in zip(outs, index):
                it = chunk[i]
                if cond == "support":
                    if rot == it["answer"]:
                        rows[i]["p_supported"] = round(yes_prob(out), 4)
                    else:
                        rows[i]["p_other_correct"] = max(rows[i]["p_other_correct"], round(yes_prob(out), 4))
                else:
                    k = len(rot)
                    probs = letter_probs(out, LETTERS[:k] + "E")
                    best = max(range(k + 1), key=lambda j: probs[j])
                    rows[i][f"{cond}_n_correct"] += int(best < k and rot[best] == it["answer"])
                    rows[i][f"{cond}_n_cannot"] += int(best == k)
                    rows[i][f"{cond}_p_gold"] += probs[rot.index(it["answer"])] / k
            for r in rows:
                for c in CONDS:
                    r[f"{c}_p_gold"] = round(r[f"{c}_p_gold"], 4)
                w.writerow(r)
            fout.flush()
            print(f"  {c0 + len(chunk)}/{len(items)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
