"""Qwen3-Omni-30B-A3B-Instruct through vLLM, used as a single-token scorer: the answer is read from the next-token
probabilities (a choice letter or yes / no), so the model cannot refuse or ramble. Greedy, temperature 0."""
import math

from media import SR

MODEL = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")
VIDEO_TAG = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_TAG = "<|audio_start|><|audio_pad|><|audio_end|>"
LETTERS = "ABCD"


def load(max_model_len: int, max_num_seqs: int, seed: int):
    import torch
    from vllm import LLM

    return LLM(model=MODEL, max_model_len=max_model_len, max_num_seqs=max_num_seqs, gpu_memory_utilization=0.9,
               tensor_parallel_size=torch.cuda.device_count(), limit_mm_per_prompt={"image": 0, "video": 1, "audio": 1},
               seed=seed)


def sampling():
    from vllm import SamplingParams

    return SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def request(user_text: str, media: dict) -> dict:
    """A vLLM request: media tags in front of the user text, then the chat template. media holds "video" (frames) and /
    or "audio" (waveform at SR)."""
    tags = (VIDEO_TAG if "video" in media else "") + (AUDIO_TAG if "audio" in media else "")
    prompt = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{tags}{user_text}<|im_end|>\n"
              "<|im_start|>assistant\n")
    mm = {}
    if "video" in media:
        mm["video"] = media["video"]
    if "audio" in media:
        mm["audio"] = (media["audio"], SR)
    return {"prompt": prompt, "multi_modal_data": mm} if mm else {"prompt": prompt}


def letter_probs(out, k: int) -> list[float]:
    """Probabilities of the first k letters among the top next tokens, renormalized (uniform if none appear)."""
    letters = LETTERS[:k]
    lp = {}
    for cand in out.outputs[0].logprobs[0].values():
        tok = cand.decoded_token.strip()
        if tok and tok in letters:
            lp[tok] = max(lp.get(tok, -math.inf), cand.logprob)
    vals = [math.exp(lp[L]) if L in lp else 0.0 for L in letters]
    s = sum(vals)
    return [v / s for v in vals] if s > 0 else [1.0 / k] * k


def yes_prob(out) -> float:
    """p(yes) / (p(yes) + p(no)) from the top next tokens; 0.5 if neither appears."""
    p = {"yes": 0.0, "no": 0.0}
    for cand in out.outputs[0].logprobs[0].values():
        tok = cand.decoded_token.strip().lower()
        if tok in p:
            p[tok] += math.exp(cand.logprob)
    return p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] > 0 else 0.5
