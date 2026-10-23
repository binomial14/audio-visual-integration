"""The seven 7B probes of the first study (transformers, bf16, one GPU). Each sees one input condition:

  qwen_text    Qwen2.5-7B-Instruct      question + choices only
  qwen_vl      Qwen2.5-VL-7B-Instruct   8 frames, no audio
  qwen_audio   Qwen2-Audio-7B-Instruct  audio, no frames
  omni_text    Qwen2.5-Omni-7B          question + choices only
  omni_vision  Qwen2.5-Omni-7B          8 frames, no audio
  omni_audio   Qwen2.5-Omni-7B          audio, no frames
  omni_av      Qwen2.5-Omni-7B          8 frames + audio

A question is scored from the next-token distribution after the assistant prefix, restricted to the choice letters
(softmax over the k letters), so there is no generation, parsing or refusal. All k cyclic orderings of the choices
form one batch.
"""
import numpy as np
import torch

from media import SR

LETTERS = "ABCD"
OMNI_SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
               "auditory and visual inputs, as well as generating text and speech.")
PROBES = {  # name: (model, uses frames, uses audio)
    "qwen_text": ("Qwen/Qwen2.5-7B-Instruct", False, False),
    "qwen_vl": ("Qwen/Qwen2.5-VL-7B-Instruct", True, False),
    "qwen_audio": ("Qwen/Qwen2-Audio-7B-Instruct", False, True),
    "omni_text": ("Qwen/Qwen2.5-Omni-7B", False, False),
    "omni_vision": ("Qwen/Qwen2.5-Omni-7B", True, False),
    "omni_audio": ("Qwen/Qwen2.5-Omni-7B", False, True),
    "omni_av": ("Qwen/Qwen2.5-Omni-7B", True, True),
}
# the condition sentence these probes put before the question (wording of the first study, kept for reproducibility)
PREFACE = {(False, False): "You can neither see nor hear the video; give your best guess.\n",
           (True, False): "You can see frames from the video but cannot hear its audio.\n",
           (False, True): "You can hear the video's audio but cannot see it.\n",
           (True, True): ""}


class Probe:
    def __init__(self, name: str):
        from transformers import (AutoModelForCausalLM, AutoProcessor, AutoTokenizer,
                                  Qwen2_5_VLForConditionalGeneration, Qwen2_5OmniForConditionalGeneration,
                                  Qwen2_5OmniProcessor, Qwen2AudioForConditionalGeneration)

        self.name = name
        self.model_name, self.use_video, self.use_audio = PROBES[name]
        kw = {"torch_dtype": torch.bfloat16, "device_map": "cuda"}
        if name == "qwen_text":
            self.proc = AutoTokenizer.from_pretrained(self.model_name)
            model, tok = AutoModelForCausalLM.from_pretrained(self.model_name, **kw), self.proc
        elif name == "qwen_vl":
            self.proc = AutoProcessor.from_pretrained(self.model_name)
            model, tok = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_name, **kw), self.proc.tokenizer
        elif name == "qwen_audio":
            self.proc = AutoProcessor.from_pretrained(self.model_name)
            model, tok = Qwen2AudioForConditionalGeneration.from_pretrained(self.model_name, **kw), self.proc.tokenizer
        else:
            self.proc = Qwen2_5OmniProcessor.from_pretrained(self.model_name)
            full = Qwen2_5OmniForConditionalGeneration.from_pretrained(self.model_name, **kw)
            full.disable_talker()
            model, tok = full.thinker, self.proc.tokenizer
        tok.padding_side = "left"
        self.letter_ids = []
        for L in LETTERS:
            ids = tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, (L, ids)
            self.letter_ids.append(ids[0])
        self.model = model.eval()

    def prompt_text(self, question: str, choices: list[str]) -> str:
        opts = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(choices))
        return (f"{PREFACE[(self.use_video, self.use_audio)]}{question}\n{opts}\n"
                "Answer with the option's letter from the given choices directly.")

    def inputs(self, sample: dict, rotations: list[list[int]]):
        it = sample["item"]
        texts = []
        for rot in rotations:
            p = self.prompt_text(it["question"], [it["choices"][j] for j in rot])
            if self.name == "qwen_text":
                msgs = [{"role": "user", "content": p}]
            elif self.name == "qwen_vl":
                msgs = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": p}]}]
            elif self.name == "qwen_audio":
                msgs = [{"role": "user", "content": [{"type": "audio", "audio_url": "clip"}, {"type": "text", "text": p}]}]
            else:
                content = ([{"type": "video", "video": "clip"}] if self.use_video else []) + \
                          ([{"type": "audio", "audio": "clip"}] if self.use_audio else []) + [{"type": "text", "text": p}]
                msgs = [{"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]},
                        {"role": "user", "content": content}]
            t = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            texts.append(t[0] if isinstance(t, list) else t)  # the Omni processor returns a one-element list
        n = len(texts)
        if self.name == "qwen_text":
            return self.proc(texts, return_tensors="pt", padding=True)
        if self.name == "qwen_vl":
            return self.proc(text=texts, videos=[sample["frames"]] * n, fps=[sample["fps"]] * n, padding=True,
                             return_tensors="pt")
        if self.name == "qwen_audio":
            return self.proc(text=texts, audio=[sample["audio"]] * n, sampling_rate=SR, padding=True,
                             return_tensors="pt")
        kw = {"text": texts, "padding": True, "return_tensors": "pt", "use_audio_in_video": False}
        if self.use_video:
            kw.update(videos=[sample["frames"]] * n, fps=sample["fps"])
        if self.use_audio:
            kw.update(audio=[sample["audio"]] * n, sampling_rate=SR)
        return self.proc(**kw)

    @torch.no_grad()
    def score(self, sample: dict) -> dict:
        """One row: n_correct over the k orderings, gold probability mean / min, and the pick and letter
        probabilities under the original order."""
        it = sample["item"]
        k = len(it["choices"])
        rotations = [[(r + j) % k for j in range(k)] for r in range(k)]  # rotation r shows choice (r+j)%k at slot j
        inputs = self.inputs(sample, rotations).to(self.model.device)
        for key in ("pixel_values_videos", "input_features", "pixel_values"):
            if key in inputs and inputs[key].dtype == torch.float32:
                inputs[key] = inputs[key].to(torch.bfloat16)
        logits = self.model(**inputs).logits[:, -1, :].float()
        probs = torch.softmax(logits[:, self.letter_ids[:k]], dim=-1).cpu().numpy()  # (k orderings, k slots)
        gold = it["answer"]
        p_gold = np.array([probs[r, rot.index(gold)] for r, rot in enumerate(rotations)])
        correct = np.array([rot[int(probs[r].argmax())] == gold for r, rot in enumerate(rotations)])
        return {"item_id": it["item_id"], "probe": self.name, "k": k, "n_correct": int(correct.sum()),
                "p_gold_mean": round(float(p_gold.mean()), 5), "p_gold_min": round(float(p_gold.min()), 5),
                "pred_orig": int(probs[0].argmax()), "probs_orig": "|".join(f"{p:.4f}" for p in probs[0])}
