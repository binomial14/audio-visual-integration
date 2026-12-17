"""Qwen2.5-Omni-7B and Qwen3-Omni-30B-A3B-Instruct thinkers through transformers (bf16, SDPA), greedy generation.

Backend interface used by run.py (a new model = a new class with these members):
  name, model_id, revision           identification for the config
  run_group(texts, setting, media, max_new, reuse, order_batch, verify_tokens) -> (per-order list, group dict)
      texts: the user text of each option order (same item and setting); media: {"video": (T,C,H,W) uint8 tensor,
      "audio": float32 waveform at 16 kHz, "vfps": float}; k = number of options, 0 for yes / no. Per order: generated
      text, first-step letter probabilities (p(yes), p(no) for k = 0); group: token counts, timings, peak memory.

Media reuse (reuse=True). All orders of one item and setting share a prefix: system turn, the media, the input line
and the question. The full prompts are tokenized as plain text; their longest common token prefix marks the split,
and each order's suffix (its options, the answer line and the assistant header) is the rest. The prefix, media
included, is run once; its KV cache is copied for each batch of orders (orders with equal suffix length, up to
order_batch at a time) and the suffixes plus the greedy answers are run on top. Both thinkers compute TMRoPE positions
once and continue later positions as cache_position + rope_deltas (transformers 4.57.1, Qwen2_5Omni / Qwen3OmniMoe
ThinkerForConditionalGeneration.forward), so the suffix positions equal those of a full prefill; rope_deltas is reset
to the prefix's value before each batch. reuse=False runs every order alone with its full prompt and media (the
reference; run.py --check-noreuse compares the two). verify_tokens: also run the processor on every order's full prompt
and check that its ids equal prefix + suffix.

Media layout: av = video with its own audio interleaved on one time axis (use_audio_in_video=True, the native layout);
v = the same frames, no audio; a = the same waveform, no frames; t = no media. Items whose audio is one or more separate
files (media["audios"], e.g. AV-Odyssey) use the separate layout in av: the video, then one audio entry per file, no
interleaving; a gets the audio entries alone. Frame resizing: Qwen2.5 keeps the
448x252 frames (a multiple of its 28 px grid, do_resize=False); Qwen3 lets its processor resize them to its 32 px
grid (as trials/media_mask/mm.py). The model loading follows the four-ball handoff adapters
(src/models/qwen{25,3}_binding.py: the thinker alone, the checkpoint's thinker_config). adapter: a LoRA adapter
directory (peft) for the thinker, merged into its weights after loading. answer_prefix: text the assistant turn starts
with (teacher-forced), e.g. "Answer:" so that a model trained to reason first answers directly; the generation and
the first-step letter probabilities then follow the prefix.

Audio length. Both processors pass audio through transformers' WhisperFeatureExtractor, which by default truncates to
its n_samples = chunk_length x 16 kHz: Qwen3-Omni's preprocessor config sets no chunk_length, so the default 30 s
applies (390 audio tokens); Qwen2.5-Omni's sets chunk_length 300 (and its processor forces padding to max_length, so
every clip is padded to 300 s of features, later dropped by feature_attention_mask). Neither is a limit of the audio
encoders, which work in fixed windows (n_window) over any length. Here the processor gets truncation=False and
max_length = the waveform's length, so the whole waveform is used; audio_max_s > 0 cuts it to that many seconds
first. The binding limit is the thinker's context: Qwen2.5 32,768 positions (~21 min of audio at 25 tokens/s with 16
frames), Qwen3 65,536 (~80 min at ~13 tokens/s); a prompt longer than max_positions is refused with ValueError. Each
group records audio_s_used (from feature_attention_mask, 100 feature frames per second).

Memory: the order batch is capped so that its copies of the prefix KV cache fit in 70% of the free GPU memory
(order_batch_used)."""
from __future__ import annotations

import copy
import time

MODELS = {
    "qwen25": {"model_id": "Qwen/Qwen2.5-Omni-7B", "revision": "ae9e1690543ffd5c0221dc27f79834d0294cba00",
               "thinker": "Qwen2_5OmniThinkerForConditionalGeneration", "processor": "Qwen2_5OmniProcessor",
               "resize": False},
    "qwen3": {"model_id": "Qwen/Qwen3-Omni-30B-A3B-Instruct", "revision": "26291f793822fb6be9555850f06dfe95f2d7e695",
              "thinker": "Qwen3OmniMoeThinkerForConditionalGeneration", "processor": "Qwen3OmniMoeProcessor",
              "resize": True},
}
# Qwen's default Omni system prompt (also cv_final src/models/qwen_omni.py SYSTEM); the same for every setting.
SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
          "auditory and visual inputs, as well as generating text and speech.")
LETTERS = "ABCDEFGH"


def _lcp(seqs: list[list[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        if any(s[i] != seqs[0][i] for s in seqs[1:]):
            return i
    return n


class QwenOmniHF:
    def __init__(self, name: str, device_map: str = "gpu", max_letters: int = 5, audio_max_s: float = 0.0,
                 adapter: str = "", answer_prefix: str = ""):
        import torch
        import transformers

        self.torch = torch
        spec = MODELS[name]
        self.name, self.model_id, self.revision, self.resize = name, spec["model_id"], spec["revision"], spec["resize"]
        self.audio_max_s = audio_max_s
        if device_map == "gpu":
            dm, extra = {"": 0}, {}
        else:  # fill the GPU to 85%, spill the rest to CPU RAM (as the four-ball runs)
            gb = int(torch.cuda.get_device_properties(0).total_memory / 2 ** 30 * 0.85)
            dm, extra = "auto", {"max_memory": {0: f"{gb}GiB", "cpu": "100GiB"}}
        cfg = transformers.AutoConfig.from_pretrained(self.model_id, revision=self.revision, local_files_only=True)
        thinker = getattr(transformers, spec["thinker"])
        self.model = thinker.from_pretrained(self.model_id, config=cfg.thinker_config, revision=self.revision,
                                             local_files_only=True, torch_dtype=torch.bfloat16, device_map=dm,
                                             attn_implementation="sdpa", **extra).eval()
        self.adapter = adapter
        self.answer_prefix = answer_prefix  # teacher-forced start of the assistant turn (e.g. "Answer:")
        if adapter:  # a LoRA adapter on the thinker (e.g. avgen_train), merged into the weights for inference
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter).merge_and_unload().eval()
        pkw = {"use_fast": True} if name == "qwen25" else {}
        self.proc = getattr(transformers, spec["processor"]).from_pretrained(
            self.model_id, revision=self.revision, local_files_only=True, **pkw)
        tok = self.tok = self.proc.tokenizer
        self.eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]
        assert all(isinstance(i, int) and i != tok.unk_token_id for i in self.eos), self.eos
        self.aud_id = tok.convert_tokens_to_ids(self.proc.audio_token)
        self.vid_id = tok.convert_tokens_to_ids(self.proc.video_token)
        self.letter_ids, self.space_ids = [], []
        for L in LETTERS[:max_letters]:
            a, b = tok.encode(L, add_special_tokens=False), tok.encode(" " + L, add_special_tokens=False)
            assert len(a) == 1 and len(b) == 1, (L, a, b)
            self.letter_ids.append(a[0])
            self.space_ids.append(b[0])
        self.yn_ids = [sorted({tok.encode(w, add_special_tokens=False)[0] for w in (v, v.capitalize(), " " + v,
                                                                                    " " + v.capitalize())})
                       for v in ("yes", "no")]
        # only the last position's logits are used: slice before lm_head (full-sequence logits of long prompts are GBs)
        self.model.lm_head.register_forward_pre_hook(lambda m, a: (a[0][:, -1:, :],) + tuple(a[1:]))
        self.device = next(p.device for p in self.model.parameters() if p.device.type == "cuda")
        self.versions = {"transformers": transformers.__version__, "torch": torch.__version__}
        self.max_positions = int(cfg.thinker_config.text_config.max_position_embeddings)
        self.sr = int(self.proc.feature_extractor.sampling_rate)

    # ------------------------------------------------------------------------------------------------ inputs
    def render(self, user_text: str, setting: str, n_sep: int = 0) -> str:
        """n_sep > 0: the item's audio is n_sep separate files (not the video's track): one audio entry each, after
        the video in av (separate layout, no interleaving)."""
        content = []
        if setting in ("av", "v"):
            content.append({"type": "video", "video": "clip.mp4"})
        if setting == "a" or (setting == "av" and n_sep):
            content += [{"type": "audio", "audio": f"clip{j}.wav"} for j in range(max(1, n_sep))]
        content.append({"type": "text", "text": user_text})
        conv = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]}, {"role": "user", "content": content}]
        t = self.proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        return (t[0] if isinstance(t, list) else t) + self.answer_prefix

    def process(self, rendered: str, setting: str, media: dict | None) -> dict:
        kw = dict(text=[rendered], return_tensors="pt", padding=False)
        sep = bool(media and media.get("audios"))
        if setting in ("av", "a"):
            audios = media["audios"] if sep else [media["audio"]]
            if self.audio_max_s > 0:
                audios = [a[: int(self.audio_max_s * self.sr)] for a in audios]
            kw["audio"] = audios
            # no truncation to the feature extractor's chunk_length (30 s Qwen3, 300 s Qwen2.5); see module docstring
            kw["audio_kwargs"] = {"truncation": False, "max_length": max(len(a) for a in audios)}
        if setting in ("av", "v"):
            kw.update(videos=[media["video"]], fps=media["vfps"], do_sample_frames=False)
            if not self.resize:
                kw["do_resize"] = False
        if setting != "t":
            kw["use_audio_in_video"] = setting == "av" and not sep
        return self.proc(**kw)

    def _place(self, inp: dict) -> dict:
        torch = self.torch
        return {k: (v.to(self.device, dtype=self.model.dtype) if v.is_floating_point() else v.to(self.device))
                if torch.is_tensor(v) else v for k, v in inp.items()}

    # ------------------------------------------------------------------------------------------------ decoding
    def _greedy(self, first_logits, cache, start: int, max_new: int, k: int) -> list[dict]:
        """Greedy continuation for a batch whose last prompt logits are first_logits (b, V); cache holds start
        positions. Returns per row: token ids, letter probabilities at step 1, letter mass."""
        torch = self.torch
        p = first_logits.float().softmax(-1)
        if k == 0:  # yes / no: p over the yes and no tokens (with and without leading space / capital)
            tot = torch.stack([p[:, ids].sum(-1) for ids in self.yn_ids], -1).double()
        else:
            tot = p[:, self.letter_ids[:k]].double() + p[:, self.space_ids[:k]].double()
        mass = tot.sum(-1)
        lp = tot / mass.clamp_min(1e-30).unsqueeze(-1)
        b = first_logits.shape[0]
        nxt = first_logits.argmax(-1)
        toks = [[] for _ in range(b)]
        done = torch.zeros(b, dtype=torch.bool, device=nxt.device)
        eos = torch.tensor(self.eos, device=nxt.device)
        pos = start
        for step in range(max_new):
            for r in range(b):
                if not done[r]:
                    toks[r].append(int(nxt[r]))
            done |= torch.isin(nxt, eos)
            if bool(done.all()) or step == max_new - 1:
                break
            with torch.inference_mode():
                out = self.model(input_ids=nxt[:, None], attention_mask=torch.ones(b, pos + 1, dtype=torch.long,
                                                                                    device=nxt.device),
                                 past_key_values=cache, cache_position=torch.tensor([pos], device=nxt.device),
                                 use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(-1)
            pos += 1
        res = []
        for r in range(b):
            t = toks[r]
            stop = next((i for i, x in enumerate(t) if x in self.eos), None)
            res.append({"gen_ids": t if stop is None else t[:stop], "hit_max": stop is None,
                        "n_gen": len(t) if stop is None else stop,
                        "letter_p": [round(float(x), 5) for x in lp[r]], "letter_mass": round(float(mass[r]), 5),
                        "first_token": self.tok.decode([t[0]]) if t else ""})
        return res

    def _audio_s(self, inp: dict) -> float:
        """Seconds of audio the processor kept (feature frames, 100 per second); 0 without audio."""
        m = inp.get("feature_attention_mask")
        return round(float(m.sum()) / 100.0, 2) if m is not None else 0.0

    def _check_len(self, n: int) -> None:
        if n > self.max_positions:
            raise ValueError(f"prompt + answer of {n} tokens exceeds the context ({self.max_positions})")

    def _cache_bytes(self, cache) -> int:
        """Bytes of a DynamicCache (keys and values of every layer)."""
        torch = self.torch
        return sum(t.numel() * t.element_size() for t in self._cache_tensors(cache) if torch.is_tensor(t))

    @staticmethod
    def _cache_tensors(cache):
        if hasattr(cache, "layers"):  # transformers >= 4.56
            for layer in cache.layers:
                yield getattr(layer, "keys", None)
                yield getattr(layer, "values", None)
        else:
            yield from getattr(cache, "key_cache", [])
            yield from getattr(cache, "value_cache", [])

    def run_group(self, texts: list[str], setting: str, media: dict | None, k: int, max_new: int, reuse: bool,
                  order_batch: int, verify_tokens: bool = False) -> tuple[list[dict], dict]:
        torch = self.torch
        dev = self.device
        sync = torch.cuda.synchronize
        torch.cuda.reset_peak_memory_stats()
        n_sep = len(media["audios"]) if media and media.get("audios") else 0
        rendered = [self.render(t, setting, n_sep) for t in texts]
        uav = setting == "av" and not n_sep
        res: list[dict | None] = [None] * len(texts)
        grp = {"setting": setting, "reuse": reuse}
        t0 = time.monotonic()
        if not reuse:
            t_proc = t_run = 0.0
            for i, r in enumerate(rendered):
                a = time.monotonic()
                inp = self.process(r, setting, media)
                ids = inp["input_ids"]
                if i == 0:
                    grp.update(n_tok=int(ids.shape[1]), n_aud=int((ids[0] == self.aud_id).sum()),
                               n_vid=int((ids[0] == self.vid_id).sum()), audio_s_used=self._audio_s(inp))
                    self._check_len(int(ids.shape[1]) + max_new)
                placed = self._place(inp)
                sync()
                b = time.monotonic()
                n = ids.shape[1]
                with torch.inference_mode():
                    out = self.model(**placed, use_cache=True, use_audio_in_video=uav,
                                     cache_position=torch.arange(n, device=dev))
                res[i] = self._greedy(out.logits[:, -1, :], out.past_key_values, n, max_new, k)[0]
                sync()
                t_proc += b - a
                t_run += time.monotonic() - b
            grp.update(t_proc=round(t_proc, 3), t_prefill=0.0, t_orders=round(t_run, 3))
        else:
            plain = [self.tok(r, add_special_tokens=False)["input_ids"] for r in rendered]
            L = min(_lcp(plain), min(len(p) for p in plain) - 1)
            suffixes = [p[L:] for p in plain]
            inp = self.process(rendered[0], setting, media)
            ids0 = inp["input_ids"][0].tolist()
            s0 = suffixes[0]
            if ids0[-len(s0):] != s0:
                raise RuntimeError("processor ids do not end with the plain-text suffix")
            P = len(ids0) - len(s0)
            prefix = inp["input_ids"][:, :P]
            grp.update(n_tok=len(ids0), n_prefix=P, n_aud=ids0.count(self.aud_id), n_vid=ids0.count(self.vid_id),
                       n_suffix=sorted({len(s) for s in suffixes}), audio_s_used=self._audio_s(inp))
            self._check_len(len(ids0) + max_new)
            if verify_tokens:
                ok = all(self.process(r, setting, media)["input_ids"][0].tolist() == ids0[:P] + s
                         for r, s in zip(rendered, suffixes))
                grp["tok_ok"] = ok
                if not ok:
                    raise RuntimeError("prefix + suffix ids differ from the processor's full prompt ids")
            pin = dict(inp)
            pin["input_ids"], pin["attention_mask"] = prefix, inp["attention_mask"][:, :P]
            placed = self._place(pin)
            sync()
            t1 = time.monotonic()
            with torch.inference_mode():
                out = self.model(**placed, use_cache=True, use_audio_in_video=uav,
                                 cache_position=torch.arange(P, device=dev))
            pcache, deltas = out.past_key_values, self.model.rope_deltas.clone()
            del out
            sync()
            t2 = time.monotonic()
            free = torch.cuda.mem_get_info(dev)[0]
            per_copy = self._cache_bytes(pcache) * (1 + (max(len(s) for s in suffixes) + max_new) / P)
            ob = max(1, min(order_batch, int(0.7 * free / max(per_copy, 1))))
            grp["order_batch_used"] = ob
            by_len: dict[int, list[int]] = {}
            for i, s in enumerate(suffixes):
                by_len.setdefault(len(s), []).append(i)
            for S, idx in by_len.items():
                for c in range(0, len(idx), ob):
                    chunk = idx[c:c + ob]
                    b = len(chunk)
                    cache = copy.deepcopy(pcache)
                    if b > 1:
                        cache.batch_repeat_interleave(b)
                    self.model.rope_deltas = deltas
                    suf = torch.tensor([suffixes[i] for i in chunk], device=dev)
                    with torch.inference_mode():
                        o = self.model(input_ids=suf, attention_mask=torch.ones(b, P + S, dtype=torch.long, device=dev),
                                       past_key_values=cache, cache_position=torch.arange(P, P + S, device=dev),
                                       use_cache=True)
                    for i, r in zip(chunk, self._greedy(o.logits[:, -1, :], o.past_key_values, P + S, max_new, k)):
                        res[i] = r
                    del cache, o
            sync()
            grp.update(t_proc=round(t1 - t0, 3), t_prefill=round(t2 - t1, 3), t_orders=round(time.monotonic() - t2, 3))
        grp["mem_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        for r in res:
            r["gen"] = self.tok.decode(r.pop("gen_ids"), skip_special_tokens=True)
        grp["rendered0"] = rendered[0]
        return res, grp
