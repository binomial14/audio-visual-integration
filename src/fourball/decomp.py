#!/usr/bin/env python3
"""Four-ball decomposition: one model, 160 clips, every input condition of the report's four-ball table.

For each clip, read deterministic option probabilities (softmax over the A-D letter logits, p("X") + p(" X"),
renormalised over A-D, averaged over the 4 cyclic option orders) under these conditions:
  1     direct: audio + video, original question
  2_A   audio only (video removed): which sound is the bark            -> P_A(j)      (per soundtrack)
  2_V   video only (audio removed): what colour lands j-th, j = 1..4   -> P_V(j, c)   (per video)
  2b_A, 2b_V   the same two sub-queries with audio + video present     (per clip)
  3a/3b/3c/3d  describe, then answer (one greedy generation; then teacher-force "Answer:" and read A-D)
  4a    oracle description text only (no media);  4b  the same text plus the clip
The composed conditions 2 / 2b (p_comp(y) = sum_j P_A(j) P_V(j, y)) are computed afterwards by analyze.py.
Rows are appended per (condition, item, sub-query) group, so a preempted or requeued job resumes where it stopped.

External dependency (not in this repo): the four-ball MCQ v3 evaluation bundle `qwen_binding_mcq` from a teammate
(kodmas). The 160 clips were rendered with the teammate's Unity pipeline (branch origin/synthesis, folder
synthetic_video/); the bundle adds the dataset (dataset/qa.jsonl + media, sha256-checked here), pinned Python packages
(packages/, transformers 4.57.1), the model snapshot records (runtime/*.json, cache/huggingface) and the code imported
here: src.models.qwen25_binding / qwen3_binding (model loaders) and src.evaluation.mcq_protocol (prompt format, letter
token ids). It runs inside the teammate's container, synthetic_video/containers/unity-runtime.sif (build recipe in
synthetic_video/hpc/ and docs/TEAM_HANDOFF.md on origin/synthesis). This file reproduces the bundle's input pipeline
(qwen_omni_utils.process_mm_info, 10 fps, max_pixels 100352, do_resize=False; see its probe_binding.prepare).

Usage (inside the container, from the repo root; one process per shard, all shards may share one GPU):
  singularity exec --nv --cleanenv --bind <scratch> --bind <repo> $FOURBALL_HANDOFF/../synthetic_video/containers/unity-runtime.sif \
    env HF_HOME=$FOURBALL_HANDOFF/cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python3 -I src/fourball/decomp.py --handoff $FOURBALL_HANDOFF --model qwen25 --output_dir <run_dir>/qwen25 \
      [--shard i --nshards N] [--part p --nparts P] [--clips id1,id2] [--device-map auto  (Qwen3 on one GPU)]
Run it as a script, not with -m: the bundle's code is the package `src` on its own root, which must not be shadowed
by this repo's src/.
--handoff defaults to $FOURBALL_HANDOFF (the bundle's root folder, holding dataset/, packages/, runtime/, src/).

Output in --output_dir: config.json (resolved settings), rows_<tag>.jsonl (one row per group: p averaged over the 4
orders, p_by_order, letter mass, token counts, media hashes; *_gen rows hold the generated description and its parse).
analyze.py reads <run_dir>/<model>/rows_*.jsonl for model in qwen25, qwen3.

Original code of this project (2026-11-23 trial fourball_decomp, runs 20261123-1818-fbd-q25 and 20261123-1829-fbd-q3);
moved into the repo on 2026-12-22 with paths taken from arguments / the environment, logic unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import site
import socket
import sys
import time

COLORS = ['red', 'blue', 'green', 'yellow']
SLOTS = ['the 1st sound', 'the 2nd sound', 'the 3rd sound', 'the 4th sound']  # as in the handoff's P3 probe
ORDINALS = ['first', 'second', 'third', 'fourth']
SYSTEM = 'You are a helpful assistant.'  # one system prompt for every condition (only media/instructions change)
Q = 'What color is the ball that first lands when the bark is heard?'  # original question (qa.jsonl)
QA = 'The recording has four short sounds: one dog bark and three beeps. Which sound is the dog bark?'  # P3 wording
QV = 'What color is the ball that lands {}?'
DESC = {
    '3a': ('Before you answer, describe the clip using exactly this format:\n'
           'Landing order: <the colors of the four balls, in the order they land>\n'
           'Sounds: <the four sounds, in order, each written as bark or beep>\n'
           'Answer: <one letter: A, B, C, or D>'),
    '3b': ('Before you answer, describe the clip using exactly this format:\n'
           'Sounds: <the four sounds, in order, each written as bark or beep>\n'
           'Landing order: <the colors of the four balls, in the order they land>\n'
           'Answer: <one letter: A, B, C, or D>'),
    '3c': ('Before you answer, state which sound is the bark using exactly this format:\n'
           'Bark: <1st, 2nd, 3rd, or 4th> sound\n'
           'Answer: <one letter: A, B, C, or D>'),
    '3d': ('Describe what you see and hear in the video, then answer the question. '
           'End with a final line of the form:\nAnswer: <one letter: A, B, C, or D>'),
}
MAX_NEW = {'3a': 96, '3b': 96, '3c': 64, '3d': 384}
GEN_VARIANTS = ['3a', '3b', '3c', '3d']


def rot(seq: list, k: int) -> list:
    return list(seq[k:]) + list(seq[:k])


def body(question: str, choices: list[str]) -> str:
    return '\n'.join([question] + [f'{L}. {c}' for L, c in zip('ABCD', choices)])


REPLY = 'Reply with only one letter: A, B, C, or D.'  # as mcq_protocol.prompt_text


def mcq(question: str, choices: list[str]) -> str:
    return body(question, choices) + '\n' + REPLY


def oracle_text(o: list[str], s: int) -> str:
    sounds = ['bark' if j == s else 'beep' for j in range(4)]
    return f'The balls land in this order: {", ".join(o)}. The four sounds are: {", ".join(sounds)}.'


# ----------------------------------------------------------------------------------------------- parsing
COLOR_RE = re.compile(r'\b(red|blue|green|yellow)\b', re.I)
ORD_RE = re.compile(r'\b(1st|2nd|3rd|4th|first|second|third|fourth|last|final)\b', re.I)
ORD_MAP = {'1st': 0, 'first': 0, '2nd': 1, 'second': 1, '3rd': 2, 'third': 2, '4th': 3, 'fourth': 3, 'last': 3, 'final': 3}
ANSWER_RE = re.compile(r'[Aa]nswer\s*:\s*\**\s*\(?([ABCD])\b')


BARE_RE = re.compile(r'^\s*\**\(?([ABCD])\)?\.?\**\s*$')


def parse_answer(text: str) -> str | None:
    """'Answer: X' (last one); otherwise a final line that is only a letter."""
    m = ANSWER_RE.findall(text)
    if m:
        return m[-1]
    lines = [x for x in text.strip().split('\n') if x.strip()]
    b = BARE_RE.match(lines[-1]) if lines else None
    return b.group(1) if b else None


def parse_struct(text: str) -> dict:
    """Fixed-format describe-then-answer output -> stated landing order, bark slot, answer letter.
    *_status: 'ok', 'missing' (no such line) or 'invalid' (line present, not 4 distinct colours / not exactly one bark)."""
    out = {'o_hat': None, 's_hat': None, 'answer': parse_answer(text), 'o_status': 'missing', 's_status': 'missing'}
    m = re.search(r'landing order\s*:\s*([^\n]*)', text, re.I)
    if m:
        cols = [c.lower() for c in COLOR_RE.findall(m.group(1))]
        out['o_raw'] = m.group(1).strip()
        if len(cols) == 4 and len(set(cols)) == 4:
            out['o_hat'], out['o_status'] = cols, 'ok'
        else:
            out['o_status'] = 'invalid'
    m = re.search(r'sounds\s*:\s*([^\n]*)', text, re.I)
    if m:
        snd = [w.lower() for w in re.findall(r'\b(bark|beep)s?\b', m.group(1), re.I)]
        out['s_raw'] = m.group(1).strip()
        if len(snd) == 4 and snd.count('bark') == 1:
            out['s_hat'], out['s_status'] = snd.index('bark'), 'ok'
        else:
            out['s_status'] = 'invalid'
    m = re.search(r'^\s*bark\s*:\s*([^\n]*)', text, re.I | re.M)
    if m:
        out['s_raw'] = m.group(1).strip()
        o = ORD_RE.findall(m.group(1)) or re.findall(r'\b([1-4])\b', m.group(1))
        if o:
            w = o[0].lower()
            out['s_hat'], out['s_status'] = (ORD_MAP[w] if w in ORD_MAP else int(w) - 1), 'ok'
        else:
            out['s_status'] = 'invalid'
    return out


LAND_RE = re.compile(r'\b(land\w*|fall\w*|fell|drop\w*|hit\w*|bounc\w*|touch\w*|reach\w*|roll\w*|follow\w*)\b', re.I)


def parse_free(text: str) -> dict:
    """Keyword parse of a free description (3d). Heuristic; its reliability is hand-checked on 20 items.
    Landing order: colours in order of first mention within sentences that have a landing verb.
    Bark slot: the first ordinal word in a sentence that mentions a bark."""
    m = re.search(r'[Aa]nswer\s*:', text)
    desc = text[:m.start()] if m else text
    sents = [x for x in re.split(r'(?<=[.!?;\n])\s*', desc) if x.strip()]
    cols = []
    for sent in sents:
        if LAND_RE.search(sent):
            for c in COLOR_RE.findall(sent):
                if c.lower() not in cols:
                    cols.append(c.lower())
    s_kw = None
    for sent in sents:
        if re.search(r'\bbark', sent, re.I):
            o = ORD_RE.findall(sent)
            if o:
                s_kw = ORD_MAP[o[0].lower()]
                break
    return {'mentions_order': len(cols) >= 2, 'o_kw': cols if len(cols) == 4 else None, 'o_kw_partial': cols,
            'mentions_bark': bool(re.search(r'\bbark', desc, re.I)), 's_kw': s_kw, 'answer': parse_answer(text)}


def tf_prefix(gen: str) -> str:
    """Generated description up to and including 'Answer:' (its own answer letter is dropped)."""
    m = re.search(r'[Aa]nswer\s*:', gen)
    if m:
        return gen[:m.end()]
    lines = gen.rstrip().split('\n')
    if lines and BARE_RE.match(lines[-1]):  # drop a bare final answer letter before asking again
        lines = lines[:-1]
    return '\n'.join(lines).rstrip() + '\nAnswer:'


# ----------------------------------------------------------------------------------------------- data
def load_clips(ds: Path, verify_sha: bool) -> list[dict]:
    items = [json.loads(line) for line in (ds / 'qa.jsonl').read_text().splitlines()]
    order: dict[str, dict[int, str]] = defaultdict(dict)
    for it in items:
        if it['choices'] != COLORS or it['question'] != Q:
            raise ValueError('unexpected choices/question')
        slot = it['evidence']['audio_event_slot']
        if int(it['evidence']['actor_id'].split('_')[1]) != slot:
            raise ValueError('actor index != landing slot')
        order[it['video_id']][slot] = it['answer']
    clips = []
    for it in items:
        o = [order[it['video_id']][j] for j in range(4)]
        s = it['evidence']['audio_event_slot']
        assert sorted(o) == sorted(COLORS) and o[s] == it['answer']
        path = ds / it['media']
        if verify_sha and hashlib.sha256(path.read_bytes()).hexdigest() != it['sha256']:
            raise ValueError(f'sha mismatch {path}')
        clips.append(dict(id=it['id'], world=it['family_id'], video_id=it['video_id'], audio_id=it['audio_id'],
                          s=s, o=o, y=it['answer'], media=path, split=it['split']))
    cells = {(c['world'], c['video_id'], c['s']) for c in clips}
    if len(cells) != 160 or len({c['world'] for c in clips}) != 10:
        raise ValueError('design is not 10 x 4 x 4 fully crossed')
    return clips


# ----------------------------------------------------------------------------------------------- handoff bundle
def handoff_adapter(handoff: Path, model: str):
    """Put the bundle's pinned packages and root first on sys.path and import its model loader
    (src.models.qwen25_binding or qwen3_binding)."""
    import importlib
    loaded = sys.modules.get('src')
    if loaded is not None and Path(getattr(loaded, '__file__', '') or '').resolve().parent.parent != handoff.resolve():
        raise RuntimeError('a different package named src is already imported; run this file as a script (python3 -I '
                           'src/fourball/<file>.py), not with -m, so the bundle\'s src package can be imported')
    pk = str(handoff / 'packages')
    site.addsitedir(pk)
    sys.path[:] = [pk, str(handoff)] + [p for p in sys.path if p not in (pk, str(handoff))]
    return importlib.import_module(f'src.models.{model}_binding')


def model_snapshot(handoff: Path, model: str) -> dict:
    """Pinned model snapshot record of the bundle (path and revision)."""
    snap = json.loads((handoff / 'runtime' / ('model_snapshots.json' if model == 'qwen25' else 'qwen3_snapshot.json')).read_text())
    return snap['qwen25'] if model == 'qwen25' else snap


# ----------------------------------------------------------------------------------------------- model
class Runner:
    def __init__(self, args, adapter):
        import torch
        from src.evaluation.mcq_protocol import choice_token_ids
        self.torch = torch
        self.adapter = adapter
        self.fps, self.max_pixels = args.fps, args.max_pixels
        if args.device_map == 'gpu':
            mk = {'torch_dtype': torch.bfloat16, 'device_map': {'': 0}, 'attn_implementation': 'sdpa'}
        else:  # as probe_binding: fill the GPU to 85%, spill the rest to CPU RAM
            mm = {0: f'{int(torch.cuda.get_device_properties(0).total_memory / 2**30 * .85)}GiB', 'cpu': '100GiB'}
            mk = {'torch_dtype': torch.bfloat16, 'device_map': 'auto', 'attn_implementation': 'sdpa', 'max_memory': mm}
        self.model, self.processor = adapter.load(args.model_path, None, True, mk)
        self.device_map = sorted({str(v) for v in getattr(self.model, 'hf_device_map', {'': 'cuda:0'}).values()})
        tok = self.processor.tokenizer
        tok.padding_side = 'left'
        self.tok = tok
        self.letter_ids = choice_token_ids(tok)
        self.space_ids = []
        for L in 'ABCD':
            e = tok.encode(' ' + L, add_special_tokens=False)
            if len(e) != 1:
                raise ValueError(f'" {L}" is not one token')
            self.space_ids.append(e[0])
        self.eos_ids = [tok.convert_tokens_to_ids('<|im_end|>'), tok.convert_tokens_to_ids('<|endoftext|>')]
        assert all(isinstance(i, int) and i != tok.unk_token_id for i in self.eos_ids), self.eos_ids
        self.aud_id = tok.convert_tokens_to_ids(self.processor.audio_token)
        self.vid_id = tok.convert_tokens_to_ids(self.processor.video_token)
        # Only the last position's logits are needed (scoring and greedy decoding): slice before lm_head.
        self.model.lm_head.register_forward_pre_hook(lambda mod, a: (a[0][:, -1:, :],) + tuple(a[1:]))
        self.device = next(p.device for p in self.model.parameters() if p.device.type == 'cuda')

    def decode(self, path: Path, with_audio: bool):
        from qwen_omni_utils import process_mm_info
        conv = [{'role': 'user', 'content': [{'type': 'video', 'video': str(path), 'fps': self.fps,
                                             'max_pixels': self.max_pixels, 'min_pixels': 4 * 32 * 32}]}]
        audios, _, videos, vk = process_mm_info(conv, use_audio_in_video=with_audio, return_video_kwargs=True,
                                                image_patch_size=self.adapter.PATCH_SIZE)
        import numpy as np
        audio = None
        if with_audio:
            if audios is None or len(audios) != 1 or np.max(np.abs(audios[0])) < .001:
                raise ValueError('missing or silent audio')
            audio = np.asarray(audios[0], dtype=np.float32)
        if videos is None or len(videos) != 1 or videos[0].shape[0] < 4:
            raise ValueError('missing video')
        video = videos[0]
        media = {'video': video, 'audio': audio, 'vfps': float(vk['fps'][0]),
                 'video_sha': hashlib.sha256(video.cpu().contiguous().numpy().tobytes()).hexdigest()[:16],
                 'audio_sha': hashlib.sha256(audio.tobytes()).hexdigest()[:16] if audio is not None else None,
                 'frames': int(video.shape[0]), 'frame_hw': list(video.shape[-2:]),
                 'audio_samples': len(audio) if audio is not None else 0}
        return media

    def render(self, user_text: str, mode: str, prefix: str = '') -> str:
        content = []
        if mode in ('av', 'v'):
            content.append({'type': 'video', 'video': 'clip.mp4'})
        elif mode == 'a':
            content.append({'type': 'audio', 'audio': 'clip.wav'})
        content.append({'type': 'text', 'text': user_text})
        conv = [{'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]}, {'role': 'user', 'content': content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        text = text[0] if isinstance(text, list) else text
        return text + prefix

    def inputs(self, texts: list[str], mode: str, media: dict | None):
        n = len(texts)
        kw = dict(text=texts, return_tensors='pt', padding=True)
        if mode in ('av', 'a'):
            kw['audio'] = [media['audio']] * n
        if mode in ('av', 'v'):
            kw.update(videos=[media['video']] * n, fps=media['vfps'], do_sample_frames=False, do_resize=False)
        if mode != 't':
            kw['use_audio_in_video'] = mode == 'av'
        inp = self.processor(**kw)
        ids = inp['input_ids']
        info = {'n_tok': int(inp['attention_mask'][0].sum()), 'n_aud': int((ids[0] == self.aud_id).sum()),
                'n_vid': int((ids[0] == self.vid_id).sum()), 'padded': bool((inp['attention_mask'] == 0).any())}
        placed = {k: (v.to(self.device, dtype=self.model.dtype) if v.is_floating_point() else v.to(self.device))
                  if hasattr(v, 'to') else v for k, v in inp.items()}
        return placed, info

    def score(self, texts: list[str], mode: str, media: dict | None) -> tuple[list[dict], dict]:
        """One forward per text; per text, p over A-D (letter with or without leading space)."""
        torch = self.torch
        res = []
        for text in texts:  # one prompt per forward (batched bf16 differed by up to 0.06 in p in the smoke)
            placed, info = self.inputs([text], mode, media)
            with torch.inference_mode():
                out = self.model(**placed, use_audio_in_video=(mode == 'av'))
            p = out.logits[0, -1, :].float().softmax(-1)
            pu = p[self.letter_ids].double()
            ps = p[self.space_ids].double()
            tot = pu + ps
            res.append({'p': (tot / tot.sum()).tolist(), 'mass_letter': float(pu.sum()), 'mass_space_letter': float(ps.sum())})
        return res, info

    def generate(self, text: str, mode: str, media: dict | None, max_new: int) -> tuple[str, dict]:
        torch = self.torch
        placed, info = self.inputs([text], mode, media)
        with torch.inference_mode():
            out = self.model.generate(**placed, use_audio_in_video=(mode == 'av'), do_sample=False, max_new_tokens=max_new,
                                      use_cache=True, return_dict_in_generate=True, eos_token_id=self.eos_ids,
                                      pad_token_id=self.eos_ids[-1])
        new = out.sequences[0, placed['input_ids'].shape[1]:].tolist()
        stop = next((i for i, t in enumerate(new) if t in self.eos_ids), None)
        info['hit_max'] = stop is None
        new = new if stop is None else new[:stop]
        info['gen_tokens'] = len(new)
        return self.tok.decode(new, skip_special_tokens=True), info


# ----------------------------------------------------------------------------------------------- plan
def mcq_group(cond, key, sub, question_fn, choices, mode, unit):
    return dict(kind='mcq', cond=cond, key=key, sub=sub, question_fn=question_fn, choices=choices, mode=mode, unit=unit)


def plan_units(clips: list[dict]) -> list[tuple[str, dict, list[dict]]]:
    units = []
    for c in clips:
        g = [mcq_group('1', c['id'], '', lambda ch: mcq(Q, ch), COLORS, 'av', c),
             mcq_group('2b_A', c['id'], '', lambda ch: mcq(QA, ch), SLOTS, 'av', c)]
        g += [mcq_group('2b_V', c['id'], j, (lambda j: lambda ch: mcq(QV.format(ORDINALS[j]), ch))(j), COLORS, 'av', c)
              for j in range(4)]
        orc = oracle_text(c['o'], c['s'])
        g += [mcq_group('4a', c['id'], '', lambda ch, orc=orc: orc + '\n' + mcq(Q, ch), COLORS, 't', c),
              mcq_group('4b', c['id'], '', lambda ch, orc=orc: orc + '\n' + mcq(Q, ch), COLORS, 'av', c)]
        for v in GEN_VARIANTS:
            g.append(dict(kind='gen', cond=v, key=c['id'], sub='', mode='av', unit=c))
        units.append(('clip', c, g))
    seen_v, seen_a = {}, {}
    for c in clips:
        seen_v.setdefault(c['video_id'], c)
        seen_a.setdefault(c['audio_id'], c)
    for vid, c in seen_v.items():
        units.append(('video', c, [mcq_group('2_V', vid, j, (lambda j: lambda ch: mcq(QV.format(ORDINALS[j]), ch))(j),
                                             COLORS, 'v', c) for j in range(4)]))
    for aid, c in seen_a.items():
        units.append(('track', c, [mcq_group('2_A', aid, '', lambda ch: mcq(QA, ch), SLOTS, 'a', c)]))
    return units


def gkey(cond, key, sub) -> str:
    return f'{cond}|{key}|{sub}'


def load_done(out: Path) -> dict[str, dict]:
    done = {}
    for f in sorted(out.glob('rows_*.jsonl')):
        for line in f.read_text().splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # torn last line from a kill
                    continue
                done[gkey(r['cond'], r['key'], r['sub'])] = r
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--handoff', type=Path, default=os.environ.get('FOURBALL_HANDOFF'),
                    help='root of the qwen_binding_mcq bundle (default $FOURBALL_HANDOFF)')
    ap.add_argument('--model', choices=['qwen25', 'qwen3'], required=True)
    ap.add_argument('--output_dir', type=Path, required=True)
    ap.add_argument('--clips', default='', help='comma-separated clip ids (smoke); default all 160')
    ap.add_argument('--part', type=int, default=0, help='split units across jobs: this job takes units[part::nparts]')
    ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--fps', type=float, default=10)
    ap.add_argument('--max-pixels', type=int, default=100352)
    ap.add_argument('--device-map', choices=['gpu', 'auto'], default='gpu')
    ap.add_argument('--check-repeat', action='store_true', help='smoke: score ordering 0 a second time and compare')
    args = ap.parse_args()
    if args.handoff is None:
        ap.error('--handoff or $FOURBALL_HANDOFF is required')
    args.handoff = Path(args.handoff)

    adapter = handoff_adapter(args.handoff, args.model)
    snap = model_snapshot(args.handoff, args.model)
    args.model_path = snap['path']

    ds = args.handoff / 'dataset'
    clips = load_clips(ds, verify_sha=True)
    if args.clips:
        want = args.clips.split(',')
        clips = [c for c in clips if c['id'] in want]
        assert len(clips) == len(want), 'unknown clip id'
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    units = plan_units(clips)
    mine = units[args.part::args.nparts][args.shard::args.nshards]
    done = load_done(out)
    todo = sum(1 for _, _, gs in mine for g in gs if gkey(g['cond'], g['key'], g['sub']) not in done)
    print(f'part {args.part}/{args.nparts} shard {args.shard}/{args.nshards}: {len(mine)} units, {todo} groups to do ({len(done)} rows already on disk)', flush=True)

    import torch
    import transformers
    t0 = time.monotonic()
    runner = Runner(args, adapter)
    print(f'eos {runner.eos_ids}'); print(f'loaded {adapter.MODEL_ID} in {time.monotonic() - t0:.0f}s; device_map {runner.device_map}; '
          f'letters {runner.letter_ids} spaced {runner.space_ids}; audio/video token ids {runner.aud_id}/{runner.vid_id}', flush=True)
    cfg = dict(model_id=adapter.MODEL_ID, revision=snap['revision'], model_path=args.model_path, fps=args.fps,
               max_pixels=args.max_pixels, min_pixels=4 * 32 * 32, do_resize=False, system=SYSTEM, question=Q,
               question_audio=QA, question_video=QV, desc_instructions=DESC, max_new_tokens=MAX_NEW, colors=COLORS,
               slots=SLOTS, orderings='4 cyclic rotations of the options; p averaged over them',
               prob_rule='softmax over full vocab at the answer position; p(letter) = p("X") + p(" X"), renormalised over A-D',
               generation='greedy (do_sample=False), ordering 0 only; teacher-forced Answer: under all 4 orderings',
               transformers=transformers.__version__, torch=torch.__version__, device_map_mode=args.device_map,
               n_clips=len(clips), nshards=args.nshards)
    if args.shard == 0 and args.part == 0:
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    tag = f"p{args.part}of{args.nparts}s{args.shard}of{args.nshards}_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.environ.get('SLURM_RESTART_COUNT', '0')}"
    fh = (out / f'rows_{tag}.jsonl').open('a')

    def write(row):
        fh.write(json.dumps(row) + '\n')
        fh.flush()
        os.fsync(fh.fileno())
        done[gkey(row['cond'], row['key'], row['sub'])] = row

    common = lambda c: dict(world=c['world'], video_id=c['video_id'], audio_id=c['audio_id'], s=c['s'], o=c['o'], y=c['y'])
    n_groups = 0
    for kind, c, groups in mine:
        pending = [g for g in groups if gkey(g['cond'], g['key'], g['sub']) not in done]
        if kind == 'clip':  # a teacher-forced group needs its generation; both are tracked separately
            pending = [g for g in groups if gkey(g['cond'] + ('_gen' if g['kind'] == 'gen' else ''), g['key'], g['sub']) not in done
                       or (g['kind'] == 'gen' and gkey(g['cond'], g['key'], g['sub']) not in done)]
        if not pending:
            continue
        tu = time.monotonic()
        media = runner.decode(c['media'], with_audio=(kind != 'video'))
        mmeta = {k: media[k] for k in ('video_sha', 'audio_sha', 'frames', 'frame_hw', 'audio_samples', 'vfps')}
        for g in pending:
            tg = time.monotonic()
            base = dict(model=args.model, cond=g['cond'], key=g['key'], sub=g['sub'], unit=kind, clip_id=c['id'],
                        **common(c), mode=g['mode'], media=mmeta, host=socket.gethostname(), job=os.environ.get('SLURM_JOB_ID'))
            if g['kind'] == 'mcq':
                texts = [runner.render(g['question_fn'](rot(g['choices'], k)), g['mode']) for k in range(4)]
                res, info = runner.score(texts, g['mode'], media)
                p_by_order = []
                for k in range(4):
                    ch = rot(g['choices'], k)
                    p_by_order.append([res[k]['p'][ch.index(x)] for x in g['choices']])
                p = [sum(po[i] for po in p_by_order) / 4 for i in range(4)]
                row = dict(base, choices=g['choices'], p=p, p_by_order=p_by_order,
                           mass_letter=[r['mass_letter'] for r in res], mass_space_letter=[r['mass_space_letter'] for r in res],
                           user_text0=g['question_fn'](g['choices']), **info)
                if args.check_repeat:
                    r0, _ = runner.score(texts[:1], g['mode'], media)
                    row['repeat_maxdiff'] = max(abs(a - b) for a, b in zip(r0[0]['p'], res[0]['p']))
                row['elapsed_s'] = round(time.monotonic() - tg, 3)
                write(row)
            else:
                v = g['cond']
                gk = gkey(v + '_gen', g['key'], '')
                if gk not in done:
                    user = body(Q, COLORS) + '\n' + DESC[v]
                    text, info = runner.generate(runner.render(user, 'av'), 'av', media, MAX_NEW[v])
                    parsed = parse_free(text) if v == '3d' else parse_struct(text)
                    if v == '3d':
                        parsed.update({f'struct_{k}': x for k, x in parse_struct(text).items()})
                    write(dict(base, cond=v + '_gen', user_text0=user, gen_text=text, parsed=parsed, **info,
                               elapsed_s=round(time.monotonic() - tg, 3)))
                    tg = time.monotonic()
                gen = done[gk]['gen_text']
                prefix = tf_prefix(gen)
                texts = [runner.render(body(Q, rot(COLORS, k)) + '\n' + DESC[v], 'av', prefix=prefix) for k in range(4)]
                res, info = runner.score(texts, 'av', media)
                p_by_order = [[res[k]['p'][rot(COLORS, k).index(x)] for x in COLORS] for k in range(4)]
                p = [sum(po[i] for po in p_by_order) / 4 for i in range(4)]
                write(dict(base, choices=COLORS, p=p, p_by_order=p_by_order, tf_prefix=prefix,
                           mass_letter=[r['mass_letter'] for r in res], mass_space_letter=[r['mass_space_letter'] for r in res],
                           **info, elapsed_s=round(time.monotonic() - tg, 3)))
            n_groups += 1
        print(f'{kind} {g["key"] if kind != "clip" else c["id"]}: {len(pending)} groups in {time.monotonic() - tu:.1f}s '
              f'(total {n_groups}, {time.monotonic() - t0:.0f}s since start)', flush=True)
    fh.close()
    print(f'SHARD_DONE {args.shard}/{args.nshards}', flush=True)


if __name__ == '__main__':
    main()
