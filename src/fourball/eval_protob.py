#!/usr/bin/env python3
"""Four-ball evaluation of Qwen2.5-Omni-7B, base or with a LoRA adapter, under protocol B (letter or cot style).

This is the four-ball path of the fine-tuning evaluation (the report's "generalization to the controlled task"):
  letter  "... Reply with only one letter", letter probabilities in each of the 4 cyclic option orders
          (Scorer, media-prefix KV cache).
  cot     for chain-trained adapters (and the matched base): the COT prompt used in training; one greedy chain per item
          (option order 0, at most --max-new tokens), then for every cyclic order the prompt with that order plus the
          same chain (cut at its first "Answer:", or with "\nAnswer:" appended) and the letter probabilities after
          "Answer:". parse_ok = the chain had an "Answer: X"; answer_marker = it had "Answer:"; mass_by_order = the
          letter mass at the scored position per order.
Letter probabilities: p("X") + p(" X") at the scored position, renormalised over the k letters. Per row: p_by_order
(p over the choices in their original order, per cyclic order), n_correct over the orders, solved = gold wins >= 3/4.
src/avgen_train/protob.py reads these rows (reader evalpy): acc = the gold has the highest order-averaged p.
Clips, system prompt, media pipeline and model loading are those of decomp.py (10 fps, max_pixels 100352,
do_resize=False). --wording replaces the question: W0 = decomp.Q, W1, W2 (the report uses W2).
Conditions (--conds): av, a (video removed), v (audio removed), t (question only); the adapters were evaluated on the
input they were trained on.

External dependency: the four-ball MCQ v3 bundle and its container (see decomp.py); peft for --adapter is not in the
container and is added from --pydeps ($SFT_PYDEPS, a site dir).
Usage (inside the container, from the repo root, as decomp.py):
  python3 -B -I src/fourball/eval_protob.py --handoff $FOURBALL_HANDOFF --output_dir <dir> --style cot --conds av \
      --wording W2 [--adapter <ckpt dir>] [--pydeps $SFT_PYDEPS] [--shard i --nshards N] [--ids id1,id2]
Output: <output_dir>/config.json and rows_<job>_<shard>.jsonl, one row per (cond, item); finished rows are skipped
on restart.

Original code of this project: the four-ball path of trials/annot_reason/eval.py (2026-12-08..10) with score.py's
Scorer / load_runner and train.py's COT prompt, in the version of the 2026-12-18 cot runs (sha256 e1df199f of the
evaluator; adds answer_marker / mass_by_order to cot rows, letter path identical to the original). Runs:
20261218-cot (sft-main 27116708, base 27143963, others 27116859), 20261218-protoB four-ball letter rows (27102520),
20261217-w2-crosscheck main letter rows (27013235). Moved into the repo on 2026-12-22: the other sets and styles were
dropped and paths come from arguments / the environment; the four-ball scoring logic is unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import site
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourball import decomp  # noqa: E402

LETTERS = 'ABCDE'
# The chain-of-thought instruction the T2 / avgen_train adapters were trained with (trials/annot_reason/train.py COT).
COT = ('Think step by step: find the cue in one stream and when or where it happens, check the other stream at that '
       'moment, then answer. End with "Answer: <letter>".')
ANS = re.compile(r'Answer\s*:', re.I)
WORDINGS = {  # = trials/media_mask/mm.py WORDINGS; W0 = decomp.Q
    'W1': ('Each ball makes a sound when it lands. One of the sounds is a dog bark; the others are beeps. '
           "Which ball's landing makes the dog bark?"),
    'W2': 'Which ball lands at the same moment as the dog bark?',
}


def reply(k: int) -> str:
    L = list(LETTERS[:k])
    return f'Reply with only one letter: {", ".join(L[:-1])}, or {L[-1]}.' if k > 2 else 'Reply with only one letter: A or B.'


def mcq_k(question: str, choices: list[str]) -> str:
    return '\n'.join([question] + [f'{L}. {c}' for L, c in zip(LETTERS, choices)]) + '\n' + reply(len(choices))


def cot_body(question: str, choices: list[str]) -> str:
    return '\n'.join([question] + [f'{L}. {x}' for L, x in zip(LETTERS, choices)]) + '\n' + COT


def rot(seq, r):
    return list(seq[r:]) + list(seq[:r])


def solved(n_correct: int, k: int) -> bool:
    return n_correct >= (3 if k == 4 else k)


def chain_prefix(gen: str) -> str:
    """The generated chain up to and including its first "Answer:", or the whole chain with "\\nAnswer:" appended."""
    m = ANS.search(gen)
    return gen[:m.end()] if m else gen.rstrip() + '\nAnswer:'


def load_runner(args):
    """decomp.Runner for Qwen2.5-Omni-7B from the bundle, with the LoRA adapter applied when given."""
    adapter = decomp.handoff_adapter(args.handoff, 'qwen25')
    snap = decomp.model_snapshot(args.handoff, 'qwen25')
    args.model_path = snap['path']
    runner = decomp.Runner(args, adapter)
    if args.adapter:
        if args.pydeps:
            site.addsitedir(args.pydeps)  # peft (not in the container)
        from peft import PeftModel
        runner.model = PeftModel.from_pretrained(runner.model, args.adapter).eval()
    return runner, snap


class Scorer:
    def __init__(self, runner):
        self.r = runner
        tok = runner.tok
        self.tok = tok
        self.torch = runner.torch
        self.l5 = [tok.encode(L, add_special_tokens=False)[0] for L in LETTERS]
        self.s5 = [tok.encode(' ' + L, add_special_tokens=False)[0] for L in LETTERS]
        self.ends = {tok.convert_tokens_to_ids(t) for t in ('<|vision_eos|>', '<|audio_eos|>')}
        self.end_strs = ('<|vision_eos|>', '<|audio_eos|>')

    def probs(self, logits_last, k):
        p = logits_last.float().softmax(-1)
        pu, ps = p[self.l5[:k]].double(), p[self.s5[:k]].double()
        tot = pu + ps
        return (tot / tot.sum()).tolist(), float(tot.sum())

    def full(self, text, mode, media, k):
        torch = self.torch
        placed, info = self.r.inputs([text], mode, media)
        with torch.inference_mode():
            out = self.r.model(**placed, use_audio_in_video=(mode == 'av'))
        return self.probs(out.logits[0, -1], k), info

    def prefix(self, text, mode, media):
        """Encode the media prefix of `text` once; return state for suffix scoring."""
        torch = self.torch
        placed, info = self.r.inputs([text], mode, media)
        ids = placed['input_ids'][0].tolist()
        cut = max(i for i, t in enumerate(ids) if t in self.ends) + 1
        pre = dict(placed)
        pre['input_ids'] = placed['input_ids'][:, :cut]
        pre['attention_mask'] = placed['attention_mask'][:, :cut]
        with torch.inference_mode():
            out = self.r.model(**pre, use_audio_in_video=(mode == 'av'), use_cache=True)
        rd = out.rope_deltas if getattr(out, 'rope_deltas', None) is not None else self.r.model.rope_deltas
        # the suffix tokenised alone must equal the tail of the jointly processed prompt
        tail = text[max(text.rfind(s) + len(s) for s in self.end_strs if s in text):]
        assert self.tok.encode(tail, add_special_tokens=False) == ids[cut:], 'prefix/suffix tokenisation mismatch'
        return {'cache': out.past_key_values, 'cut': cut, 'rd': rd, 'info': info}

    def suffix(self, st, text, k):
        torch = self.torch
        tail = text[max(text.rfind(s) + len(s) for s in self.end_strs if s in text):]
        sid = self.tok.encode(tail, add_special_tokens=False)
        S, cut = len(sid), st['cut']
        dev = self.r.device
        ids = torch.tensor([sid], device=dev)
        pos = (torch.arange(cut, cut + S, device=dev).view(1, 1, -1) + st['rd'].to(dev).view(1, -1, 1)).expand(3, 1, S)
        am = torch.ones(1, cut + S, dtype=torch.long, device=dev)
        with torch.inference_mode():
            out = self.r.model(input_ids=ids, attention_mask=am, position_ids=pos, past_key_values=st['cache'],
                               cache_position=torch.arange(cut, cut + S, device=dev), use_cache=True)
        st['cache'].crop(cut)
        return self.probs(out.logits[0, -1], k)


def load_items(handoff: Path, wording: str) -> list[dict]:
    """The 160 four-ball clips as MCQ items (choices in the dataset's colour order, gold, bark slot, landing order)."""
    clips = decomp.load_clips(handoff / 'dataset', verify_sha=True)
    q = WORDINGS[wording] if wording != 'W0' else decomp.Q
    return [dict(id=c['id'], question=q, choices=list(decomp.COLORS), gold=decomp.COLORS.index(c['y']),
                 src=str(c['media']), fps=10.0, kind='mcq', group='fourball', slot=c['s'], order=c['o'])
            for c in clips]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--handoff', type=Path, default=os.environ.get('FOURBALL_HANDOFF'),
                    help='root of the qwen_binding_mcq bundle (default $FOURBALL_HANDOFF)')
    ap.add_argument('--output_dir', type=Path, required=True)
    ap.add_argument('--adapter', default='', help='LoRA adapter dir (peft); empty = base model')
    ap.add_argument('--pydeps', default=os.environ.get('SFT_PYDEPS'), help='site dir with peft (for --adapter)')
    ap.add_argument('--style', choices=['letter', 'cot'], default='letter')
    ap.add_argument('--conds', default='av')
    ap.add_argument('--wording', choices=['W0', 'W1', 'W2'], default='W0')
    ap.add_argument('--ids', default='', help='comma-separated item ids to keep (smoke)')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshards', type=int, default=1)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-new', type=int, default=224)
    ap.add_argument('--max-pixels', type=int, default=100352)
    ap.add_argument('--device-map', default='gpu')
    args = ap.parse_args()
    if args.handoff is None:
        ap.error('--handoff or $FOURBALL_HANDOFF is required')
    args.handoff = Path(args.handoff)
    args.fps = 2.0  # Runner default; set to the item's fps (10) before decoding
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    runner, snap = load_runner(args)
    sc = Scorer(runner)
    items = load_items(args.handoff, args.wording)
    if args.ids:
        want = args.ids.split(',')
        items = [it for it in items if it['id'] in want]
        assert len(items) == len(want), 'unknown id in --ids'
    by_src = defaultdict(list)
    for it in items:
        by_src[it['src']].append(it)
    srcs = sorted(by_src)[args.shard::args.nshards]
    if args.limit:
        srcs = srcs[:args.limit]
    conds = args.conds.split(',')
    done = set()
    for f in out.glob('rows_*.jsonl'):
        for line in open(f):
            try:
                r = json.loads(line); done.add((r['cond'], r['id']))
            except json.JSONDecodeError:
                continue
    print(f'fourball {args.style} adapter={args.adapter or "base"}: {len(items)} items, {len(srcs)} media in shard; '
          f'{len(done)} rows done', flush=True)
    if args.shard == 0:
        import transformers
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        cfg.update(n_items=len(items), system=decomp.SYSTEM, cot=COT, question=items[0]['question'] if items else None,
                   model_revision=snap.get('revision'), transformers=transformers.__version__,
                   letter_rule='p(X)+p(" X") renormalised over the k letters, every cyclic order; answer = argmax of '
                               'the order-averaged p (src/avgen_train/protob.py)')
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    fh = open(out / f"rows_{os.environ.get('SLURM_JOB_ID', 'local')}_{args.shard}.jsonl", 'a')
    t0 = time.monotonic()
    for si, src in enumerate(srcs):
        its = by_src[src]
        if all((c, it['id']) in done for it in its for c in conds):
            continue
        try:
            runner.fps = its[0].get('fps', 2.0)
            media = runner.decode(Path(src), with_audio=True)
        except Exception as e:
            for it in its:
                for c in conds:
                    fh.write(json.dumps({'id': it['id'], 'cond': c, 'error': repr(e)[:200]}) + '\n')
            continue
        for c in conds:
            st = None
            for it in its:
                if (c, it['id']) in done:
                    continue
                row = {'id': it['id'], 'cond': c, 'set': 'fourball', 'group': it['group'], 'style': args.style,
                       'adapter': args.adapter or None, 'kind': it['kind']}
                for key in ('slot', 'order', 'choices'):
                    row[key] = it[key]
                k = len(it['choices'])
                res, masses = [], []
                if args.style == 'letter':
                    for r in range(k):
                        text = runner.render(mcq_k(it['question'], rot(it['choices'], r)), c)
                        if c == 't':
                            (p, mass), _ = sc.full(text, c, None, k)
                        else:
                            if st is None:
                                st = sc.prefix(text, c, media)
                            p, mass = sc.suffix(st, text, k)
                        res.append((p, (it['gold'] - r) % k))
                        masses.append(round(mass, 4))
                else:
                    g, _ = runner.generate(runner.render(cot_body(it['question'], it['choices']), c), c, media, args.max_new)
                    chain = chain_prefix(g)
                    row['gen'] = g
                    row['parse_ok'] = bool(re.search(r'Answer\s*:\s*\(?([A-E])\b', g))
                    for r in range(k):
                        text = runner.render(cot_body(it['question'], rot(it['choices'], r)), c) + chain
                        (p, mass), _ = sc.full(text, c, media, k)
                        res.append((p, (it['gold'] - r) % k))
                        masses.append(round(mass, 4))
                    row['answer_marker'] = bool(ANS.search(g))
                    row['mass_by_order'] = masses
                # p over the choices in their original order, per cyclic order r (choice i is at letter (i - r) % k)
                row['p_by_order'] = [[p[(i - r) % k] for i in range(k)] for r, (p, _) in enumerate(res)]
                row['question'] = it['question']
                row['wording'] = args.wording
                n_corr = sum(int(max(range(k), key=lambda j: p[j]) == gp) for p, gp in res)
                row.update(k=k, gold=it['gold'], n_correct=n_corr, solved=solved(n_corr, k),
                           p_gold_mean=sum(p[gp] for p, gp in res) / k,
                           argmax_pos=[max(range(k), key=lambda j: p[j]) for p, _ in res])
                fh.write(json.dumps(row) + '\n'); fh.flush()
            if st is not None:
                del st
        if si % 20 == 0:
            print(f'{si + 1}/{len(srcs)} media, {(time.monotonic() - t0) / 60:.1f} min', flush=True)
    print('SHARD_DONE', flush=True)


if __name__ == '__main__':
    main()
