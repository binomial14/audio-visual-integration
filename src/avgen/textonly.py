"""Text-only check of avgen items (plan-trainset-v3 §4): can the base model answer from the question alone?

Base Qwen2.5-Omni-7B thinker, no media, greedy, max_new_tokens 16. The model backend is cv_final's
src/modality_probe/qwen_omni_hf.py (imported from --mp-src, not modified), setting 't'.
Prompt: "You are given only the question.\\n<question>\\nAnswer briefly." For items with an MC view, the MC question
(options + "Answer with the option's letter.") replaces the question and "Answer briefly." is dropped.
Items: up to --per-cell kept train items per (family, source), drawn with random.Random(--seed) over sorted ids.
Scoring: avgen's scorer (answers.score) for short answers; the first standalone letter A-D for MC.
Baselines per (family, source), on the same sampled short-answer items, scored with the same scorer:
  majority = the best single constant answer (the most accurate of the cell's answer values);
  chance   = the mean accuracy of the cell's answer values (a uniform guess over them).
  MC: chance = mean 1 / number of options.
A cell is flagged when short-answer accuracy > max(majority, chance) + 0.10, using the higher of two scores:
  strict  = avgen's scorer (normalised exact match; the base model often answers in a sentence, which fails it);
  lenient = an accepted answer appears as whole words in the reply (yes/no, before/after, positions: exactly one of
            the values appears; counts and times: the first number), so a rambling but correct reply counts.

Usage (inside the four-ball container; see trials/avgen/textonly.sbatch):
  python3 -I src/avgen/textonly.py --items ITEMS --output_dir OUT --mp-src <cv_final>/src [--per-cell 500]
      [--packages DIR] [--limit-cells N]
Writes OUT/config.json, OUT/rows.jsonl (one row per item; finished ids are skipped on restart), OUT/summary.json,
OUT/textonly.md.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import site
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avgen import answers  # noqa: E402
from avgen.families import BY_NAME  # noqa: E402

LEAD = 'You are given only the question.'


def prompt(it: dict) -> str:
    if it.get('mc'):
        return f"{LEAD}\n{it['mc']['question']}"
    return f"{LEAD}\n{it['question']}\nAnswer briefly."


def mc_letter(gen: str) -> str | None:
    m = re.search(r'\b([A-D])\b', gen.strip())
    return m.group(1) if m else None


def sample(items: list[dict], per_cell: int, seed: int) -> dict:
    cells = defaultdict(list)
    for it in sorted(items, key=lambda x: x['id']):
        cells[(it['family'], it['source'])].append(it)
    rng = random.Random(seed)
    out = {}
    for k in sorted(cells):
        xs = cells[k]
        out[k] = xs if len(xs) <= per_cell else rng.sample(xs, per_cell)
    return out


def correct(it: dict, gen: str) -> bool:
    if it.get('mc'):
        return mc_letter(gen) == it['mc']['gold']
    return answers.score(gen, it['answer_type'], it['answer_value'], it['accepted_answers'])


def lenient(it: dict, gen: str) -> bool:
    if it.get('mc'):
        return mc_letter(gen) == it['mc']['gold']
    g = ' ' + answers.normalize(gen) + ' '
    t = it['answer_type']
    if t in ('time', 'count', 'position'):
        return answers.score(gen, t, it['answer_value'], it['accepted_answers'])
    if t in ('yesno', 'order'):
        vals = ('yes', 'no') if t == 'yesno' else ('before', 'after')
        hit = [v for v in vals if re.search(rf'\b{v}\b', g)]
        return hit == [it['answer_value']]
    return any(re.search(rf'\b{re.escape(answers.normalize(a))}\b', g) for a in it['accepted_answers']
               if answers.normalize(a))


def baselines(short: list[dict]) -> tuple[float, float, str]:
    """(majority, chance, majority answer) for short-answer items of one cell."""
    if not short:
        return float('nan'), float('nan'), ''
    fam = BY_NAME[short[0]['family']]
    vals = sorted({json.dumps(it['answer_value']) for it in short})
    accs = {}
    for v in vals:
        pred = answers.render(fam.atype, json.loads(v), fam.answer_stream)
        accs[pred] = sum(answers.score(pred, it['answer_type'], it['answer_value'], it['accepted_answers'])
                         for it in short) / len(short)
    best = max(accs, key=accs.get)
    return accs[best], sum(accs.values()) / len(accs), best


def summarize(rows: list[dict], items: dict, out: Path) -> None:
    by = defaultdict(list)
    for r in rows:
        by[(r['family'], r['source'])].append(r)
    cells, flagged = [], []
    for (f, s), rs in sorted(by.items(), key=lambda x: (list(BY_NAME).index(x[0][0]), x[0][1])):
        short = [r for r in rs if not r['mc']]
        mc = [r for r in rs if r['mc']]
        maj, ch, maj_ans = baselines([items[r['id']] for r in short])
        acc = sum(r['correct'] for r in short) / len(short) if short else float('nan')
        acc_l = sum(r['correct_lenient'] for r in short) / len(short) if short else float('nan')
        c = {'family': f, 'depth': BY_NAME[f].depth, 'source': s, 'n_short': len(short), 'acc_short': acc,
             'acc_lenient': acc_l, 'majority': maj, 'majority_answer': maj_ans, 'chance': ch,
             'margin': max(acc, acc_l) - max(maj, ch) if short else float('nan'),
             'n_mc': len(mc), 'acc_mc': sum(r['correct'] for r in mc) / len(mc) if mc else float('nan'),
             'chance_mc': sum(1 / r['n_options'] for r in mc) / len(mc) if mc else float('nan')}
        c['flag'] = bool(short) and c['margin'] > 0.10
        cells.append(c)
        if c['flag']:
            flagged.append(f'{f}|{s}')
    # templates: short-answer accuracy against the cell's own baselines
    tmpl = defaultdict(list)
    for r in rows:
        if not r['mc']:
            tmpl[(r['template'], r['source'])].append(r)
    base = {(c['family'], c['source']): max(c['majority'], c['chance']) for c in cells}
    trows = []
    for (t, s), rs in tmpl.items():
        if len(rs) < 20:
            continue
        acc = sum(max(r['correct'], r['correct_lenient']) for r in rs) / len(rs)
        b = base[(rs[0]['family'], s)]
        ex = [r for r in rs if r['correct'] or r['correct_lenient']][:3]
        trows.append({'template': t, 'source': s, 'n': len(rs), 'acc': acc, 'baseline': b, 'margin': acc - b,
                      'examples': [{'question': r['question'], 'gen': r['gen'], 'answer': r['answer']} for r in ex]})
    trows.sort(key=lambda x: -x['margin'])
    json.dump({'cells': cells, 'flagged': flagged, 'templates': trows}, open(out / 'summary.json', 'w'), indent=1)

    def p(x):
        return '' if x != x else f'{x:.2f}'
    md = ['# avgen text-only check', '', 'Base Qwen2.5-Omni-7B thinker, question only, greedy, 16 new tokens. '
          'Short-answer accuracy against the best constant answer (majority) and a uniform guess over the answer '
          'values (chance), both scored with the avgen scorer on the same items; flag = accuracy > max(majority, '
          'chance) + 0.10. MC-view items are reported separately (letter accuracy vs 1 / options).', '',
          '| family | depth | source | n short | strict acc | lenient acc | majority (answer) | chance | margin | flag | n MC | MC acc | MC chance |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in cells:
        md.append(f"| {c['family']} | {c['depth']} | {c['source']} | {c['n_short']} | {p(c['acc_short'])} | "
                  f"{p(c['acc_lenient'])} | "
                  f"{p(c['majority'])} ({c['majority_answer']}) | {p(c['chance'])} | {p(c['margin'])} | "
                  f"{'FLAG' if c['flag'] else ''} | {c['n_mc']} | {p(c['acc_mc'])} | {p(c['chance_mc'])} |")
    md += ['', 'Margin = max(strict, lenient) - max(majority, chance).',
           '', 'Flagged cells: ' + (', '.join(flagged) or 'none'), '', '## Most text-solvable templates (n >= 20)', '']
    for t in trows[:10]:
        md.append(f"- `{t['template']}` on {t['source']}: acc {t['acc']:.2f} vs baseline {t['baseline']:.2f} "
                  f"(n {t['n']})")
        for e in t['examples']:
            md.append(f"  - Q: {e['question']} | model: {e['gen']!r} | gold: {e['answer']}")
    (out / 'textonly.md').write_text('\n'.join(md) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--output_dir', type=Path, required=True)
    ap.add_argument('--mp-src', type=Path, required=True, help="cv_final's src/ (holds modality_probe)")
    ap.add_argument('--packages', default=None, help='site dir with the model packages (four-ball handoff)')
    ap.add_argument('--per-cell', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-new', type=int, default=16)
    ap.add_argument('--limit-cells', type=int, default=0, help='smoke test: only the first N cells')
    ap.add_argument('--summarize-only', action='store_true')
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in open(a.items)]
    items = [it for it in items if it['split'] == 'train' and it['kept']]
    cells = sample(items, a.per_cell, a.seed)
    if a.limit_cells:
        cells = dict(list(cells.items())[:a.limit_cells])
    todo = [it for xs in cells.values() for it in xs]
    by_id = {it['id']: it for it in todo}
    rows_path = a.output_dir / 'rows.jsonl'
    done = {json.loads(line)['id'] for line in open(rows_path)} if rows_path.exists() else set()
    json.dump({**{k: str(v) for k, v in vars(a).items()}, 'n_items': len(todo), 'n_done_at_start': len(done),
               'cells': {f'{f}|{s}': len(v) for (f, s), v in cells.items()}},
              open(a.output_dir / 'config.json', 'w'), indent=1)
    if not a.summarize_only and len(done) < len(todo):
        if a.packages:
            site.addsitedir(a.packages)
            sys.path[:] = [a.packages] + [p for p in sys.path if p != a.packages]
        sys.path.insert(0, str(a.mp_src))
        from modality_probe.qwen_omni_hf import QwenOmniHF
        model = QwenOmniHF('qwen25')
        t0, n = time.time(), 0
        with open(rows_path, 'a') as f:
            for it in todo:
                if it['id'] in done:
                    continue
                k = len(it['mc']['options']) if it.get('mc') else 0
                res, _ = model.run_group([prompt(it)], 't', None, k, a.max_new, reuse=False, order_batch=1)
                gen = res[0]['gen'].strip()  # run_group decodes gen_ids into 'gen'
                f.write(json.dumps({'id': it['id'], 'family': it['family'], 'source': it['source'],
                                    'template': it['template'], 'mc': bool(it.get('mc')),
                                    'n_options': k, 'question': it['question'], 'gen': gen,
                                    'answer': it['mc']['gold'] if it.get('mc') else it['answer'],
                                    'correct': correct(it, gen), 'correct_lenient': lenient(it, gen)}) + '\n')
                f.flush()
                n += 1
                if n % 200 == 0:
                    print(f'{n} items, {(time.time() - t0) / n:.3f} s/item', flush=True)
        print(f'generated {n} in {time.time() - t0:.0f} s; model {model.model_id}@{model.revision} {model.versions}',
              flush=True)
    rows = [json.loads(line) for line in open(rows_path)]
    rows = [r for r in rows if r['id'] in by_id]
    for r in rows:  # (re)score from the stored reply, so scoring changes need no new generation
        r['correct'], r['correct_lenient'] = correct(by_id[r['id']], r['gen']), lenient(by_id[r['id']], r['gen'])
    summarize(rows, by_id, a.output_dir)
    print(f'summary over {len(rows)} rows -> {a.output_dir}/textonly.md', flush=True)
    print('TEXTONLY_DONE', flush=True)


if __name__ == '__main__':
    main()
