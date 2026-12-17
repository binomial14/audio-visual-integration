"""Stats tables and a readable sample of items (stats.md, stats.json, samples.md) from an items run."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .families import FAMILIES
from .single import AUDIO_FAMILIES, VISION_FAMILIES

FAM_ORDER = [f.name for f in FAMILIES + AUDIO_FAMILIES + VISION_FAMILIES]
DEPTH = {f.name: f.depth for f in FAMILIES + AUDIO_FAMILIES + VISION_FAMILIES}


def _md_table(header: list[str], rows: list[list]) -> str:
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(x) for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def write(d: Path, samples_per: int = 3, seed: int = 0) -> None:
    items = [json.loads(line) for line in open(d / 'items_all.jsonl')]
    st = json.load(open(d / 'gen_stats.json'))
    kept = [i for i in items if i['kept']]
    sources = sorted({k.split('|')[0] for k in st['counts']})
    out = {'n_items_valid': len(items), 'n_items_kept': len(kept), 'seconds': st['seconds']}
    md = [f'# avgen pilot stats ({d.name})', '',
          f"Tables: {st['seconds']['n_tables']}. Valid items (before balancing): {len(items)}. Kept after balancing: "
          f"{len(kept)}. Generation {st['seconds']['generate']} s, balance + MC {st['seconds']['balance_mc']} s "
          f"(tables: see config_tables.json).", '']

    # 1. items per source x family (kept / valid), with depth
    md += ['## 1. Items per source x family (kept after balancing / valid before balancing)', '']
    cnt_k, cnt_v = Counter(), Counter()
    for i in items:
        cnt_v[(i['source'], i['family'])] += 1
        cnt_k[(i['source'], i['family'])] += bool(i['kept'])
    rows = []
    for f in FAM_ORDER:
        r = [f, DEPTH[f]]
        for s in sources:
            r.append(f'{cnt_k[(s, f)]} / {cnt_v[(s, f)]}' if (s, f) in cnt_v or f'{s}|{f}' in st['counts'] else '')
        r.append(f"{sum(cnt_k[(s, f)] for s in sources)} / {sum(cnt_v[(s, f)] for s in sources)}")
        rows.append(r)
    md += [_md_table(['family', 'depth'] + sources + ['total'], rows), '']
    by_depth = Counter(i['depth'] for i in kept)
    md += ['Kept by depth: ' + ', '.join(f'depth {k}: {v} ({v / max(len(kept), 1):.0%})' for k, v in sorted(by_depth.items())),
           '', 'Kept by split: ' + ', '.join(f'{k}: {v}' for k, v in sorted(Counter(i['split'] for i in kept).items())), '']
    sd = Counter((i['split'], i['depth']) for i in kept)
    rows = []
    for sp in sorted({i['split'] for i in kept}):
        tot = sum(v for (a, _), v in sd.items() if a == sp)
        rows.append([sp] + [f"{sd[(sp, d)]} ({sd[(sp, d)] / max(tot, 1):.0%})" for d in (1, 2, 3)] + [tot,
                    f"{sum(sd[(sp, d)] for d in (2, 3)) / max(tot, 1):.0%}"])
    md += ['Kept items by our split (train / held-out test) x depth:', '',
           _md_table(['split', 'depth 1', 'depth 2', 'depth 3', 'total', 'depth >= 2'], rows), '']
    ss = Counter((i['source'], i['split']) for i in kept)
    md += ['Kept items by source x split: ' + '; '.join(
        f"{s}: train {ss[(s, 'train')]}, test {ss[(s, 'test')]}" for s in sources), '']
    out['split_depth'] = {f'{a}|{b}': v for (a, b), v in sd.items()}
    out['items'] = {f'{s}|{f}': {'kept': cnt_k[(s, f)], 'valid': cnt_v[(s, f)]} for (s, f) in cnt_v}

    # 2. funnel and failures per validity check
    md += ['## 2. Funnel per source x family: candidates -> valid -> picked (<= 2 per clip) -> kept', '',
           'Failures are counted per candidate program; one check per failed candidate (the first that fails).', '']
    rows = []
    fails = defaultdict(Counter)
    for k, n in st['fails'].items():
        s, f, c = k.split('|')
        fails[(s, f)][c] += n
    for k, c in sorted(st['counts'].items(), key=lambda x: (x[0].split('|')[0], FAM_ORDER.index(x[0].split('|')[1]))):
        s, f = k.split('|')
        cands = c.get('cands', 0)
        rows.append([s, f, cands, c.get('valid', 0), f"{1 - c.get('valid', 0) / cands:.0%}" if cands else '',
                     c.get('picked', 0), cnt_k[(s, f)],
                     ', '.join(f'{x} {n}' for x, n in fails[(s, f)].most_common())])
    for (s, f), c in fails.items():  # families gated before any candidate (incomplete labels)
        if f'{s}|{f}' not in st['counts']:
            rows.append([s, f, 0, 0, '', 0, 0, ', '.join(f'{x} {n}' for x, n in c.most_common())])
    md += [_md_table(['source', 'family', 'candidates', 'valid', 'invalid %', 'picked', 'kept', 'failures by check'],
                     rows), '']
    tot = Counter()
    for c in fails.values():
        tot.update(c)
    md += ['Failures by check (all): ' + ', '.join(f'{k} {v}' for k, v in tot.most_common()), '']
    out['fails_by_check'] = dict(tot)

    # 3. balance
    md += ['## 3. Answer balance per family x source x split (value: valid -> kept)', '']
    rows, unbal = [], []
    for g, r in st['balance'].items():
        f, s, sp = g.split('|')
        vals = '; '.join(f"{k}: {r['values_in'][k]}->{r['values_kept'][k]}" for k in r['values_in'])
        rows.append([f, s, sp, r['n_in'], r['n_kept'], r['status'], vals])
        if r['status'] != 'ok':
            unbal.append(g)
    rows.sort(key=lambda x: (FAM_ORDER.index(x[0]), x[1], x[2]))
    md += [_md_table(['family', 'source', 'split', 'valid', 'kept', 'status', 'answer values'], rows), '']
    md += ['Groups that could not be balanced (dropped): ' + (', '.join(unbal) if unbal else 'none'), '']
    out['unbalanceable'] = unbal
    cue_rows = [[g.split('|')[0], g.split('|')[1], g.split('|')[2], r['cue_cap']['n_values'],
                 f"{r['cue_cap']['cue_match_before']}/{r['cue_cap']['kept_before']}",
                 f"{r['cue_cap']['cue_match_after']}/{r['cue_cap']['kept_after']}"]
                for g, r in st['balance'].items() if r.get('cue_cap')]
    if cue_rows:
        md += ['Cue-equals-answer cap (answer = the class named in the question; capped at 1 / number of answer values):',
               '', _md_table(['family', 'source', 'split', 'answer values', 'cue = answer before cap',
                              'after cap'], cue_rows), '']
    out['cue_cap'] = {g: r['cue_cap'] for g, r in st['balance'].items() if r.get('cue_cap')}
    if st.get('size_sample'):
        md += [f"Size sampling to the main set's train size: {json.dumps(st['size_sample'])}", '']
    for sp, r in (st.get('family_cap') or {}).items():
        if r['cap'] is None:
            md += [f"Family cap ({sp}): {r['note']}", '']
            continue
        md += [f"Family cap ({sp}): no family above {r['share']:.0%} of the {sp} pool -> at most {r['cap']} items per "
               'family. Before -> after: ' + ', '.join(f"{f} {r['before'][f]}->{r['after'][f]}"
                                                       for f in FAM_ORDER if f in r['before']), '']
    out['family_cap'] = st.get('family_cap')

    # 4. streams, chains, negatives
    md += ['## 4. Streams, chain length, negatives (kept items)', '']
    rows = []
    for f in FAM_ORDER:
        its = [i for i in kept if i['family'] == f]
        if not its:
            rows.append([f, 0, '', '', '', '', '', ''])
            continue
        seqs = Counter(i['stream_seq'] for i in its)
        toks = sorted(i['chain_tokens'] for i in its)
        nn = Counter(len([n for n in i['negatives'] if n['type'] != 'right_answer_wrong_chain']) for i in its)
        types = Counter(n['type'] + (f"/{n['broken'].get('kind')}" if n['type'] == 'right_answer_wrong_chain' else '')
                        for i in its for n in i['negatives'])
        rows.append([f, len(its), f"{sum(i['uses_both'] for i in its) / len(its):.0%}",
                     ', '.join(f'{k} {v}' for k, v in seqs.most_common(3)),
                     f'{sum(toks) / len(toks):.1f} / {toks[len(toks) // 2]} / {toks[-1]}',
                     ', '.join(f'{k}:{v}' for k, v in sorted(nn.items())),
                     ', '.join(f'{k} {v}' for k, v in types.most_common()),
                     sum(1 for i in its if i['mc'])])
    md += [_md_table(['family', 'kept', 'uses both', 'stream sequences', 'chain tokens mean / median / max',
                      'n wrong-answer negatives: items', 'negative types', 'MC view'], rows), '']
    both = sum(i['uses_both'] for i in kept) / max(len(kept), 1)
    md += [f'Kept items using both streams: {both:.1%}. Token count = words + punctuation (regex), not a model '
           'tokenizer.', '']
    out['uses_both'] = both
    zero = Counter(i['family'] for i in kept if not [n for n in i['negatives'] if n['type'] != 'right_answer_wrong_chain'])
    md += [f"Kept items with no wrong-answer negative: {sum(zero.values())} "
           f"({', '.join(f'{k} {v}' for k, v in zero.most_common()) or 'none'}).", '']
    out['no_wrong_negative'] = dict(zero)

    # 5. MC letters
    letters = Counter(i['mc']['gold'] for i in kept if i['mc'])
    nopt = Counter(len(i['mc']['options']) for i in kept if i['mc'])
    md += ['## 5. MC view', '', f"MC items: {sum(letters.values())} ({sum(letters.values()) / max(len(kept), 1):.1%} "
           f"of kept). Gold letters: {dict(sorted(letters.items()))}. Options per item: {dict(sorted(nopt.items()))}.", '']

    (d / 'stats.md').write_text('\n'.join(md) + '\n')
    json.dump(out, open(d / 'stats.json', 'w'), indent=1)
    _samples(d, items, samples_per, seed)


def _samples(d: Path, items: list[dict], per: int, seed: int) -> None:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for i in items:
        groups[(i['family'], i['source'])].append(i)
    md = ['# avgen pilot: sample items', '',
          f'Up to {per} random items (random.Random({seed})) per family x source, drawn from kept items when there are '
          f'enough, otherwise from all valid items (marked). Facts list the table rows the program read.', '']
    for f in FAM_ORDER:
        md += [f'## {f} (depth {DEPTH[f]})', '']
        for s in sorted({k[1] for k in groups if k[0] == f}):
            its = groups[(f, s)]
            pool = [i for i in its if i['kept']]
            if len(pool) < per:
                pool = its
            for i in rng.sample(pool, min(per, len(pool))):
                md += [f"### {s} / {i['split']} / `{i['clip']}`" + ('' if i['kept'] else f" (not kept: {i['discard_reason']})"),
                       '', f"- **Q:** {i['question']}", f"- **A:** {i['answer']}  (accepted: {', '.join(i['accepted_answers'])})",
                       f"- **Chain:** {i['chain']}",
                       f"- **Streams:** {i['stream_seq']} (both: {i['uses_both']})",
                       f"- **Program:** `{i['program_str']}`", '- **Negatives:**']
                for n in i['negatives']:
                    md.append(f"  - [{n['type']}, step {n['broken']['step']}] **{n['answer']}**: {n['chain']}")
                if not i['negatives']:
                    md.append('  - (none)')
                if i['mc']:
                    md.append(f"- **MC:** {' | '.join(f'{chr(65 + k)}. {o}' for k, o in enumerate(i['mc']['options']))} "
                              f"(gold {i['mc']['gold']})")
                md.append('- **Facts:**')
                for e in i['facts']:
                    e = {k: v for k, v in e.items() if v is not None and k not in ('reliable',) or k == 'src'}
                    md.append(f'  - `{json.dumps(e)}`')
                md.append('')
    (d / 'samples.md').write_text('\n'.join(md) + '\n')
