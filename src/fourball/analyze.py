#!/usr/bin/env python3
"""Analysis of four-ball decomposition runs (decomp.py rows): the numbers behind the report's four-ball table.

Per model x condition: accuracy, p(y*), accuracy by bark slot, first-ball rate, perception (cue recognition: bark-slot
accuracy from 2_A / 2b_A, landing-colour accuracy from 2_V / 2b_V), describe-then-answer parsing and consistency,
reliance from the fully crossed design, and paired gap metrics.
Composed conditions: p_comp(y) = sum_j P_A(j) P_V(j, y) (compose()), with A-only x V-only sub-queries (cond 2) or the
same sub-queries asked with audio + video (cond 2b). Predictions are the argmax of the order-averaged probabilities.
95% CIs: bootstrap over the 10 worlds (clips resampled by world), B = 2000, seed fixed.

Input: <run_dir>/<model>/rows_*.jsonl and config.json for model in qwen25, qwen3 (decomp.py --output_dir).
Output (--out, default <run_dir>/analysis/): metrics.json, per_clip.csv, summary_table.csv, summary.txt,
fig_accuracy.{png,pdf}. With --wandb, one W&B run per model (project av-integration, group fourball-decomp) with the
per-clip table and the raw rows as an artifact.
Usage: python -I src/fourball/analyze.py --run_dir <run_dir> [--out <dir>] [--wandb]
Original code of this project (2026-11-23 trial fourball_decomp, analysis 20261124-1020-fbd-analyze); moved into the
repo on 2026-12-22, logic unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fourball.decomp import parse_free, parse_struct  # noqa: E402  same parsers as the GPU job (stdlib only)

COLORS = ['red', 'blue', 'green', 'yellow']
PROB_CONDS = ['1', '2', '2b', '3a', '3b', '3c', '3d', '4a', '4b']
GEN_CONDS = ['3a_gen', '3b_gen', '3c_gen', '3d_gen']
LABEL = {'1': 'direct AV', '2': 'composed (A-only x V-only)', '2b': 'composed (AV sub-queries)',
         '3a': 'describe colours->sounds (TF)', '3b': 'describe sounds->colours (TF)', '3c': 'state bark slot (TF)',
         '3d': 'free describe (TF)', '3a_gen': 'describe colours->sounds (generated)',
         '3b_gen': 'describe sounds->colours (generated)', '3c_gen': 'state bark slot (generated)',
         '3d_gen': 'free describe (generated)', '4a': 'oracle text only', '4b': 'oracle text + clip'}


def compose(pa: np.ndarray, pv: np.ndarray) -> np.ndarray:
    """p_comp(y) = sum_j P_A(j) P_V(j, y): pa[j] = p(bark is the j-th sound), pv[j, y] = p(colour y lands j-th)."""
    return pa @ pv


def load_rows(d: Path) -> dict[tuple, dict]:
    rows = {}
    for f in sorted(d.glob('rows_*.jsonl')):
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[(r['cond'], r['key'], r['sub'])] = r
    return rows


class Boot:
    def __init__(self, worlds: list[str], B: int = 2000, seed: int = 20261123):
        self.worlds = sorted(set(worlds))
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(0, len(self.worlds), size=(B, len(self.worlds)))

    def ci(self, values: list[float], worlds: list[str]) -> dict:
        v = np.asarray(values, dtype=float)
        w = np.asarray(worlds)
        ok = ~np.isnan(v)
        v, w = v[ok], w[ok]
        if len(v) == 0:
            return {'mean': None, 'lo': None, 'hi': None, 'n': 0}
        sums = np.array([v[w == x].sum() for x in self.worlds])
        cnts = np.array([(w == x).sum() for x in self.worlds])
        bs = sums[self.idx].sum(1) / np.maximum(cnts[self.idx].sum(1), 1)
        return {'mean': float(v.mean()), 'lo': float(np.percentile(bs, 2.5)), 'hi': float(np.percentile(bs, 97.5)), 'n': int(len(v))}


def analyze_model(d: Path, model: str) -> tuple[dict, list[dict], dict]:
    rows = load_rows(d)
    clip_rows = {r['key']: r for (c, k, s), r in rows.items() if c == '1'}
    clips = sorted(clip_rows)
    meta = {k: dict(world=r['world'], video_id=r['video_id'], audio_id=r['audio_id'], s=r['s'], o=r['o'], y=r['y'])
            for k, r in clip_rows.items()}
    get = lambda c, k, s='': rows.get((c, k, s))
    # --- per-clip distributions over colours (canonical order COLORS)
    P = defaultdict(dict)
    PA, PV, PAav, PVav = {}, {}, {}, {}
    for k in clips:
        m = meta[k]
        for c in ['1', '3a', '3b', '3c', '3d', '4a', '4b']:
            r = get(c, k)
            if r:
                P[c][k] = np.array(r['p'])
        a = get('2_A', m['audio_id'])
        vs = [get('2_V', m['video_id'], j) for j in range(4)]
        if a and all(vs):
            PA[k] = np.array(a['p'])
            PV[k] = np.array([v['p'] for v in vs])
            P['2'][k] = compose(PA[k], PV[k])
        a = get('2b_A', k)
        vs = [get('2b_V', k, j) for j in range(4)]
        if a and all(vs):
            PAav[k] = np.array(a['p'])
            PVav[k] = np.array([v['p'] for v in vs])
            P['2b'][k] = compose(PAav[k], PVav[k])
    # generated answers (ordering 0: A red, B blue, C green, D yellow)
    G = defaultdict(dict)
    for k in clips:
        for c in GEN_CONDS:
            r = get(c, k)
            if r:
                r = dict(r)
                r['parsed'] = parse_free(r['gen_text']) if c == '3d_gen' else parse_struct(r['gen_text'])
                G[c][k] = r
    worlds = [meta[k]['world'] for k in clips]
    boot = Boot(worlds)
    W = lambda ks: [meta[k]['world'] for k in ks]

    per_clip = []
    res: dict = {'model': model, 'n_clips': len(clips), 'conditions': {}, 'perception': {}, 'describe': {}, 'reliance': {}, 'gaps': {}}
    pred = defaultdict(dict)  # cond -> clip -> predicted colour or None
    for c in PROB_CONDS:
        for k, p in P[c].items():
            pred[c][k] = COLORS[int(np.argmax(p))]
    for c in GEN_CONDS:
        for k, r in G[c].items():
            L = r['parsed']['answer']
            pred[c][k] = COLORS['ABCD'.index(L)] if L else None

    for c in PROB_CONDS + GEN_CONDS:
        ks = sorted(pred[c])
        if not ks:
            continue
        acc = [float(pred[c][k] == meta[k]['y']) for k in ks]
        first = [float(pred[c][k] == meta[k]['o'][0]) for k in ks]
        entry = {'label': LABEL[c], 'acc': boot.ci(acc, W(ks)), 'first_ball_rate': boot.ci(first, W(ks))}
        if c in P:
            entry['p_true'] = boot.ci([float(P[c][k][COLORS.index(meta[k]['y'])]) for k in ks], W(ks))
        entry['acc_by_bark_slot'] = {str(s): boot.ci([a for a, k in zip(acc, ks) if meta[k]['s'] == s],
                                                     [meta[k]['world'] for k in ks if meta[k]['s'] == s]) for s in range(4)}
        # slot of the predicted ball, by bark slot (4x4 counts)
        tab = np.zeros((4, 5), int)
        for k in ks:
            ps = meta[k]['o'].index(pred[c][k]) if pred[c][k] else 4
            tab[meta[k]['s'], ps] += 1
        entry['pred_slot_by_bark_slot'] = tab.tolist()
        if c in GEN_CONDS:
            entry['answer_parse_fail'] = float(np.mean([G[c][k]['parsed']['answer'] is None for k in ks]))
        res['conditions'][c] = entry
        # reliance from the crossed design
        rel = {}
        for name, fix in [('audio', ('world', 'video_id')), ('video', ('world', 's'))]:
            groups = defaultdict(list)
            for k in ks:
                groups[tuple(meta[k][f] for f in fix)].append(k)
            changed = [float(len({pred[c][k] for k in g}) > 1) for g in groups.values() if len(g) == 4]
            distinct = [float(len({pred[c][k] for k in g})) for g in groups.values() if len(g) == 4]
            gw = [meta[g[0]]['world'] for g in groups.values() if len(g) == 4]
            rel[name] = {'groups': len(changed), 'answer_changes': boot.ci(changed, gw), 'mean_distinct_answers': boot.ci(distinct, gw)}
        rel['follows_o_s'] = entry['acc']
        # audio reliance in slot terms: does the predicted landing slot change with the bark slot (video fixed)?
        groups = defaultdict(list)
        for k in ks:
            groups[(meta[k]['world'], meta[k]['video_id'])].append(k)
        sl = [float(len({(meta[k]['o'].index(pred[c][k]) if pred[c][k] else 4) for k in g}) > 1) for g in groups.values() if len(g) == 4]
        rel['audio']['pred_slot_changes'] = boot.ci(sl, [meta[g[0]]['world'] for g in groups.values() if len(g) == 4])
        res['reliance'][c] = rel
        for k in ks:
            per_clip.append(dict(model=model, cond=c, clip=k, **{f: meta[k][f] for f in ('world', 'video_id', 'audio_id', 's', 'y')},
                                 o=' '.join(meta[k]['o']), pred=pred[c][k], correct=pred[c][k] == meta[k]['y'],
                                 p_true=float(P[c][k][COLORS.index(meta[k]['y'])]) if c in P else None,
                                 p=' '.join(f'{x:.4f}' for x in P[c][k]) if c in P else None))

    # --- perception
    for tag, A, V in [('2', PA, PV), ('2b', PAav, PVav)]:
        ks = sorted(A)
        if not ks:
            continue
        a_acc = [float(np.argmax(A[k]) == meta[k]['s']) for k in ks]
        v_acc = {j: [float(COLORS[int(np.argmax(V[k][j]))] == meta[k]['o'][j]) for k in ks] for j in range(4)}
        allv = [x for j in range(4) for x in v_acc[j]]
        res['perception'][tag] = {
            'audio_bark_slot_acc': boot.ci(a_acc, W(ks)),
            'audio_acc_by_slot': {str(s): boot.ci([x for x, k in zip(a_acc, ks) if meta[k]['s'] == s],
                                                  [meta[k]['world'] for k in ks if meta[k]['s'] == s]) for s in range(4)},
            'video_landing_acc': boot.ci(allv, W(ks) * 4),
            'video_acc_by_slot': {str(j): boot.ci(v_acc[j], W(ks)) for j in range(4)},
            'video_order_all4_correct': boot.ci([float(all(v_acc[j][i] for j in range(4))) for i in range(len(ks))], W(ks)),
            'note': 'cond 2 is per unique soundtrack/video; values are per clip (each track/video counted 4 times, same mean)'}
    if '2' in res['perception'] and '2b' in res['perception']:
        ks = sorted(set(PA) & set(PAav))
        da = [float(np.argmax(PAav[k]) == meta[k]['s']) - float(np.argmax(PA[k]) == meta[k]['s']) for k in ks]
        dv = [np.mean([float(COLORS[int(np.argmax(PVav[k][j]))] == meta[k]['o'][j]) - float(COLORS[int(np.argmax(PV[k][j]))] == meta[k]['o'][j])
                       for j in range(4)]) for k in ks]
        res['perception']['2b_minus_2'] = {'audio_acc': boot.ci(da, W(ks)), 'video_acc': boot.ci(dv, W(ks))}

    # --- describe-then-answer: parse rates, stated-state accuracy, consistency
    for c in GEN_CONDS:
        ks = sorted(G[c])
        if not ks:
            continue
        pr = {k: G[c][k]['parsed'] for k in ks}
        d: dict = {'n': len(ks), 'hit_max_tokens': float(np.mean([G[c][k].get('hit_max', False) for k in ks])),
                   'mean_gen_tokens': float(np.mean([G[c][k]['gen_tokens'] for k in ks]))}
        if c == '3d_gen':
            d['mentions_order_rate'] = float(np.mean([pr[k]['mentions_order'] for k in ks]))
            d['mentions_bark_rate'] = float(np.mean([pr[k]['mentions_bark'] for k in ks]))
            d['bark_slot_stated_rate'] = float(np.mean([pr[k]['s_kw'] is not None for k in ks]))
            d['order_stated_4colours_rate'] = float(np.mean([pr[k]['o_kw'] is not None for k in ks]))
            d['first_landing_colour_acc_where_stated'] = boot.ci([float(pr[k]['o_kw_partial'][0] == meta[k]['o'][0]) for k in ks if pr[k]['o_kw_partial']],
                                                                 W([k for k in ks if pr[k]['o_kw_partial']]))
            oks = [k for k in ks if pr[k]['o_kw']]
            sks = [k for k in ks if pr[k]['s_kw'] is not None]
            d['o_kw_acc_where_stated'] = boot.ci([float(pr[k]['o_kw'] == meta[k]['o']) for k in oks], W(oks))
            d['s_kw_acc_where_stated'] = boot.ci([float(pr[k]['s_kw'] == meta[k]['s']) for k in sks], W(sks))
            d['answer_parse_fail'] = float(np.mean([pr[k]['answer'] is None for k in ks]))
            res['describe'][c] = d
            continue
        has_o = c in ('3a_gen', '3b_gen')
        fails = {'answer': [pr[k]['answer'] is None for k in ks], 's_hat': [pr[k]['s_hat'] is None for k in ks]}
        if has_o:
            fails['o_hat'] = [pr[k]['o_hat'] is None for k in ks]
        d['parse_fail'] = {f: float(np.mean(v)) for f, v in fails.items()}
        d['s_status'] = dict(Counter(pr[k]['s_status'] for k in ks))
        if has_o:
            d['o_status'] = dict(Counter(pr[k]['o_status'] for k in ks))
        d['parse_fail_any'] = float(np.mean([any(v[i] for v in fails.values()) for i in range(len(ks))]))
        # stated-state accuracy (parse failure = wrong)
        d['s_hat_acc'] = boot.ci([float(pr[k]['s_hat'] == meta[k]['s']) for k in ks], W(ks))
        if has_o:
            d['o_hat_acc_exact'] = boot.ci([float(pr[k]['o_hat'] == meta[k]['o']) for k in ks], W(ks))
            d['o_hat_acc_by_position'] = {str(j): boot.ci([float(bool(pr[k]['o_hat']) and pr[k]['o_hat'][j] == meta[k]['o'][j]) for k in ks], W(ks))
                                          for j in range(4)}
        # consistency: answer == o_hat[s_hat] (3c: no stated order, so the true order is used and labelled)
        def implied(k):
            o = pr[k]['o_hat'] if has_o else meta[k]['o']
            return o[pr[k]['s_hat']] if (o and pr[k]['s_hat'] is not None) else None
        cks = [k for k in ks if implied(k) and pr[k]['answer']]
        cons = lambda k, ans: float(ans == implied(k))
        d['consistency_basis'] = 'o_hat[s_hat]' if has_o else 'o_true[s_hat] (3c states no order)'
        d['consistency_gen'] = boot.ci([cons(k, pred[c][k]) for k in cks], W(cks))
        tfc = c.replace('_gen', '')
        cks_tf = [k for k in ks if implied(k) and k in pred[tfc]]
        d['consistency_tf_argmax'] = boot.ci([cons(k, pred[tfc][k]) for k in cks_tf], W(cks_tf))
        both = [k for k in cks if pr[k]['s_hat'] == meta[k]['s'] and (not has_o or pr[k]['o_hat'] == meta[k]['o'])]
        d['consistency_gen_when_states_correct'] = boot.ci([cons(k, pred[c][k]) for k in both], W(both))
        d['consistency_tf_when_states_correct'] = boot.ci([cons(k, pred[tfc][k]) for k in both if k in pred[tfc]], W([k for k in both if k in pred[tfc]]))
        d['gen_vs_tf_argmax_agree'] = float(np.mean([pred[c][k] == pred[tfc].get(k) for k in ks]))
        res['describe'][c] = d

    # --- gaps (paired, per clip)
    def diff(c1, c2):
        ks = sorted(set(pred[c1]) & set(pred[c2]))
        return boot.ci([float(pred[c1][k] == meta[k]['y']) - float(pred[c2][k] == meta[k]['y']) for k in ks], W(ks))
    g = {}
    for comp in ['2', '2b']:
        ks = sorted(set(P[comp]) & set(P['1']))
        if ks:
            g[f'acc({comp})-acc(1)'] = diff(comp, '1')
            g[f'TV(p_{comp},p_1)'] = boot.ci([0.5 * float(np.abs(P[comp][k] - P['1'][k]).sum()) for k in ks], W(ks))
            g[f'argmax_agree({comp},1)'] = boot.ci([float(pred[comp][k] == pred['1'][k]) for k in ks], W(ks))
    for v in ['3a', '3b', '3c', '3d', '3a_gen', '3b_gen', '3c_gen', '3d_gen']:
        if pred[v] and pred['1']:
            g[f'acc({v})-acc(1)'] = diff(v, '1')
        if pred[v] and pred['4a']:
            g[f'acc(4a)-acc({v})'] = diff('4a', v)
    if pred['4a'] and pred['4b']:
        g['acc(4a)-acc(4b)'] = diff('4a', '4b')
    if pred['2'] and pred['2b']:
        g['acc(2)-acc(2b)'] = diff('2', '2b')
    res['gaps'] = g

    # --- input checks: tokens per condition, media identity across units
    tok = defaultdict(set)
    for (c, k, s), r in rows.items():
        if 'n_tok' in r:
            tok[c].add((r['mode'], r['n_aud'], r['n_vid']))
    vsha, asha = defaultdict(set), defaultdict(set)
    for (c, k, s), r in rows.items():
        if r['media'].get('video_sha') and r['mode'] in ('av', 'v'):
            vsha[r['video_id']].add(r['media']['video_sha'])
        if r['media'].get('audio_sha') and r['mode'] in ('av', 'a'):
            asha[r['audio_id']].add(r['media']['audio_sha'])
    mass = defaultdict(list)  # total p on A-D (with or without leading space) at the answer position, per condition
    for r in rows.values():
        for a, b in zip(r.get('mass_letter', []), r.get('mass_space_letter', [])):
            mass[r['cond']].append(a + b)
    checks = {'tokens_by_cond(mode,n_audio,n_video)': {c: sorted(v) for c, v in sorted(tok.items())},
              'videos_with_one_frame_hash': f'{sum(len(v) == 1 for v in vsha.values())}/{len(vsha)}',
              'tracks_with_one_audio_hash': f'{sum(len(v) == 1 for v in asha.values())}/{len(asha)}',
              'answer_letter_mass_min_by_cond': {c: float(min(v)) for c, v in sorted(mass.items())},
              'answer_letter_mass_median_by_cond': {c: float(np.median(v)) for c, v in sorted(mass.items())},
              'repeat_maxdiff': max([r['repeat_maxdiff'] for r in rows.values() if 'repeat_maxdiff' in r], default=None),
              'n_rows': len(rows)}
    res['checks'] = checks
    return res, per_clip, rows


def f2(x) -> str:
    return 'NA' if x is None else '%.2f' % x


def fmt(ci: dict | None) -> str:
    if not ci or ci['mean'] is None:
        return 'NA'
    return f"{ci['mean']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run_dir', type=Path, required=True, help='folder with qwen25/ and/or qwen3/ decomp.py outputs')
    ap.add_argument('--out', type=Path, help='output folder (default <run_dir>/analysis)')
    ap.add_argument('--wandb', action='store_true')
    args = ap.parse_args()
    out = args.out or args.run_dir / 'analysis'
    out.mkdir(parents=True, exist_ok=True)
    allres, allclip = {}, []
    for md in sorted(p for p in args.run_dir.iterdir() if p.is_dir() and p.name in ('qwen25', 'qwen3')):
        res, pc, rows = analyze_model(md, md.name)
        allres[md.name] = res
        allclip += pc
        if args.wandb:
            import wandb
            cfg = json.loads((md / 'config.json').read_text())
            run = wandb.init(project='av-integration', group='fourball-decomp', job_type='analysis',
                             name=f'{args.run_dir.name}-{md.name}', config=cfg)
            flat = {}
            for c, e in res['conditions'].items():
                flat[f'{c}/acc'] = e['acc']['mean']
                flat[f'{c}/first_ball_rate'] = e['first_ball_rate']['mean']
                if 'p_true' in e:
                    flat[f'{c}/p_true'] = e['p_true']['mean']
            for k, e in res['gaps'].items():
                flat[f'gap/{k}'] = e['mean']
            run.summary.update(flat)
            mine = [r for r in pc if r['model'] == md.name]
            cols = list(mine[0].keys())
            table = wandb.Table(columns=cols, data=[[r[c] for c in cols] for r in mine])
            assert len(table.data) == len(mine)
            art = wandb.Artifact(f'fourball-decomp-{args.run_dir.name}-{md.name}', type='results')
            art.add(table, 'per_clip')
            for f in sorted(md.glob('rows_*.jsonl')):
                art.add_file(str(f), name=f'raw/{f.name}')
            art.add_file(str(md / 'config.json'), name='config.json')
            run.log_artifact(art)
            run.finish()
            res['wandb_run'] = run.id
    (out / 'metrics.json').write_text(json.dumps(allres, indent=2) + '\n')
    with (out / 'per_clip.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allclip[0].keys()))
        w.writeheader()
        w.writerows(allclip)
    # summary table
    lines = []
    with (out / 'summary_table.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'cond', 'label', 'n', 'acc', 'acc_lo', 'acc_hi', 'p_true', 'p_true_lo', 'p_true_hi', 'first_ball', 'acc_s1', 'acc_s2', 'acc_s3', 'acc_s4',
                    'audio_reliance_changes', 'video_reliance_changes'])
        for m, res in allres.items():
            for c, e in res['conditions'].items():
                pt = e.get('p_true', {'mean': None, 'lo': None, 'hi': None})
                rel = res['reliance'][c]
                w.writerow([m, c, e['label'], e['acc']['n'], e['acc']['mean'], e['acc']['lo'], e['acc']['hi'], pt['mean'], pt['lo'], pt['hi'],
                            e['first_ball_rate']['mean']] + [e['acc_by_bark_slot'][str(s)]['mean'] for s in range(4)] +
                           [rel['audio']['answer_changes']['mean'], rel['video']['answer_changes']['mean']])
                lines.append(f"{m:7s} {c:7s} acc {fmt(e['acc'])}  p* {fmt(e.get('p_true'))}  first {f2(e['first_ball_rate']['mean'])}  "
                             + "by-slot " + ' '.join(f2(e['acc_by_bark_slot'][str(s)]['mean']) for s in range(4))
                             + f"  Arel {f2(rel['audio']['answer_changes']['mean'])} Vrel {f2(rel['video']['answer_changes']['mean'])}")
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    # figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conds = ['1', '2', '2b', '3a', '3b', '3c', '3d', '4a', '4b']
    fig, ax = plt.subplots(figsize=(10, 3.6))
    width = 0.38
    for i, (m, res) in enumerate(allres.items()):
        xs, ys, lo, hi = [], [], [], []
        for j, c in enumerate(conds):
            e = res['conditions'].get(c)
            if not e:
                continue
            xs.append(j + (i - 0.5) * width)
            ys.append(e['acc']['mean'])
            lo.append(e['acc']['mean'] - e['acc']['lo'])
            hi.append(e['acc']['hi'] - e['acc']['mean'])
        ax.bar(xs, ys, width, yerr=[lo, hi], capsize=2, label={'qwen25': 'Qwen2.5-Omni-7B', 'qwen3': 'Qwen3-Omni-30B-A3B'}[m],
               color=['#4C72B0', '#DD8452'][i])
    ax.axhline(0.25, ls='--', c='gray', lw=0.8)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(['1 direct', '2 composed\n(A-only, V-only)', '2b composed\n(AV sub-q)', '3a describe', '3b describe\n(sounds first)',
                        '3c bark slot', '3d free', '4a oracle\ntext', '4b oracle\n+ clip'], fontsize=7)
    ax.set_ylabel('accuracy (argmax)')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title('Four-ball decomposition: 160 clips, 95% CI by world bootstrap', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'fig_accuracy.png', dpi=150)
    fig.savefig(out / 'fig_accuracy.pdf')
    print(json.dumps({m: r['checks'] for m, r in allres.items()}, indent=1))


if __name__ == '__main__':
    main()
