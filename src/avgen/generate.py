"""Event tables -> items: run every family on every clip, keep <= 2 items per family per clip, add negatives, balance
answers per (family, source, split) by rejection sampling, and render a multiple-choice view for a share of items.

Item schema: see src/avgen/README.md.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import replace

from . import answers, vocab
from .families import FAMILIES, Family
from .ops import Invalid, event_facts, execute, jsonable, min_gap, shifted
from .schema import Event, Table

MAX_CHAIN_TOKENS = 60
TOKEN_RE = re.compile(r'\w+|[^\w\s]')


def n_tokens(s: str) -> int:
    """Approximate token count (words and punctuation marks); not a model tokenizer."""
    return len(TOKEN_RE.findall(s))


def chain_text(trace: list[dict], answer: str) -> str:
    return ' '.join(s['fact'] for s in trace if s['fact']) + f' Answer: {answer}.'


def program_str(program: list[dict]) -> str:
    def a(v):
        return v if isinstance(v, str) else repr(v)
    return ' -> '.join(f"{st['op']}({', '.join(f'{k}={a(v)}' for k, v in st['args'].items())})" for st in program)


def stream_info(trace: list[dict]) -> tuple[list[str], str, bool]:
    seq = [s['stream'] for s in trace if s['stream']]
    collapsed = [x for i, x in enumerate(seq) if i == 0 or x != seq[i - 1]]
    return seq, '>'.join(collapsed), {'A', 'V'} <= set(seq)


def balance_key(atype: str, value) -> str:
    if atype == 'time':
        b = int(value // 2) * 2
        return f'{b}-{b + 2}s'
    return str(value)


def _override_desc(ov: dict) -> dict:
    (i, d), = ov.items()
    return {'step': i, **{k: jsonable(v) for k, v in d.items()}}


def make_negative(tb: Table, fam: Family, program: list, gold, ntype: str, ov: dict) -> dict | None:
    try:
        val, trace, _ = execute(program, tb, ov)
    except (Invalid, KeyError, AttributeError, TypeError, IndexError):
        return None
    ans = answers.render(fam.atype, val, fam.answer_stream)
    if answers.score(ans, fam.atype, gold, answers.accepted(fam.atype, gold, fam.answer_stream)):
        return None  # not actually wrong under the scorer
    return {'type': ntype, 'answer': ans, 'value': jsonable(val), 'chain': chain_text(trace, ans),
            'broken': _override_desc(ov)}


NO_SWAP = {'speech', 'person', 'sounding object', 'vehicle'}  # single-class streams: a class swap is meaningless


def right_answer_wrong_chain(tb: Table, program: list, outs: list, trace: list, gold_ans: str,
                             rng: random.Random, alt_classes: dict | None = None) -> dict | None:
    """Same answer, one hallucinated fact in a step before the last: either a wrong end time, or a wrong class
    (another class of the same stream from this clip, else from the source's vocabulary). Kind chosen at random
    among those possible."""
    gold_chain = chain_text(trace, gold_ans)
    opts = []
    for i, o in enumerate(outs[:-1]):
        if not isinstance(o, Event):
            continue
        if o.start is not None:
            sh = shifted(o, tb.duration, min_gap(tb), rng)
            if sh is not None:
                opts.append(('end_time', i, sh))
        if o.cls not in NO_SWAP:
            pool = sorted({e.cls for e in tb.stream(o.stream)} - {o.cls, *NO_SWAP})
            pool = pool or sorted(set((alt_classes or {}).get((tb.source, o.stream), ())) - {o.cls, *NO_SWAP})
            if pool:
                opts.append(('class', i, replace(o, cls=rng.choice(pool))))
    rng.shuffle(opts)
    for kind, i, sh in opts:
        _, tr, _ = execute(program, tb, {i: {'shown': sh}})
        ch = chain_text(tr, gold_ans)
        if ch != gold_chain:
            return {'type': 'right_answer_wrong_chain', 'answer': gold_ans, 'value': None, 'chain': ch,
                    'broken': {'step': i, 'kind': kind, 'shown': jsonable(sh)}}
    return None


def generate(tables: list[Table], seed: int = 0, per_clip: int = 2, max_neg: int = 4,
             families: list[Family] | None = None) -> tuple[list[dict], dict]:
    """All valid items (pre-balance) and counters: candidates / valid / picked per (source, family), and failures
    per (source, family, check)."""
    rng = random.Random(seed)
    fams = families or FAMILIES
    alt = defaultdict(set)  # (source, stream) -> classes seen anywhere in that source
    for tb in tables:
        for e in tb.events:
            alt[(tb.source, e.stream)].add(e.cls)
    items: list[dict] = []
    cnt = defaultdict(Counter)   # (source, family) -> {'cands', 'valid', 'picked'}
    fails = Counter()            # (source, family, check)
    for tb in tables:
        for fam in fams:
            if tb.source not in fam.sources:
                continue
            valid = []
            if not tb.meta.get('speech_complete', True):  # AVA window where a speaking face was dropped
                fails[(tb.source, fam.name, 'incomplete_labels')] += 1
                continue
            for cand in fam.cands(tb):
                cnt[(tb.source, fam.name)]['cands'] += 1
                try:
                    val, trace, outs = execute(cand['program'], tb)
                except Invalid as e:
                    fails[(tb.source, fam.name, e.check)] += 1
                    continue
                ans = answers.render(fam.atype, val, fam.answer_stream)
                chain = chain_text(trace, ans)
                if n_tokens(chain) > MAX_CHAIN_TOKENS:
                    fails[(tb.source, fam.name, 'chain_len')] += 1
                    continue
                valid.append((cand, val, trace, outs, ans, chain))
            cnt[(tb.source, fam.name)]['valid'] += len(valid)
            rng.shuffle(valid)
            picked, seen_ans = [], set()
            for v in valid:  # prefer different answers within a clip
                if len(picked) < per_clip and balance_key(fam.atype, v[1]) not in seen_ans:
                    picked.append(v)
                    seen_ans.add(balance_key(fam.atype, v[1]))
            for v in valid:
                if len(picked) < per_clip and v not in picked:
                    picked.append(v)
            cnt[(tb.source, fam.name)]['picked'] += len(picked)
            for j, (cand, val, trace, outs, ans, chain) in enumerate(picked):
                items.append(_item(tb, fam, cand, val, trace, outs, ans, chain, j, rng, max_neg, alt))
    add_text_prior(items, {t.id: t for t in tables}, fams, max_neg)
    return items, {'counts': {f'{s}|{f}': dict(c) for (s, f), c in cnt.items()},
                   'fails': {f'{s}|{f}|{c}': n for (s, f, c), n in fails.items()}}


AGREE = re.compile(r'\[([^|\]]+)\|([^:\]]+):(\w+)\]')


def fill(template: str, slots: dict) -> str:
    """Fill a question template: '[singular|plural:slot]' takes the form that agrees with the slot's phrase
    (vocab.plural), then '{slot}' is filled and the first letter capitalised."""
    s = AGREE.sub(lambda m: m.group(2) if vocab.plural(str(slots[m.group(3)])) else m.group(1), template)
    s = s.format(**slots)
    return s[:1].upper() + s[1:]


CUE_FAMILIES = ('seen_when_heard', 'heard_when_appears')  # the cue's class can itself be the answer


def _item(tb, fam, cand, val, trace, outs, ans, chain, j, rng, max_neg, alt=None) -> dict:
    tmpl_list = fam.templates.get(tb.source, fam.templates.get('default'))
    ti = rng.randrange(len(tmpl_list))
    q = fill(tmpl_list[ti], cand['slots'])
    negs, seen_chains = [], {chain}
    for ntype, ov in fam.negs(tb, cand, outs, rng):
        n = make_negative(tb, fam, cand['program'], val, ntype, ov)
        if n and n['chain'] not in seen_chains and len(negs) < max_neg:
            seen_chains.add(n['chain'])
            negs.append(n)
    rawc = right_answer_wrong_chain(tb, cand['program'], outs, trace, ans, rng, alt)
    seq, seq_s, both = stream_info(trace)
    return {
        'id': f'{tb.id}#{fam.name}#{j}', 'source': tb.source, 'split': tb.split, 'src_split': tb.src_split,
        'clip': tb.clip,
        'media': tb.media, 'duration': tb.duration, 'family': fam.name, 'depth': fam.depth,
        'answer_type': fam.atype, 'streams': seq, 'stream_seq': seq_s, 'uses_both': both,
        'question': q, 'template': f'{fam.name}/{tb.source if tb.source in fam.templates else "default"}/{ti}',
        'answer': ans, 'answer_value': jsonable(val), 'accepted_answers': answers.accepted(fam.atype, val,
                                                                                            fam.answer_stream),
        'chain': chain, 'chain_tokens': n_tokens(chain),
        'negatives': negs + ([rawc] if rawc else []),
        'mc': None, 'program': cand['program'], 'program_str': program_str(cand['program']),
        'trace': trace, 'facts': event_facts(outs), 'table_id': tb.id,
        'balance_key': balance_key(fam.atype, val), 'kept': None, 'discard_reason': None,
        'cue_match': (cand['program'][0]['args'].get('cls') == val) if fam.name in CUE_FAMILIES else None,
        '_slots': cand['slots'], '_key': jsonable(cand['key']),
    }


def add_text_prior(items: list[dict], tables: dict, fams: list[Family], max_neg: int) -> None:
    """text_prior negative: the last step's value replaced by the family prior (the class that goes with the cue, or
    the family's most frequent gold answer on this source before balancing)."""
    by_name = {f.name: f for f in fams}
    mode = {}
    groups = defaultdict(Counter)
    for it in items:
        groups[(it['family'], it['source'])][_hashable(it['answer_value'])] += 1
    for k, c in groups.items():
        mode[k] = c.most_common(1)[0][0]
    for it in items:
        fam, tb = by_name[it['family']], tables[it['table_id']]
        p = None
        if fam.prior is not None:
            p = fam.prior(tb, {'key': _unhash(it['_key']), 'slots': it['_slots']})
        if p is None:
            p = mode[(it['family'], it['source'])]
        if p is None or answers.score(answers.render(fam.atype, p, fam.answer_stream), fam.atype,
                                      it['answer_value'], it['accepted_answers']):
            continue
        last = len(it['program']) - 1
        n = make_negative(tb, fam, it['program'], it['answer_value'], 'text_prior', {last: {'out': p}})
        n_main = [x for x in it['negatives'] if x['type'] != 'right_answer_wrong_chain']
        if n and n['chain'] not in {x['chain'] for x in it['negatives']} and len(n_main) < max_neg:
            it['negatives'].insert(len(n_main), n)


def _hashable(v):
    return tuple(v) if isinstance(v, list) else v


def _unhash(v):
    return tuple(v) if isinstance(v, list) else v


def balance(items: list[dict], seed: int = 0, min_n: int = 3, ratio: float = 1.5,
            max_discard: float = 0.85, cue_cap: bool = True, min_frac: float = 0.01, big_group: int = 500,
            max_discard_big: float = 0.95) -> dict:
    """Rejection sampling per (family, source, split): answer values seen fewer than min_n times are dropped; every
    other value is kept at most ceil(ratio * rarest) times (ratio 1 for yes/no and before/after). A group that would
    discard more than max_discard of its items, or has fewer than 2 values left, is dropped (not kept biased).
    Size-aware: the threshold for a value is max(min_n, ceil(min_frac * group size)), so a handful of rare values
    cannot set a tiny cap for a big group; groups with >= big_group items may discard up to max_discard_big.
    cue_cap: in families where the cue's class can be the answer (CUE_FAMILIES), the kept items whose answer equals
    the cue class are capped at 1/(number of kept answer values) of the group (excess -> 'cue_match_cap'); otherwise
    "the thing you hear is the thing you see" would answer them from the question text.
    Sets item['kept'] and item['discard_reason']; returns a per-group report."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in items:
        groups[(it['family'], it['source'], it['split'])].append(it)
    report = {}
    for g, its in sorted(groups.items()):
        by = defaultdict(list)
        for it in its:
            by[it['balance_key']].append(it)
        for v in by.values():
            rng.shuffle(v)
        n_min = max(min_n, math.ceil(min_frac * len(its)))
        md = max_discard_big if len(its) >= big_group else max_discard
        keep_vals = {k: v for k, v in by.items() if len(v) >= n_min}
        for k, v in by.items():
            if k not in keep_vals:
                for it in v:
                    it['kept'], it['discard_reason'] = False, 'rare_value'
        r = 1.0 if its[0]['answer_type'] in ('yesno', 'order') else ratio
        status = 'ok'
        if len(keep_vals) < 2:
            status = 'unbalanceable: <2 answer values with >= min_n items'
        else:
            cap = math.ceil(r * min(len(v) for v in keep_vals.values()))
            kept = sum(min(len(v), cap) for v in keep_vals.values())
            if 1 - kept / len(its) > md:
                status = f'unbalanceable: would discard {1 - kept / len(its):.0%}'
        for k, v in keep_vals.items():
            for i, it in enumerate(v):
                if status != 'ok':
                    it['kept'], it['discard_reason'] = False, 'group_unbalanceable'
                elif i < cap:
                    it['kept'], it['discard_reason'] = True, None
                else:
                    it['kept'], it['discard_reason'] = False, 'over_cap'
        cue = None
        if cue_cap and status == 'ok' and g[0] in CUE_FAMILIES:
            kept = [it for it in its if it['kept']]
            n_vals = len({it['balance_key'] for it in kept})
            match = [it for it in kept if it['cue_match']]
            other = len(kept) - len(match)
            allow = math.floor(other / (n_vals - 1)) if n_vals > 1 else 0  # match / (match + other) <= 1 / n_vals
            rng.shuffle(match)
            for it in match[allow:]:
                it['kept'], it['discard_reason'] = False, 'cue_match_cap'
            cue = {'kept_before': len(kept), 'cue_match_before': len(match), 'n_values': n_vals,
                   'cue_match_after': min(allow, len(match)), 'kept_after': other + min(allow, len(match))}
        report['|'.join(g)] = {'n_in': len(its), 'n_kept': sum(1 for it in its if it['kept']), 'status': status,
                               'min_n': n_min, 'max_discard': md,
                               'cue_cap': cue,
                               'values_in': {k: len(v) for k, v in sorted(by.items())},
                               'values_kept': {k: sum(1 for it in v if it['kept']) for k, v in sorted(by.items())}}
    return report


def family_cap(items: list[dict], share: float = 0.2, splits: tuple = ('train',), seed: int = 0) -> dict:
    """No family may exceed `share` of the kept items of a split (default: the train pool only). Finds the largest
    per-family count c with c <= share * sum_f min(n_f, c) (fixed-point iteration from the largest family), then keeps a
    random c items of each larger family (discard_reason 'family_cap'). Random removal keeps each family's answer
    balance in expectation. Returns per-split before/after counts."""
    rng = random.Random(seed)
    report = {}
    for sp in splits:
        by = defaultdict(list)
        for it in items:
            if it['kept'] and it['split'] == sp:
                by[it['family']].append(it)
        if not by:
            continue
        n = {f: len(v) for f, v in by.items()}
        if len(n) * share < 1:  # fewer than 1/share families: the cap cannot be met, leave the split as is
            report[sp] = {'share': share, 'cap': None, 'before': n, 'after': n, 'note': 'infeasible: too few families'}
            continue
        c = float(max(n.values()))
        for _ in range(200):
            c2 = share * sum(min(k, c) for k in n.values())
            if abs(c2 - c) < 0.5:
                break
            c = c2
        cap = int(c)
        for f, v in by.items():
            if len(v) > cap:
                rng.shuffle(v)
                for it in v[cap:]:
                    it['kept'], it['discard_reason'] = False, 'family_cap'
        report[sp] = {'share': share, 'cap': cap, 'before': n, 'after': {f: min(k, cap) for f, k in n.items()}}
    return report


LETTERS = 'ABCD'


def add_mc(items: list[dict], share: float = 0.15, seed: int = 0) -> None:
    """Render a multiple-choice view for `share` of the kept items: options = gold + distinct wrong answers of the
    negatives (up to 3), gold letter balanced per number of options. Items with no wrong answer get none."""
    rng = random.Random(seed)
    gold_slots = defaultdict(Counter)
    for it in items:
        if not it['kept'] or rng.random() >= share:
            continue
        wrong = []
        for n in it['negatives']:
            if n['type'] != 'right_answer_wrong_chain' and n['answer'] not in wrong and n['answer'] != it['answer']:
                wrong.append(n['answer'])
        wrong = wrong[:3]
        if not wrong:
            continue
        k = len(wrong) + 1
        slot = min(range(k), key=lambda s: (gold_slots[k][s], rng.random()))
        gold_slots[k][slot] += 1
        rng.shuffle(wrong)
        opts = wrong[:slot] + [it['answer']] + wrong[slot:]
        body = '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(opts))
        it['mc'] = {'options': opts, 'gold': LETTERS[slot],
                    'question': f"{it['question']}\n{body}\nAnswer with the option's letter."}
