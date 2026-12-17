"""CPU tests for src/avgen on hand-made event tables (no data, no model). Run: python -I tests/test_avgen.py"""
import random
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avgen import answers, generate  # noqa: E402
from avgen.families import BY_NAME, FAMILIES  # noqa: E402
from avgen.ops import Invalid, execute, op_exists, op_nth, op_position, op_what_at  # noqa: E402
from avgen.schema import OFFSCREEN, Event, Table, pos_bin  # noqa: E402


def llp_toy() -> Table:
    """10 s. Heard: dog 1-2, speech 3-4, dog 4-5, car 6-8 (never seen), dog 8-9. Seen: dog 0-3, cat 3-10."""
    ev = [Event('a0', 'A', 'dog', 1.0, 2.0, src='v0'), Event('a1', 'A', 'speech', 3.0, 4.0, src=OFFSCREEN),
          Event('a2', 'A', 'dog', 4.0, 5.0, src=OFFSCREEN), Event('a3', 'A', 'car', 6.0, 8.0, src=OFFSCREEN),
          Event('a4', 'A', 'dog', 8.0, 9.0, src=OFFSCREEN),
          Event('v0', 'V', 'dog', 0.0, 3.0), Event('v1', 'V', 'cat', 3.0, 10.0)]
    return Table('llp/toy', 'llp', 'train', 'val', 'toy', {'video': 'x.mp4', 'audio': None}, 10.0, ev,
                 {'A': True, 'V': True})


def ava_toy() -> Table:
    """Person left (v0) speaks 0.5-2.5 and 7.5-9.5; person right (v1) speaks 4-6."""
    ev = [Event('a0', 'A', 'speech', 0.5, 2.5, src='v0'), Event('a1', 'A', 'speech', 4.0, 6.0, src='v1'),
          Event('a2', 'A', 'speech', 7.5, 9.5, src='v0'),
          Event('v0', 'V', 'person', 0.0, 10.0, pos='left'), Event('v1', 'V', 'person', 0.0, 10.0, pos='right')]
    return Table('ava/toy', 'ava', 'train', 'train', 'toy', {'video': 'x.mp4', 'audio': None}, 10.0, ev,
                 {'A': False, 'V': False}, {'speech_complete': True})


def urbansas_toy() -> Table:
    """Car track v1 moves left -> right over 0-6 s; bus track v2 on the right 5-10 s. Heard: car 0.5-4 (v1),
    off-screen vehicle 5-7.5, bus 8-10 (v2)."""
    ev = [Event('a0', 'A', 'car', 0.5, 4.0, src='v1'), Event('a1', 'A', 'vehicle', 5.0, 7.5, src=OFFSCREEN),
          Event('a2', 'A', 'bus', 8.0, 10.0, src='v2'),
          Event('v1', 'V', 'car', 0.0, 6.0, track=[[t / 2, 0.1 + t / 2 * 0.15] for t in range(12)]),
          Event('v2', 'V', 'bus', 5.0, 10.0, track=[[5 + t / 2, 0.85] for t in range(10)])]
    return Table('urbansas/toy', 'urbansas', 'test', 'location:x', 'toy', {'video': 'x.mp4', 'audio': 'x.wav'}, 10.0,
                 ev, {'A': True, 'V': True})


def s4_toy(pos: str = 'left') -> Table:
    ev = [Event('a0', 'A', 'dog', 0.0, 5.0, src='v0'), Event('v0', 'V', 'dog', 0.0, 5.0, pos=pos)]
    return Table('avsbench_s4/toy', 'avsbench_s4', 'train', 'train', 'toy', {'video': 'x', 'audio': 'y'}, 5.0, ev,
                 {'A': False, 'V': False})


def ms3_toy() -> Table:
    tr = [[0.5, 0.2], [1.5, 0.2], [2.5, 0.5], [3.5, 0.8], [4.5, 0.8]]
    ev = [Event('a0', 'A', 'sounding object', 0.0, 5.0, src='v0'),
          Event('v0', 'V', 'sounding object', 0.0, 5.0, track=tr)]
    return Table('avsbench_ms3/toy', 'avsbench_ms3', 'test', 'test', 'toy', {'video': 'x', 'audio': 'y'}, 5.0, ev,
                 {'A': False, 'V': False})


def vgg_toy() -> Table:
    ev = [Event('a0', 'A', 'dog barking', None, None, src='v0'), Event('a1', 'A', 'wind noise', None, None, src=OFFSCREEN),
          Event('a2', 'A', 'male speech', None, None, src=OFFSCREEN), Event('v0', 'V', 'dog barking', None, None)]
    return Table('vggsounder/toy', 'vggsounder', 'test', 'vggsound_test', 'toy', {'video': 'x'}, 10.0, ev,
                 {'A': True, 'V': True})


def unav_toy() -> Table:
    """12 s, audio-visual events only (each heard and seen): dog 1-3, car 5-6.5, dog 8-9.5, siren 10-11.5."""
    ev = []
    for i, (c, a, b) in enumerate([('dog', 1.0, 3.0), ('car', 5.0, 6.5), ('dog', 8.0, 9.5), ('siren', 10.0, 11.5)]):
        ev += [Event(f'v{i}', 'V', c, a, b), Event(f'a{i}', 'A', c, a, b, src=f'v{i}')]
    return Table('unav100/toy', 'unav100', 'train', 'train', 'toyvideo01', {'video': 'x.mp4'}, 12.0, ev,
                 {'A': False, 'V': False})


def ms3_static_toy() -> Table:
    tb = s4_toy('right')
    tb.id, tb.source = 'avsbench_ms3/static', 'avsbench_ms3'
    return tb


ALL = [llp_toy, ava_toy, urbansas_toy, s4_toy, ms3_toy, ms3_static_toy, vgg_toy, unav_toy]


def run_family(name: str, tb: Table) -> dict:
    """Valid candidates of a family on a table: key -> (answer value, trace, outs)."""
    fam = BY_NAME[name]
    out = {}
    for c in fam.cands(tb):
        try:
            out[repr(c['key'])] = (c,) + execute(c['program'], tb)
        except Invalid:
            pass
    return out


class TestOps(unittest.TestCase):
    def test_nth_and_gap(self):
        tb = llp_toy()
        self.assertEqual(op_nth(tb, 'A', 'dog', 2).id, 'a2')
        self.assertEqual(op_nth(tb, 'A', 'dog', -1).id, 'a4')
        with self.assertRaises(Invalid):
            op_nth(tb, 'A', 'dog', 4)
        tb.events.append(Event('a9', 'A', 'dog', 4.5, 4.9))  # starts 0.5 s after a2 < 1.25 s
        with self.assertRaises(Invalid) as cm:
            op_nth(tb, 'A', 'dog', 2)
        self.assertEqual(cm.exception.check, 'gap')

    def test_what_at(self):
        tb = llp_toy()
        self.assertEqual(op_what_at(tb, 'V', 5.0), 'cat')
        with self.assertRaises(Invalid) as cm:
            op_what_at(tb, 'V', 3.0)  # dog -> cat change at 3 s
        self.assertEqual(cm.exception.check, 'boundary')
        self.assertEqual(op_what_at(tb, 'V', 3.0, window='after'), 'cat')

    def test_exists_closed_world(self):
        self.assertEqual(op_exists(llp_toy(), 'V', 'car'), 'no')
        with self.assertRaises(Invalid):
            op_exists(ava_toy(), 'V', 'person')

    def test_position(self):
        self.assertEqual(pos_bin(0.2), 'left')
        self.assertIsNone(pos_bin(0.34, 0.04))
        tb = urbansas_toy()
        car = tb.get('v1')
        self.assertEqual(op_position(tb, car, 0.5), 'left')
        self.assertEqual(op_position(tb, car, 5.0), 'right')
        with self.assertRaises(Invalid):
            op_position(tb, car, 1.5)  # cx crosses 1/3 near 1.5 s
        self.assertEqual(op_position(tb, OFFSCREEN, 3.0), OFFSCREEN)

    def test_executor_trace(self):
        tb = llp_toy()
        prog = BY_NAME['seen_when_heard'].cands(tb)
        prog = [c for c in prog if c['key'] == ('dog', 2)][0]['program']
        val, trace, outs = execute(prog, tb)
        self.assertEqual(val, 'cat')
        self.assertEqual([s['stream'] for s in trace], ['A', 'V'])
        self.assertIn('second time from 4 to 5 s', trace[0]['fact'])
        self.assertEqual(trace[1]['fact'], 'At 4 s the screen shows a cat.')
        # override breaks only the chosen step; later steps run on the broken value
        val2, tr2, _ = execute(prog, tb, {0: {'args': {'k': 1}}})
        self.assertEqual(val2, 'dog')
        self.assertTrue(tr2[0]['broken'] and not tr2[1]['broken'])


class TestFamilies(unittest.TestCase):
    def ans(self, name, tb, key):
        return run_family(name, tb)[repr(key)][1]

    def test_depth1(self):
        self.assertEqual(self.ans('when_heard', llp_toy(), 'dog'), 1.0)
        self.assertEqual(self.ans('when_heard', ava_toy(), 'speech'), 0.5)
        self.assertEqual(self.ans('seen_at', llp_toy(), 5), 'cat')
        self.assertNotIn('3', run_family('seen_at', llp_toy()))  # boundary at 3 s
        self.assertEqual(self.ans('visible_ever', llp_toy(), 'car'), 'no')
        self.assertEqual(self.ans('visible_ever', llp_toy(), 'dog'), 'yes')
        self.assertEqual(self.ans('visible_ever', vgg_toy(), 'wind noise'), 'no')
        self.assertEqual(self.ans('where_sounding', s4_toy('right'), None), 'right')
        self.assertEqual(run_family('where_sounding', ava_toy()), {})  # two speakers: not asked

    def test_depth2(self):
        self.assertEqual(self.ans('seen_when_heard', llp_toy(), ('dog', 2)), 'cat')
        self.assertEqual(self.ans('seen_when_heard', llp_toy(), ('dog', 1)), 'dog')
        self.assertEqual(self.ans('heard_when_appears', llp_toy(), 'cat'), 'speech')
        self.assertEqual(self.ans('heard_visible', llp_toy(), ('dog', 1)), 'yes')
        self.assertEqual(self.ans('heard_visible', llp_toy(), ('dog', 2)), 'no')
        self.assertEqual(self.ans('heard_visible', urbansas_toy(), ('*', 2)), 'no')
        self.assertEqual(self.ans('source_at_t', ava_toy(), 5.0), 'right')
        self.assertEqual(self.ans('source_at_t', ms3_toy(), 0.5), 'left')
        self.assertEqual(self.ans('source_at_t', urbansas_toy(), 9.0), 'right')
        self.assertEqual(self.ans('source_at_t', urbansas_toy(), 6.0), OFFSCREEN)
        self.assertEqual(self.ans('cross_order', llp_toy(), ('car', 'cat')), 'after')
        self.assertEqual(self.ans('cross_order', llp_toy(), ('speech', 'dog')), 'after')

    def test_depth3(self):
        self.assertEqual(self.ans('next_source_pos', ava_toy(), 'v0'), 'right')
        self.assertEqual(self.ans('next_source_pos', ava_toy(), 'v1'), 'left')
        tb = ava_toy()  # v0 speaks again at 3 s: the next *other* speaker is still v1
        tb.events.append(Event('a9', 'A', 'speech', 3.0, 3.6, src='v0'))
        self.assertEqual(self.ans('next_source_pos', tb, 'v0'), 'right')
        self.assertEqual(self.ans('next_source_pos', urbansas_toy(), 'car'), OFFSCREEN)
        self.assertEqual(self.ans('count_heard_not_seen', llp_toy(), 'class'), 2)  # car, speech
        self.assertEqual(self.ans('count_heard_not_seen', urbansas_toy(), 'event'), 1)
        self.assertEqual(self.ans('count_heard_not_seen', vgg_toy(), 'class'), 2)
        self.assertEqual(self.ans('same_source_first_last', ava_toy(), None), 'yes')
        # urbansas_toy without the off-screen sound: first = car (v1), last = bus (v2) -> 'no'
        tb = urbansas_toy()
        tb.events = [e for e in tb.events if e.id != 'a1']
        self.assertEqual(self.ans('same_source_first_last', tb, None), 'no')

    def test_every_family_has_a_toy_item(self):
        hit = {f.name: 0 for f in FAMILIES}
        for mk in ALL:
            tb = mk()
            for f in FAMILIES:
                if tb.source in f.sources:
                    hit[f.name] += len(run_family(f.name, tb))
        self.assertEqual([k for k, v in hit.items() if v == 0], [])


class TestNegatives(unittest.TestCase):
    def test_one_step_broken(self):
        """Every negative: steps before the broken one are identical, the broken step differs, the rest run on it,
        and the answer is wrong under the scorer."""
        rng = random.Random(0)
        n_checked = Counter()
        for mk in ALL:
            tb = mk()
            for f in FAMILIES:
                if tb.source not in f.sources:
                    continue
                for key, (cand, val, trace, outs) in run_family(f.name, tb).items():
                    for ntype, ov in f.negs(tb, cand, outs, rng):
                        (i, _), = ov.items()
                        try:
                            v2, tr2, _ = execute(cand['program'], tb, ov)
                        except Invalid:
                            continue
                        self.assertEqual([s['fact'] for s in tr2[:i]], [s['fact'] for s in trace[:i]])
                        self.assertTrue(tr2[i]['broken'])
                        self.assertNotEqual((tr2[i]['args'], tr2[i]['out']), (trace[i]['args'], trace[i]['out']))
                        self.assertEqual(sum(s['broken'] for s in tr2), 1)
                        self.assertEqual([s['op'] for s in tr2], [s['op'] for s in trace])
                        w = answers.render(f.atype, v2, f.answer_stream)
                        if answers.score(w, f.atype, val):  # not wrong under the scorer: must be filtered
                            self.assertIsNone(generate.make_negative(tb, f, cand['program'], val, ntype, ov))
                            continue
                        n_checked[ntype] += 1
        for t in ('wrong_stream', 'wrong_time', 'wrong_source', 'slip'):
            self.assertGreater(n_checked[t], 0, t)

    def test_generated_items(self):
        tabs = [mk() for mk in ALL]
        items, st = generate.generate(tabs, seed=0)
        self.assertGreater(len(items), 10)
        types = Counter()
        for it in items:
            for n in it['negatives']:
                types[n['type']] += 1
                if n['type'] == 'right_answer_wrong_chain':
                    self.assertEqual(n['answer'], it['answer'])
                    self.assertNotEqual(n['chain'], it['chain'])
                    a = it['chain'].split('. ')
                    b = n['chain'].split('. ')
                    self.assertEqual(len(a), len(b))
                    self.assertEqual(sum(x != y for x, y in zip(a, b)), 1)
                else:
                    self.assertFalse(answers.score(n['answer'], it['answer_type'], it['answer_value'],
                                                   it['accepted_answers']))
            self.assertLessEqual(it['chain_tokens'], generate.MAX_CHAIN_TOKENS)
            self.assertTrue(it['chain'].endswith(f"Answer: {it['answer']}."))
        self.assertIn('right_answer_wrong_chain', types)
        self.assertIn('text_prior', types)
        per = Counter((it['table_id'], it['family']) for it in items)
        self.assertLessEqual(max(per.values()), 2)


class TestScorer(unittest.TestCase):
    def test_time(self):
        self.assertTrue(answers.score('4 s', 'time', 3.0))
        self.assertTrue(answers.score('Answer: 2.5 seconds.', 'time', 3.0))
        self.assertFalse(answers.score('5', 'time', 3.0))
        self.assertFalse(answers.score('soon', 'time', 3.0))

    def test_count(self):
        self.assertTrue(answers.score('two', 'count', 2))
        self.assertTrue(answers.score('The answer: 2.', 'count', 2))
        self.assertFalse(answers.score('3', 'count', 2))
        self.assertFalse(answers.score('2.5', 'count', 2))

    def test_position(self):
        self.assertTrue(answers.score('the person on the left', 'position', 'left'))
        self.assertTrue(answers.score('Center', 'position', 'centre'))
        self.assertTrue(answers.score('off screen', 'position', OFFSCREEN))
        self.assertFalse(answers.score('left or right', 'position', 'left'))

    def test_class_yesno_order(self):
        acc = answers.accepted('class', 'motorcycle', 'V')
        self.assertTrue(answers.score('A motorcycle.', 'class', 'motorcycle', acc))
        self.assertTrue(answers.score('motorbike', 'class', 'motorcycle', acc))
        self.assertFalse(answers.score('a car', 'class', 'motorcycle', acc))
        self.assertTrue(answers.score('Yes, it is.', 'yesno', 'yes'))
        self.assertFalse(answers.score('no', 'yesno', 'yes'))
        self.assertTrue(answers.score('before', 'order', 'before'))
        self.assertFalse(answers.score('before and after', 'order', 'before'))
        self.assertTrue(answers.score('The dog. Answer: a cat.', 'class', 'cat', answers.accepted('class', 'cat', 'V')))


class TestBalance(unittest.TestCase):
    def fake(self, n_yes, n_no, n_maybe=0, fam='heard_visible', atype='yesno'):
        its = []
        for v, n in (('yes', n_yes), ('no', n_no), ('maybe', n_maybe)):
            its += [{'family': fam, 'source': 'llp', 'split': 'train', 'answer_type': atype, 'balance_key': v}
                    for _ in range(n)]
        return its

    def test_uniform(self):
        its = self.fake(10, 4)
        rep = generate.balance(its)
        kept = Counter(i['balance_key'] for i in its if i['kept'])
        self.assertEqual(kept, Counter({'yes': 4, 'no': 4}))
        self.assertEqual(rep['heard_visible|llp|train']['status'], 'ok')

    def test_rare_value_and_ratio(self):
        its = self.fake(20, 4, 2, fam='seen_at', atype='class')
        generate.balance(its, ratio=1.5)
        kept = Counter(i['balance_key'] for i in its if i['kept'])
        self.assertEqual(kept, Counter({'yes': 6, 'no': 4}))
        self.assertTrue(all(i['discard_reason'] == 'rare_value' for i in its if i['balance_key'] == 'maybe'))

    def test_unbalanceable(self):
        its = self.fake(40, 3)
        rep = generate.balance(its, max_discard=0.8)
        self.assertTrue(rep['heard_visible|llp|train']['status'].startswith('unbalanceable'))
        self.assertFalse(any(i['kept'] for i in its))
        its = self.fake(10, 0)
        rep = generate.balance(its)
        self.assertTrue(rep['heard_visible|llp|train']['status'].startswith('unbalanceable'))

    def test_mc_letters(self):
        its = [{'kept': True, 'question': 'q', 'answer': 'gold',
                'negatives': [{'type': 'slip', 'answer': f'w{k}'} for k in range(3)]} for _ in range(400)]
        for i in its:
            i['mc'] = None
        generate.add_mc(its, share=1.0, seed=0)
        letters = Counter(i['mc']['gold'] for i in its)
        self.assertEqual(letters, Counter({'A': 100, 'B': 100, 'C': 100, 'D': 100}))
        for i in its:
            self.assertEqual(i['mc']['options'][ord(i['mc']['gold']) - 65], 'gold')


class TestScalingChanges(unittest.TestCase):
    def test_cue_cap(self):
        # 3 answer values; 12 of 18 kept items answer with the cue class -> at most 1/3 may
        its = []
        for k, (v, cue) in enumerate([('dog', True)] * 12 + [('cat', False)] * 3 + [('car', False)] * 3):
            its.append({'family': 'seen_when_heard', 'source': 'llp', 'split': 'train', 'answer_type': 'class',
                        'balance_key': v, 'cue_match': cue})
        rep = generate.balance(its, ratio=100)
        kept = [i for i in its if i['kept']]
        self.assertEqual(sum(i['cue_match'] for i in kept), 3)
        self.assertLessEqual(sum(i['cue_match'] for i in kept) / len(kept), 1 / 3 + 1e-9)
        self.assertEqual(rep['seen_when_heard|llp|train']['cue_cap']['cue_match_before'], 12)
        self.assertTrue(any(i['discard_reason'] == 'cue_match_cap' for i in its))

    def test_cue_match_flag(self):
        items, _ = generate.generate([llp_toy()], seed=0)
        swh = [i for i in items if i['family'] == 'seen_when_heard']
        self.assertTrue(swh)
        for i in swh:
            self.assertEqual(i['cue_match'], i['program'][0]['args']['cls'] == i['answer_value'])

    def test_rawc_class_swap(self):
        tb = llp_toy()
        c = [c for c in BY_NAME['seen_when_heard'].cands(tb) if c['key'] == ('dog', 2)][0]
        val, trace, outs = execute(c['program'], tb)
        kinds = set()
        for seed in range(20):
            r = generate.right_answer_wrong_chain(tb, c['program'], outs, trace, 'a cat', random.Random(seed))
            kinds.add(r['broken']['kind'])
            self.assertEqual(r['answer'], 'a cat')
            self.assertEqual(sum(x != y for x, y in zip(r['chain'].split('. '), generate.chain_text(trace, 'a cat').split('. '))), 1)
        self.assertEqual(kinds, {'end_time', 'class'})

    def test_visible_ever_wrong_time(self):
        tb = llp_toy()
        c = [c for c in BY_NAME['visible_ever'].cands(tb) if c['key'] == 'dog'][0]
        val, trace, outs = execute(c['program'], tb)
        negs = dict(BY_NAME['visible_ever'].negs(tb, c, outs, random.Random(0)))
        self.assertIn('wrong_time', negs)
        v2, tr2, _ = execute(c['program'], tb, negs['wrong_time'])
        self.assertEqual(v2, 'no')
        self.assertEqual(tr2[0]['fact'], 'A dog is not on screen between 3 and 10 s.')

    def test_position_at_t_uses_track(self):
        tb = ava_toy()
        tb.get('v1').track = [[t / 4, 0.85 if t < 20 else 0.5] for t in range(40)]  # right, then centre after 5 s
        self.assertEqual(op_position(tb, tb.get('v1'), 4.0), 'right')
        self.assertEqual(op_position(tb, tb.get('v1'), 8.0), 'centre')
        self.assertEqual(op_position(tb, tb.get('v1')), 'right')  # no time: the naming position

    def test_vgg_phrases(self):
        from avgen import vocab
        self.assertEqual(vocab.heard('bee, wasp, etc. buzzing'), 'a bee buzzing')
        self.assertEqual(vocab.heard('male speech, man speaking'), 'a man speaking')
        self.assertEqual(vocab.seen('playing violin, fiddle'), 'someone playing a violin')
        self.assertEqual(vocab.heard('sea waves'), 'sea waves')
        self.assertIn('fiddle', vocab.synonyms('playing violin, fiddle'))


class TestCaps(unittest.TestCase):
    def test_family_cap(self):
        its = []
        for f, n in (('visible_ever', 800), ('heard_visible', 150), ('cross_order', 100), ('seen_at', 50),
                     ('when_heard', 40), ('source_at_t', 30), ('heard_when_appears', 10)):
            its += [{'family': f, 'split': 'train', 'kept': True, 'discard_reason': None} for _ in range(n)]
        its += [{'family': 'visible_ever', 'split': 'test', 'kept': True, 'discard_reason': None} for _ in range(500)]
        rep = generate.family_cap(its, share=0.2)
        kept = Counter(i['family'] for i in its if i['kept'] and i['split'] == 'train')
        total = sum(kept.values())
        self.assertLessEqual(max(kept.values()) / total, 0.2 + 1e-6 + 1 / total)
        self.assertEqual(kept['seen_at'], 50)
        self.assertEqual(sum(1 for i in its if i['split'] == 'test' and i['kept']), 500)  # test pool untouched
        self.assertEqual(rep['train']['before']['visible_ever'], 800)
        two = [{'family': f, 'split': 'train', 'kept': True, 'discard_reason': None} for f in ('a', 'b') for _ in range(9)]
        self.assertIsNone(generate.family_cap(two, share=0.2)['train']['cap'])  # infeasible: left as is
        self.assertTrue(all(i['kept'] for i in two))

    def test_ava_unique_names(self):
        from avgen.converters import unique_names
        ps = [Event('v0', 'V', 'person', 0, 10, pos='centre'), Event('v1', 'V', 'person', 0, 10, pos='centre'),
              Event('v2', 'V', 'person', 0, 10, pos='left')]
        unique_names(ps)
        self.assertEqual([p.pos for p in ps], [None, None, 'left'])

    def test_item_has_src_split(self):
        items, _ = generate.generate([llp_toy()], seed=0)
        self.assertTrue(all(i['src_split'] == 'val' for i in items))

    def test_urbansas_offscreen_rule(self):
        from avgen.converters import urbansas_offscreen_src
        car = Event('v3', 'V', 'car', 8.0, 10.0)  # magallanes0308_04_18: car track 3 on screen 8-9.5 s (+0.5)
        self.assertIsNone(urbansas_offscreen_src(7.998, 10.0, [car]))
        self.assertEqual(urbansas_offscreen_src(2.0, 6.0, [car]), OFFSCREEN)


class TestV3(unittest.TestCase):
    def ans(self, name, tb, key):
        return run_family(name, tb)[repr(key)][1]

    def test_new_depth3_families(self):
        tb = unav_toy()
        self.assertEqual(self.ans('between_events', tb, ('dog', 'siren')), 'car')
        self.assertNotIn(repr(('dog', 'car')), run_family('between_events', tb))  # nothing in between
        self.assertEqual(self.ans('count_occurrences', tb, 'dog'), 2)
        self.assertEqual(self.ans('after_ends', tb, 'dog'), 'car')
        self.assertEqual(self.ans('after_ends', tb, 'car'), 'dog')
        _, _, trace, _ = run_family('between_events', tb)[repr(('dog', 'siren'))]
        self.assertEqual([t['stream'] for t in trace], ['A', 'A', 'V'])
        self.assertEqual(trace[2]['fact'], 'Between 3 and 10 s the screen shows a car.')
        # LLP: the dog barks a second time while no dog is on screen -> only the first counts
        self.assertEqual(self.ans('count_occurrences', llp_toy(), 'dog'), 1)

    def test_new_family_negatives(self):
        tb = unav_toy()
        fam = BY_NAME['count_occurrences']
        c, val, trace, outs = run_family('count_occurrences', tb)[repr('dog')]
        types = [t for t, _ in fam.negs(tb, c, outs, random.Random(0))]
        self.assertIn('slip', types)
        fam = BY_NAME['after_ends']
        c, val, trace, outs = run_family('after_ends', tb)[repr('car')]
        negs = fam.negs(tb, c, outs, random.Random(0))
        v2, _, _ = execute(c['program'], tb, dict(negs)['wrong_time'])
        self.assertEqual(v2, 'siren')

    def test_no_mirrored_cross_order(self):
        tb = unav_toy()
        keys = [c['key'] for c in BY_NAME['cross_order'].cands(tb)]
        pairs = [tuple(sorted(k)) for k in keys]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertTrue(all(x != y for x, y in keys))
        self.assertEqual(len(pairs), 3)  # dog-car, dog-siren, car-siren, one orientation each

    def test_size_aware_balance(self):
        its = []
        for v, n in (('a', 900), ('b', 300), ('c', 120), ('d', 8), ('e', 4)):  # two rare values in a big group
            its += [{'family': 'seen_at', 'source': 'llp', 'split': 'train', 'answer_type': 'class',
                     'balance_key': v, 'cue_match': None} for _ in range(n)]
        rep = generate.balance(its, min_frac=0.01, big_group=500, max_discard_big=0.95)['seen_at|llp|train']
        self.assertEqual(rep['min_n'], 14)  # ceil(1% of 1332)
        self.assertEqual(rep['status'], 'ok')
        kept = Counter(i['balance_key'] for i in its if i['kept'])
        self.assertEqual(kept, Counter({'a': 180, 'b': 180, 'c': 120}))
        old = [dict(i, kept=None) for i in its]  # the previous rule (min_n 3, max discard 0.85) drops the group
        rep_old = generate.balance(old, min_frac=0, big_group=10 ** 9)['seen_at|llp|train']
        self.assertTrue(rep_old['status'].startswith('unbalanceable'))

    def test_wording(self):
        from avgen import vocab
        self.assertEqual(vocab.seen('thunder'), 'thunder')
        self.assertEqual(vocab.heard('raining'), 'rain')
        self.assertEqual(vocab.seen('playing badminton'), 'someone playing badminton')
        self.assertEqual(vocab.seen('dog howling'), 'a dog howling')
        tb = unav_toy()
        tb.events = [Event('v0', 'V', 'people sneezing', 2.0, 4.0)]
        self.assertEqual(execute([{'op': 'nth', 'stream': 'V', 'args': {'stream': 'V', 'cls': 'people sneezing',
                                                                         'k': 1}}], tb)[1][0]['fact'],
                         'People sneezing first appear on screen at 2 s.')


class TestTextOnly(unittest.TestCase):
    def test_prompt_letter_baselines(self):
        from avgen import textonly
        it = {'question': 'Is it?', 'mc': None}
        self.assertEqual(textonly.prompt(it), 'You are given only the question.\nIs it?\nAnswer briefly.')
        it_mc = {'question': 'Is it?', 'mc': {'question': 'Is it?\nA. yes\nB. no\nAnswer with the option\'s letter.',
                                              'gold': 'B'}}
        self.assertTrue(textonly.prompt(it_mc).endswith("letter."))
        self.assertEqual(textonly.mc_letter('B. no'), 'B')
        self.assertTrue(textonly.correct(it_mc, 'B'))
        short = [{'family': 'visible_ever', 'answer_type': 'yesno', 'answer_value': v, 'accepted_answers': [v]}
                 for v in ['yes'] * 3 + ['no']]
        it_c = {'mc': None, 'answer_type': 'class', 'answer_value': 'dog', 'accepted_answers': answers.accepted('class', 'dog', 'V')}
        self.assertTrue(textonly.lenient(it_c, 'Well, probably a dog barking somewhere.'))
        self.assertFalse(textonly.correct(it_c, 'Well, probably a dog barking somewhere.'))
        it_y = {'mc': None, 'answer_type': 'yesno', 'answer_value': 'no', 'accepted_answers': ['no']}
        self.assertTrue(textonly.lenient(it_y, 'I think no, it is not shown.'))
        self.assertFalse(textonly.lenient(it_y, 'Yes or no, hard to say.'))
        maj, ch, ans = textonly.baselines(short)
        self.assertEqual((maj, ch, ans), (0.75, 0.5, 'yes'))


class TestGrammar(unittest.TestCase):
    PLURAL = ('people sneezing', 'children shouting, screaming')  # VGGSounder / UnAV labels with plural subjects
    MASS = ('thunder', 'raining')
    BAD = re.compile(r"\b(Is|is|Does|does) (people|children)\b|\b(people sneezing|children|people) (first )?"
                     r"(appears|stops|ends|starts|begins|comes|is)\b|\b(Are|are|Do|do) (thunder|rain)\b|"
                     r"(?<!does )(?<!Does )\b(thunder|rain) (first )?(appear|stop|end|start|begin|come|are)\b|"
                     r"people sneezing.{0,40}\bits\b")

    def slots(self, cls):
        from avgen import vocab
        return {'sound': vocab.heard(cls), 'seen': vocab.seen(cls), 'sound_x': vocab.heard(cls),
                'sound_y': vocab.heard(cls), 'seen_y': vocab.seen(cls), 'ord': 'second', 't': '4', 'p': 'on the left'}

    def test_every_template_agrees(self):
        n = 0
        for f in FAMILIES:
            for src, ts in f.templates.items():
                for t in ts:
                    for cls in self.PLURAL + self.MASS:
                        q = generate.fill(t, self.slots(cls))
                        self.assertNotIn('[', q, (f.name, t))
                        self.assertNotIn('{', q, (f.name, t))
                        self.assertIsNone(self.BAD.search(q), (f.name, src, q))
                        n += 1
        self.assertGreater(n, 100)
        q = generate.fill('[Is|Are:seen] {seen} ever shown on screen?', self.slots('children shouting, screaming'))
        self.assertEqual(q, 'Are children ever shown on screen?')
        q = generate.fill('[Is|Are:seen] {seen} ever shown on screen?', self.slots('thunder'))
        self.assertEqual(q, 'Is thunder ever shown on screen?')

    def test_chains_agree(self):
        for cls in self.PLURAL + self.MASS:
            tb = unav_toy()
            tb.events = [Event('v0', 'V', cls, 1.0, 3.0), Event('a0', 'A', cls, 1.0, 3.0, src='v0'),
                         Event('v1', 'V', cls, 6.0, 8.0), Event('a1', 'A', cls, 6.0, 8.0, src='v1')]
            items, _ = generate.generate([tb], seed=0)
            for it in items:
                for text in [it['chain']] + [n['chain'] for n in it['negatives']]:
                    self.assertIsNone(self.BAD.search(text), (cls, it['family'], text))


class TestSingleStream(unittest.TestCase):
    VISUAL = re.compile(r"\b(screen|visible|appears?|frame|shows?|see|seen|left|right|centre|off-screen|view)\b", re.I)
    AUDIO = re.compile(r"\b(hears?|heard|hearing|sounds?|audible|listen\w*|voice)\b", re.I)

    def build(self, stream):
        from avgen import single
        fams = single.AUDIO_FAMILIES if stream == 'A' else single.VISION_FAMILIES
        tabs = [t for t in (single.strip(mk(), stream) for mk in ALL) if t is not None]
        for t in tabs:
            self.assertTrue(all(e.stream == stream and e.start is not None for e in t.events))
            self.assertTrue(all(e.src is None for e in t.events))
        items, _ = generate.generate(tabs, seed=0, families=fams)
        return fams, items

    def check(self, stream, bad):
        fams, items = self.build(stream)
        self.assertTrue(items)
        hit = Counter(i['family'] for i in items)
        self.assertEqual([f.name for f in fams if hit[f.name] == 0], [])  # every family has a toy item
        for it in items:
            self.assertTrue(set(it['streams']) <= {stream}, it['streams'])
            self.assertFalse(it['uses_both'])
            self.assertTrue(all(f['stream'] == stream for f in it['facts']), it['id'])
            for text in [it['question'], it['chain']] + [n['chain'] for n in it['negatives']]:
                self.assertIsNone(bad.search(text), (it['family'], text))

    def test_audio_only_never_mentions_vision(self):
        self.check('A', self.VISUAL)

    def test_vision_only_never_mentions_audio(self):
        self.check('V', self.AUDIO)

    def test_duration_chain_states_interval(self):
        fams, items = self.build('V')
        for it in items:
            if it['family'] == 'v_duration':
                self.assertRegex(it['chain'], r'on screen from [\d.]+ to [\d.]+ s, so it lasts')

    def test_offscreen_becomes_plain_vehicle_sound(self):
        from avgen import single
        tb = single.strip(urbansas_toy(), 'A')
        self.assertIn('vehicle sound', {e.cls for e in tb.events})
        self.assertNotIn('vehicle', {e.cls for e in tb.events})

    def test_sample_train(self):
        from avgen import single
        its = [{'id': str(i), 'kept': True, 'split': 'train' if i % 5 else 'test', 'discard_reason': None}
               for i in range(100)]
        r = single.sample_train(its, 30, 0)
        self.assertEqual(r['train_kept'], 30)
        self.assertEqual(sum(i['kept'] for i in its if i['split'] == 'test'), 20)  # held-out untouched


class TestSplits(unittest.TestCase):
    def test_groups_and_fraction(self):
        from avgen import splits
        tabs = []
        for i in range(2000):
            yt = f'{i:011d}'
            for src in ('llp', 'vggsounder'):
                tb = vgg_toy()
                tb.source, tb.clip, tb.id = src, f'{yt}_000010', f'{src}/{yt}'
                tabs.append(tb)
        for m in range(30):
            for w in range(10):
                tb = ava_toy()
                tb.clip, tb.meta = f'm{m}_{w}', {'movie': f'm{m}', 'speech_complete': True}
                tabs.append(tb)
        sp = splits.assign(tabs, frac=0.2, seed=0)
        by_yt = {}
        for tb in tabs:
            k = splits.group_key(tb)
            self.assertEqual(by_yt.setdefault(k, tb.split), tb.split)  # one decision per video / movie
        self.assertAlmostEqual(sp['stats']['llp']['test_frac'], 0.2, delta=0.03)
        self.assertEqual(sp['stats']['llp']['test'], sp['stats']['vggsounder']['test'])
        self.assertEqual(sp['stats']['ava']['test'], 60)  # 6 whole movies of 10 windows


if __name__ == '__main__':
    unittest.main()
