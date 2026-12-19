"""CPU tests for src/modality_probe (no model, no data). Run: python -I tests/test_modality_probe.py"""
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modality_probe import labels, orders, parse, prompts, summarize  # noqa: E402

OPTS = ["red", "blue", "green", "yellow"]


class TestOrders(unittest.TestCase):
    def test_all_24(self):
        o = orders.all_orders(4)
        self.assertEqual(len(o), 24)
        self.assertEqual(len(set(o)), 24)
        self.assertEqual(o[0], (0, 1, 2, 3))

    def test_fixed_last(self):
        o = orders.all_orders(5, n_fixed=1)
        self.assertEqual(len(o), 24)
        self.assertTrue(all(x[-1] == 4 for x in o))
        self.assertEqual(sorted(set(x[:4] for x in o)), sorted(orders.all_orders(4)))

    def test_cyclic(self):
        c = orders.cyclic_orders(4)
        self.assertEqual(c, [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2)])
        for slot in range(4):  # Latin square: every option at every slot once
            self.assertEqual(sorted(x[slot] for x in c), [0, 1, 2, 3])
        c5 = orders.cyclic_orders(5, 1)
        self.assertTrue(all(x[-1] == 4 for x in c5) and len(c5) == 4)

    def test_cyclic_subset_of_all(self):
        a = orders.all_orders(5, 1)
        idx = orders.cyclic_indices(a, 5, 1)
        self.assertEqual([a[i] for i in idx], orders.cyclic_orders(5, 1))
        with self.assertRaises(ValueError):
            orders.cyclic_indices(a[:3], 5, 1)

    def test_random(self):
        r = orders.orders_for("random:6", 4, 0, random.Random(0))
        self.assertEqual(len(set(r)), 6)
        self.assertEqual(r, orders.orders_for("random:6", 4, 0, random.Random(0)))
        self.assertEqual(len(orders.orders_for("random:99", 4, 0, random.Random(0))), 24)

    def test_identity(self):
        self.assertEqual(orders.orders_for("identity", 4, 0, random.Random(0)), [(0, 1, 2, 3)])
        self.assertEqual(orders.orders_for("identity", 5, 1, random.Random(0)), [(0, 1, 2, 3, 4)])

    def test_bad(self):
        with self.assertRaises(ValueError):
            orders.orders_for("some", 4, 0, random.Random(0))
        with self.assertRaises(ValueError):
            orders.all_orders(3, 3)


class TestParse(unittest.TestCase):
    def mc(self, s, shown=OPTS):
        return parse.parse_mc(s, shown)

    def test_letters(self):
        for s, want in [("B", 1), ("B.", 1), ("(B)", 1), ("**B**", 1), ("b", 1), (" C\n", 2), ("[D]", 3), ("A)", 0),
                        ("B. blue", 1), ("(B) blue", 1), ("B: blue", 1), ("**B**. blue", 1), ("B\nbecause", 1),
                        ("The answer is B", 1), ("The answer is B.", 1), ("Answer: (C)", 2), ("answer: D", 3),
                        ("I choose option C.", 2), ("The correct choice is **A**", 0)]:
            self.assertEqual(self.mc(s), want, s)

    def test_chain_then_answer(self):
        self.assertEqual(self.mc("The bark is the 2nd sound, when the blue ball lands. Answer: B."), 1)
        self.assertEqual(self.mc("A ball lands first... so the answer: red. Answer: (D)"), 3)
        self.assertEqual(self.mc("You hear it at 2 s. Answer: yellow."), 3)
        self.assertEqual(self.mc("Answer: C"), 2)

    def test_hedged(self):
        for s, want in [("Hmm, I'd say it's D. What do you", 3), ("Hmm, let me think. It's C. What do", 2),
                        ("Hmm, I'd go with B. What do you think", 1), ("I think it's D. What do you think?", 3),
                        ("Hmm, let me think. Oh, it's C.", 2), ("Hmm, I'd say D. What do you think?", 3),
                        ("It's A", 0)]:
            self.assertEqual(self.mc(s), want, s)
        for s in ["It's A good question", "I think it's a tough one.", "Hmm, I'm not sure which audio and video you're",
                  "I'd say it's E."]:
            self.assertIsNone(self.mc(s), s)

    def test_text_answers(self):
        self.assertEqual(self.mc("yellow"), 3)
        self.assertEqual(self.mc("Yellow."), 3)
        self.assertEqual(self.mc("Green ball"), 2)
        self.assertIsNone(self.mc("red or blue"))
        self.assertEqual(self.mc("put mug", ["wash v60", "put mug", "rinse v60", "none of the above"]), 1)
        # an option that extends another: the longest one the reply starts with
        nested = ["take celery", "take celery stick", "x", "y"]
        self.assertEqual(self.mc("take celery", nested), 0)
        self.assertEqual(self.mc("Take celery stick.", nested), 1)
        self.assertEqual(self.mc("take celery now", nested), 0)

    def test_rejects(self):
        for s in ["I cannot hear the audio.", "", "A red ball lands first", "E", "The answer is a red-ish thing",
                  "Sorry, I can't determine that."]:
            self.assertIsNone(self.mc(s), s)
        self.assertEqual(self.mc("E", OPTS + ["none of the above"]), 4)

    def test_yn(self):
        for s, want in [("yes", "yes"), ("Yes.", "yes"), ("No,", "no"), ("**No**", "no"), ("NO", "no"),
                        ("I think yes", "yes"), ("yes or no", None), ("maybe", None)]:
            self.assertEqual(parse.parse_yn(s), want, s)

    def test_yn_chain(self):  # reasoning replies: the text after the last "Answer:" decides
        for s, want in [("You first hear a dog, but no dog is visible. Answer: yes.", "yes"),
                        ("Yes, there is a car, and the engine sound matches.\nAnswer: No", "no"),
                        ("answer: maybe. Overall no sound of rain. Answer: **No**", "no"),
                        ("No horn is heard, yes. Answer:", None), ("Answer: yes or no", None),
                        ("Answer: unclear, but no.", "no")]:
            self.assertEqual(parse.parse_yn(s), want, s)


class TestPrompts(unittest.TestCase):
    item = {"question": "What color is the ball?", "options": OPTS, "fmt": "mc", "style": "default"}

    def test_default_all_settings(self):
        o = (1, 0, 2, 3)
        texts = {s: prompts.user_text(self.item, s, o) for s in prompts.SETTINGS}
        self.assertEqual(texts["av"], "You are given a video with audio.\nWhat color is the ball?\nA. blue\nB. red\n"
                                      "C. green\nD. yellow\nAnswer with the option's letter.")
        for s, t in texts.items():  # only the input line differs
            self.assertEqual(t.split("\n")[0], prompts.PREAMBLE[s])
            self.assertEqual(t.split("\n")[1:], texts["av"].split("\n")[1:])

    def test_styles(self):
        dv = dict(self.item, style="dave", options=OPTS + ["none of the above"])
        t = prompts.user_text(dv, "a", (0, 1, 2, 3, 4))
        self.assertIn("What color is the ball? Answer using one of the following options:\n(A) red", t)
        self.assertTrue(t.startswith("You are given an audio clip.\n"))
        self.assertTrue(t.endswith("(E) none of the above\nAnswer only with the letter corresponding to the choice."))
        fb = prompts.user_text(dict(self.item, style="fourball"), "v", (0, 1, 2, 3))
        self.assertTrue(fb.endswith("Reply with only one letter: A, B, C, or D."))
        do = prompts.user_text(dict(self.item, style="dailyomni"), "v", (0, 1, 2, 3))
        self.assertTrue(do.startswith("Your task is to accurately answer multiple-choice questions based on the "
                                      "given video.\n"))
        self.assertIn("Question: What color is the ball?\nChoices:\nA. red", do)
        av = prompts.user_text(dict(self.item, style="dailyomni"), "av", (0, 1, 2, 3))
        self.assertIn("based on the given video and audio together.", av)

    def test_question_verbatim(self):
        q = "In this video, what is shown?"
        for s in prompts.SETTINGS:
            self.assertIn(q, prompts.user_text(dict(self.item, question=q), s, (0, 1, 2, 3)))

    def test_yn(self):
        it = {"question": "Is it red?", "options": [], "fmt": "yn"}
        t = prompts.user_text(it, "t", ())
        self.assertEqual(t, "You are given only the question.\nIs it red?\nAnswer yes or no.")
        self.assertEqual(prompts.user_text(it, "t", (0,)), t)  # form 0 = the original single form
        forms = [prompts.user_text(it, "a", o) for o in orders.yn_orders("all", len(prompts.YN_FORMS))]
        self.assertEqual([f.split("\n")[-1] for f in forms], list(prompts.YN_FORMS))
        self.assertEqual(prompts.YN_FORMS[1], "Answer no or yes.")
        self.assertTrue(all(f.split("\n")[:-1] == forms[0].split("\n")[:-1] for f in forms))

    def test_yn_orders(self):
        self.assertEqual(orders.yn_orders("all", 4), [(0,), (1,), (2,), (3,)])
        self.assertEqual(orders.yn_orders("yn:1,2,3", 4), [(1,), (2,), (3,)])
        with self.assertRaises(ValueError):
            orders.yn_orders("yn:4", 4)


class TestLabels(unittest.TestCase):
    def test_needed(self):
        f = Fraction(2, 3)
        self.assertEqual(labels.needed(24, f), 16)
        self.assertEqual(labels.needed(4, f), 3)
        self.assertEqual(labels.needed(3, f), 2)
        self.assertEqual(labels.needed(4, Fraction(1)), 4)
        self.assertEqual(labels.needed(4, Fraction(1, 2)), 2)
        self.assertTrue(labels.is_solved(16, 24, f))
        self.assertFalse(labels.is_solved(15, 24, f))

    def test_label(self):
        S = lambda t, a, v, av: {"t": t, "a": a, "v": v, "av": av}  # noqa: E731
        self.assertEqual(labels.label(S(1, 1, 1, 1)), "TEXT")
        self.assertEqual(labels.label(S(0, 1, 0, 1)), "A")
        self.assertEqual(labels.label(S(0, 0, 1, 0)), "V")
        self.assertEqual(labels.label(S(0, 1, 1, 0)), "A|V")
        self.assertEqual(labels.label(S(0, 0, 0, 1)), "A+V")
        self.assertEqual(labels.label(S(0, 0, 0, 0)), "UNSOLVED")
        both = labels.combine([S(0, 0, 0, 1), S(0, 1, 0, 0)])
        self.assertEqual(labels.label(both), "A")

    def test_luck_and_bootstrap(self):
        self.assertAlmostEqual(labels.luck_floor(4, Fraction(3, 4), 4), 13 / 256)
        exact = 1 - sum(math.comb(24, j) * 0.25 ** j * 0.75 ** (24 - j) for j in range(16))
        self.assertAlmostEqual(labels.luck_floor(24, Fraction(2, 3), 4), exact)
        self.assertLess(labels.luck_floor(24, Fraction(2, 3), 4), 1e-4)
        b = labels.bootstrap(["A+V"] * 3 + ["TEXT"] * 7, 500, 0)
        self.assertAlmostEqual(b["A+V"][0], 0.3)
        self.assertLessEqual(b["A+V"][1], 0.3)
        self.assertGreaterEqual(b["A+V"][2], 0.3)
        self.assertTrue(math.isclose(sum(v[0] for v in b.values()), 1.0))
        with self.assertRaises(ValueError):
            labels.parse_frac("3/2")

    def test_cluster_bootstrap(self):
        # two clusters of identical labels: any resample is all-A, all-B or half-half
        b = labels.bootstrap(["A"] * 5 + ["V"] * 5, 300, 0, clusters=[1] * 5 + [2] * 5)
        self.assertAlmostEqual(b["A"][0], 0.5)
        self.assertEqual((b["A"][1], b["A"][2]), (0.0, 1.0))


def _yn_row(item, form, p_yes, gold, mode="all|reuse", model="m", setting="t"):
    pick = "yes" if p_yes > 0.5 else "no"
    return {"bench": "b", "model": model, "item_id": item, "setting": setting, "mode": mode, "k": 0,
            "order": [] if mode == "all|reuse" else [form], "order_idx": 0, "n_orders": 1, "gold": gold,
            "letter_p": [p_yes, 1 - p_yes], "parsed_slot": pick, "picked": pick, "correct": pick == gold}


class TestYesNoSummary(unittest.TestCase):
    def test_merge_forms(self):
        rows = [_yn_row("x", 0, 0.9, "yes")] + [_yn_row("x", f, 0.9, "yes", mode="yn:1,2,3|reuse") for f in (1, 2, 3)]
        moved = summarize.merge_yn_forms(rows, "all|reuse", ["yn:1,2,3|reuse"])
        self.assertEqual(moved, 3)
        g = summarize.groups(rows)
        rs = g[("b", "m", "x", "t")]
        self.assertEqual([r["order"] for r in rs], [[0], [1], [2], [3]])
        self.assertTrue(all(r["n_orders"] == 4 for r in rs))

    def test_extra_modes(self):
        self.assertEqual(summarize.extra_modes("yn:1,2,3|reuse"), ["yn:1,2,3|reuse"])
        self.assertEqual(summarize.extra_modes("a|reuse;yn:1,2|reuse"), ["a|reuse", "yn:1,2|reuse"])

    def test_bias_corrected_and_balanced(self):
        # a model that always leans yes: raw accuracy = share of gold-yes; corrected keeps the ranking only
        rows = [_yn_row("y1", 1, 0.95, "yes"), _yn_row("y2", 1, 0.9, "yes"),
                _yn_row("n1", 1, 0.7, "no"), _yn_row("n2", 1, 0.6, "no")]
        self.assertEqual(summarize.balanced_acc(rows), 0.5)
        bc = summarize.bias_corrected(rows)
        self.assertEqual([r["correct"] for r in bc], [True, True, True, True])
        self.assertEqual(summarize.balanced_acc(bc), 1.0)
        self.assertTrue(rows[2]["correct"] is False)  # originals untouched


class TestGroupScores(unittest.TestCase):
    def test_all_solved(self):
        sol = lambda av: {"t": False, "a": False, "v": False, "av": av}  # noqa: E731
        L = {("b", "m", i): {"solved": sol(i != "x4"), "task_type": "tt"} for i in ("x1", "x2", "x3", "x4")}
        L.update({("b", "m", i): {"solved": sol(True), "task_type": "tt"} for i in ("y1", "y2")})
        grp = {("b", i): i[0] for i in ("x1", "x2", "x3", "x4", "y1", "y2")}
        rows = {(r["task_type"], r["setting"]): r for r in summarize.group_scores(L, grp)}
        self.assertEqual(rows[("all", "av")]["groups_all_solved"], 1)
        self.assertEqual(rows[("all", "av")]["groups"], 2)
        self.assertAlmostEqual(rows[("all", "av")]["item_solved"], 5 / 6, places=4)
        self.assertEqual(rows[("all", "t")]["groups_all_solved"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
