"""CPU tests for src/modality_probe (no model, no data). Run: python -I tests/test_modality_probe.py"""
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modality_probe import labels, orders, parse, prompts  # noqa: E402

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
        t = prompts.user_text({"question": "Is it red?", "options": [], "fmt": "yn"}, "t", ())
        self.assertEqual(t, "You are given only the question.\nIs it red?\nAnswer yes or no.")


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


if __name__ == "__main__":
    unittest.main(verbosity=1)
