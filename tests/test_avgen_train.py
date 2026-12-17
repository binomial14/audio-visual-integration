"""CPU tests for src/avgen_train (no model, no data). Run: python -I tests/test_avgen_train.py"""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from avgen_train import data  # noqa: E402
from avgen_train.train_sft import checkpoints, example_order, lr_factor, step_ends  # noqa: E402

ITEM = {"id": "x", "question": "At what time does someone on screen first speak?",
        "chain": "You first hear someone speaking from 4 to 5 s. So it starts at 4 s. Answer: 4 s.",
        "answer_type": "time", "answer_value": 4.01, "accepted_answers": ["4", "4 s"], "mc": None}
MC = dict(ITEM, mc={"question": "At what time?\nA. 10 s\nB. 4 s\nAnswer with the option's letter.",
                    "options": ["10 s", "4 s"], "gold": "B"})


class TestData(unittest.TestCase):
    def test_prompt(self):
        self.assertEqual(data.prompt(ITEM, "av"), "You are given a video with audio.\nAt what time does someone on "
                                                  "screen first speak?\nAnswer with a short phrase.")
        self.assertTrue(data.prompt(ITEM, "t").startswith("You are given only the question.\n"))
        self.assertEqual(data.prompt(MC, "a"), "You are given an audio clip.\n" + MC["mc"]["question"])

    def test_target(self):
        self.assertEqual(data.target(ITEM), ITEM["chain"])
        self.assertEqual(data.target(MC), "You first hear someone speaking from 4 to 5 s. So it starts at 4 s. "
                                          "Answer: B.")

    def test_setting(self):
        self.assertEqual(data.setting_of(ITEM, None), "av")
        self.assertEqual(data.setting_of(dict(ITEM, input_streams="none"), None), "t")
        self.assertEqual(data.setting_of(dict(ITEM, input_streams="a"), "v"), "v")
        with self.assertRaises(ValueError):
            data.setting_of(ITEM, "x")

    def test_extract_and_score(self):
        self.assertEqual(data.extract_answer("chain. Answer: 4 s."), "4 s")
        self.assertEqual(data.extract_answer("a. Answer: x. Answer: dog barking\nmore"), "dog barking")
        self.assertIsNone(data.extract_answer("no answer here"))
        calls = []
        fake = lambda p, t, g, a: calls.append((p, t, g)) or p == "4 s"  # noqa: E731
        self.assertTrue(data.is_correct(ITEM, "4 s", fake))
        self.assertEqual(calls[-1], ("4 s", "time", 4.01))
        self.assertFalse(data.is_correct(ITEM, None, fake))
        self.assertTrue(data.is_correct(MC, "B", fake))
        self.assertTrue(data.is_correct(MC, "(B) 4 s", fake))
        self.assertFalse(data.is_correct(MC, "A", fake))


class TestSchedule(unittest.TestCase):
    def test_checkpoints(self):
        self.assertEqual(checkpoints(2837, 1), [709, 1418, 2128, 2837])
        self.assertEqual(checkpoints(2837, 2), [709, 1418, 2128, 2837, 3546, 4256, 4965, 5674])
        self.assertEqual(checkpoints(2, 1), [1, 2])

    def test_continuation_same_schedule(self):
        # the LR at every step of epoch 1 is the same whether the run stops at 1 epoch or goes on to 2
        spe = 100
        horizon = 2 * spe
        self.assertAlmostEqual(lr_factor(spe, 20, horizon), 0.5 * (1 + math.cos(math.pi * (spe - 20) / (horizon - 20))))
        self.assertGreater(lr_factor(spe, 20, horizon), 0.4)
        self.assertAlmostEqual(lr_factor(horizon, 20, horizon), 0.0)
        o1, o2 = example_order(30, 60, 0), example_order(30, 120, 0)
        self.assertEqual(o1, o2[:60])  # the 2-epoch order begins with the 1-epoch order

    def test_lr(self):
        self.assertAlmostEqual(lr_factor(0, 20, 100), 1 / 20)
        self.assertAlmostEqual(lr_factor(19, 20, 100), 1.0)
        self.assertAlmostEqual(lr_factor(20, 20, 100), 1.0)
        self.assertAlmostEqual(lr_factor(60, 20, 100), 0.5)
        self.assertAlmostEqual(lr_factor(100, 20, 100), 0.0)

    def test_partial_last_step(self):
        # 22,694 examples / 8: 2,836 full steps and a last step of 6 examples, so the final checkpoint is step 2,837
        n = 22694
        ends = [e for e in range(n) if step_ends(e, 8, n)]
        self.assertEqual(len(ends), 2837)
        self.assertEqual(len(ends), math.ceil(n / 8))
        self.assertEqual(ends[-1], n - 1)
        self.assertEqual(len([e for e in range(16) if step_ends(e, 8, 16)]), 2)  # no extra step when it divides

    def test_order(self):
        o = example_order(5, 12, 0)
        self.assertEqual(len(o), 12)
        self.assertEqual(sorted(o[:5]), list(range(5)))  # every pass covers every item once
        self.assertEqual(sorted(o[5:10]), list(range(5)))
        self.assertEqual(o, example_order(5, 12, 0))


if __name__ == "__main__":
    unittest.main(verbosity=1)
