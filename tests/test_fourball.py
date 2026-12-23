"""CPU tests for src/fourball (no model, no data): prompts, answer / description parsers, p_comp composition and the
protocol-B helpers. Run: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fourball import decomp as D  # noqa: E402
from fourball import eval_protob as E  # noqa: E402
from fourball.analyze import compose  # noqa: E402


class TestPrompts(unittest.TestCase):
    def test_mcq(self):
        self.assertEqual(D.mcq(D.Q, D.COLORS),
                         "What color is the ball that first lands when the bark is heard?\n"
                         "A. red\nB. blue\nC. green\nD. yellow\nReply with only one letter: A, B, C, or D.")
        self.assertEqual(D.rot(D.COLORS, 1), ["blue", "green", "yellow", "red"])

    def test_oracle_text(self):
        self.assertEqual(D.oracle_text(["green", "red", "yellow", "blue"], 2),
                         "The balls land in this order: green, red, yellow, blue. "
                         "The four sounds are: beep, beep, bark, beep.")

    def test_protob_prompts(self):
        self.assertEqual(E.mcq_k(E.WORDINGS["W2"], D.COLORS),
                         "Which ball lands at the same moment as the dog bark?\n"
                         "A. red\nB. blue\nC. green\nD. yellow\nReply with only one letter: A, B, C, or D.")
        self.assertEqual(E.reply(2), "Reply with only one letter: A or B.")
        self.assertTrue(E.cot_body("Q?", ["x", "y"]).endswith("B. y\n" + E.COT))
        # the letter-style four-ball prompt equals decomp's for the original wording
        self.assertEqual(E.mcq_k(D.Q, D.COLORS), D.mcq(D.Q, D.COLORS))


class TestParsers(unittest.TestCase):
    def test_parse_answer(self):
        self.assertEqual(D.parse_answer("Landing order: red\nAnswer: B"), "B")
        self.assertEqual(D.parse_answer("Answer: A\nwait\nAnswer: **(C)**"), "C")
        self.assertEqual(D.parse_answer("Bark: 2nd sound\nD"), "D")  # bare final letter
        self.assertIsNone(D.parse_answer("so the answer is B."))

    def test_parse_struct(self):
        p = D.parse_struct("Landing order: green, red, yellow, blue\nSounds: beep, bark, beep, beep\nAnswer: A")
        self.assertEqual((p["o_hat"], p["s_hat"], p["answer"], p["o_status"], p["s_status"]),
                         (["green", "red", "yellow", "blue"], 1, "A", "ok", "ok"))
        p = D.parse_struct("Landing order: red, red, blue, green\nSounds: bark, bark, beep, beep\nAnswer: A")
        self.assertEqual((p["o_status"], p["s_status"], p["o_hat"], p["s_hat"]), ("invalid", "invalid", None, None))
        p = D.parse_struct("Bark: 3rd sound\nAnswer: C")
        self.assertEqual((p["s_hat"], p["s_status"], p["o_status"]), (2, "ok", "missing"))

    def test_parse_free(self):
        p = D.parse_free("The red ball lands, then the blue ball lands. Green falls next and yellow drops last. "
                         "A dog barks at the second landing.\nAnswer: B")
        self.assertEqual(p["o_kw"], ["red", "blue", "green", "yellow"])
        self.assertEqual((p["s_kw"], p["answer"], p["mentions_bark"]), (1, "B", True))

    def test_tf_prefix(self):
        self.assertEqual(D.tf_prefix("Sounds: beep\nAnswer: B"), "Sounds: beep\nAnswer:")
        self.assertEqual(D.tf_prefix("Bark: 1st sound\nC"), "Bark: 1st sound\nAnswer:")  # bare letter dropped
        self.assertEqual(D.tf_prefix("the answer is B.  "), "the answer is B.\nAnswer:")

    def test_chain_prefix(self):
        self.assertEqual(E.chain_prefix("You hear a bark ... red. answer: A. Answer: B"), "You hear a bark ... red. answer:")
        self.assertEqual(E.chain_prefix("no marker here \n"), "no marker here\nAnswer:")


class TestCompose(unittest.TestCase):
    def test_deterministic_cues(self):
        o = ["green", "red", "yellow", "blue"]
        pv = np.array([[float(D.COLORS[c] == o[j]) for c in range(4)] for j in range(4)])
        for s in range(4):
            pa = np.eye(4)[s]
            self.assertEqual(D.COLORS[int(np.argmax(compose(pa, pv)))], o[s])

    def test_mixture(self):
        pa = np.array([0.5, 0.25, 0.25, 0.0])
        pv = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 0.0, 1.0]])
        want = 0.5 * pv[0] + 0.25 * pv[1] + 0.25 * pv[2]
        np.testing.assert_allclose(compose(pa, pv), want)
        self.assertAlmostEqual(float(compose(pa, pv).sum()), 1.0)


class TestProtocolB(unittest.TestCase):
    def test_solved(self):
        self.assertTrue(E.solved(3, 4))
        self.assertFalse(E.solved(2, 4))
        self.assertTrue(E.solved(3, 3))
        self.assertFalse(E.solved(2, 3))


if __name__ == "__main__":
    unittest.main()
