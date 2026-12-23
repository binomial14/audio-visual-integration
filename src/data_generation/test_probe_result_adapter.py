
import unittest

from probe_result_adapter import convert_probe_row


class TestProbeResultAdapter(unittest.TestCase):

    def test_solved_four_choices(self):
        row = {
            "item_id": "avqa_101",
            "probe": "omni_av",
            "k": "4",
            "n_correct": "3",
            "pred_orig": "2",
        }

        result = convert_probe_row(row)

        self.assertTrue(result["solved"])
        self.assertEqual(result["modality"], "audio_visual")
        self.assertEqual(result["accuracy"], 0.75)

    def test_unsolved_four_choices(self):
        row = {
            "item_id": "avqa_102",
            "probe": "qwen_text",
            "k": "4",
            "n_correct": "2",
            "pred_orig": "1",
        }

        result = convert_probe_row(row)

        self.assertFalse(result["solved"])
        self.assertEqual(result["accuracy"], 0.5)

    def test_three_choices_require_all_correct(self):
        row = {
            "item_id": "avqa_103",
            "probe": "qwen_audio",
            "k": "3",
            "n_correct": "2",
            "pred_orig": "0",
        }

        result = convert_probe_row(row)

        self.assertFalse(result["solved"])

    def test_unknown_probe_rejected(self):
        row = {
            "item_id": "avqa_104",
            "probe": "unknown_model",
            "k": "4",
            "n_correct": "4",
            "pred_orig": "0",
        }

        with self.assertRaises(ValueError):
            convert_probe_row(row)

    def test_invalid_correct_count_rejected(self):
        row = {
            "item_id": "avqa_105",
            "probe": "omni_av",
            "k": "4",
            "n_correct": "5",
            "pred_orig": "0",
        }

        with self.assertRaises(ValueError):
            convert_probe_row(row)


if __name__ == "__main__":
    unittest.main()
