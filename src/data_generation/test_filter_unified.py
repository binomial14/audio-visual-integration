
import unittest

from filter_unified import should_keep


class TestUnifiedFilter(unittest.TestCase):
    def setUp(self):
        self.item = {
            "modality_label": "Audio-Visual",
            "question_type": "Counting",
            "verification_status": "pending",
            "question": "How many instruments are sounding?",
            "answer": "two",
            "meta": {"video_origin": "real"},
        }

    def test_real_av_candidate(self):
        keep, reason = should_keep(
            self.item, "Audio-Visual", None, "real"
        )
        self.assertTrue(keep)
        self.assertEqual(reason, "candidate")

    def test_reject_fake_video(self):
        keep, reason = should_keep(
            self.item, "Audio-Visual", None, "fake"
        )
        self.assertFalse(keep)
        self.assertEqual(reason, "video_origin_mismatch")

    def test_reject_visual_only_label(self):
        keep, reason = should_keep(
            self.item, "Visual", None, "real"
        )
        self.assertFalse(keep)
        self.assertEqual(reason, "modality_mismatch")

    def test_question_type_filter(self):
        keep, reason = should_keep(
            self.item, "Audio-Visual", "Temporal", "real"
        )
        self.assertFalse(keep)
        self.assertEqual(reason, "question_type_mismatch")

    def test_unresolved_placeholder(self):
        item = dict(self.item)
        item["question"] = "What is on the <LR>?"

        keep, reason = should_keep(
            item, "Audio-Visual", None, "real"
        )

        self.assertFalse(keep)
        self.assertEqual(reason, "unresolved_placeholder")


if __name__ == "__main__":
    unittest.main()
