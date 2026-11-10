
import unittest

from validate_probe_join import validate_join


class TestProbeJoin(unittest.TestCase):

    def setUp(self):
        self.items = [
            {"item_id": "avqa_101"},
            {"item_id": "avqa_102"},
            {"item_id": "avqa_103"},
        ]

        self.results = [
            {"item_id": "avqa_101", "probe": "qwen_text"},
            {"item_id": "avqa_101", "probe": "omni_av"},
            {"item_id": "avqa_102", "probe": "qwen_audio"},
        ]

    def test_valid_join(self):
        summary = validate_join(self.items, self.results)

        self.assertEqual(summary["dataset_items"], 3)
        self.assertEqual(summary["probe_results"], 3)
        self.assertEqual(summary["unknown_item_ids"], 0)

    def test_missing_probe_results(self):
        summary = validate_join(self.items, self.results)

        self.assertEqual(summary["items_with_probe_results"], 2)
        self.assertEqual(summary["items_without_probe_results"], 1)

    def test_unknown_item_id(self):
        results = self.results + [
            {"item_id": "avqa_999", "probe": "omni_av"}
        ]

        summary = validate_join(self.items, results)

        self.assertEqual(summary["unknown_item_ids"], 1)

    def test_duplicate_probe_results(self):
        results = self.results + [
            {"item_id": "avqa_101", "probe": "qwen_text"}
        ]

        summary = validate_join(self.items, results)

        self.assertEqual(summary["duplicate_probe_results"], 1)

    def test_duplicate_dataset_ids(self):
        items = self.items + [
            {"item_id": "avqa_101"}
        ]

        summary = validate_join(items, self.results)

        self.assertEqual(summary["duplicate_dataset_ids"], 1)


if __name__ == "__main__":
    unittest.main()
