import unittest

from validate_probe_coverage import validate_probe_coverage


REQUIRED = (
    "omni_text",
    "omni_vision",
    "omni_audio",
    "omni_av",
)


def result(item_id, probe, solved=False):
    return {
        "item_id": item_id,
        "probe": probe,
        "solved": solved,
    }


class TestProbeCoverage(unittest.TestCase):

    def test_complete_coverage(self):
        items = [{"item_id": "q1"}]
        results = [
            result("q1", p)
            for p in REQUIRED
        ]

        report = validate_probe_coverage(
            items, results
        )

        self.assertEqual(
            report["complete_items"], 1
        )
        self.assertEqual(
            report["incomplete_items"], 0
        )
        self.assertTrue(
            report["items"][0][
                "eligible_for_shortcut_classification"
            ]
        )

    def test_missing_audio_probe(self):
        items = [{"item_id": "q1"}]
        results = [
            result("q1", "omni_text"),
            result("q1", "omni_vision"),
            result("q1", "omni_av"),
        ]

        report = validate_probe_coverage(
            items, results
        )

        self.assertEqual(
            report["incomplete_items"], 1
        )
        self.assertEqual(
            report["items"][0]["missing_probes"],
            ["omni_audio"],
        )

    def test_no_probe_results(self):
        report = validate_probe_coverage(
            [{"item_id": "q1"}],
            [],
        )

        self.assertEqual(
            report["incomplete_items"], 1
        )
        self.assertEqual(
            len(
                report["items"][0]["missing_probes"]
            ),
            4,
        )

    def test_duplicate_probe_result(self):
        items = [{"item_id": "q1"}]
        results = [
            result("q1", "omni_text"),
            result("q1", "omni_text"),
        ]

        with self.assertRaises(ValueError):
            validate_probe_coverage(
                items, results
            )

    def test_unknown_item_id(self):
        with self.assertRaises(ValueError):
            validate_probe_coverage(
                [{"item_id": "q1"}],
                [result("unknown", "omni_text")],
            )

    def test_duplicate_dataset_id(self):
        with self.assertRaises(ValueError):
            validate_probe_coverage(
                [
                    {"item_id": "q1"},
                    {"item_id": "q1"},
                ],
                [],
            )

    def test_missing_solved_status(self):
        report = validate_probe_coverage(
            [{"item_id": "q1"}],
            [
                {
                    "item_id": "q1",
                    "probe": "omni_text",
                },
                result("q1", "omni_vision"),
                result("q1", "omni_audio"),
                result("q1", "omni_av"),
            ],
        )

        self.assertEqual(
            report["items"][0]["missing_probes"],
            ["omni_text"],
        )


if __name__ == "__main__":
    unittest.main()
