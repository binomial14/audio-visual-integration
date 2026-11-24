import unittest

from benchmark_to_unified import convert_item
from validate_unified import validate_item


def sample(dataset):
    return {
        "id": "video001/task1",
        "video_id": "video001",
        "video": None,
        "type": "AV Event Alignment",
        "question": "What happens first?",
        "choices": ["Dog barks", "Person walks",
                    "Ball falls", "Car moves"],
        "answer": 0,
    }


class TestUnifiedIntegration(unittest.TestCase):

    def test_dailyomni_schema(self):
        converted = convert_item(
            sample("dailyomni"), "dailyomni"
        )
        self.assertEqual(
            converted["answer_type"],
            "multiple_choice",
        )
        self.assertEqual(validate_item(converted), [])

    def test_worldsense_schema(self):
        converted = convert_item(
            sample("worldsense"), "worldsense"
        )
        self.assertEqual(validate_item(converted), [])

    def test_case_insensitive_duplicate_rejected(self):
        item = sample("dailyomni")
        item["choices"] = [
            "Dog barks", "dog barks",
            "Ball falls", "Car moves"
        ]

        with self.assertRaises(ValueError):
            convert_item(item, "dailyomni")


if __name__ == "__main__":
    unittest.main()
