import tempfile
import unittest
from pathlib import Path

from benchmark_to_unified import (
    convert_item,
    convert_dataset,
    write_jsonl,
)


def daily_item():
    return {
        "id": "video123/5",
        "video_id": "video123",
        "video": None,
        "type": "AV Event Alignment",
        "question": "What happened after the sound?",
        "choices": ["Dog ran", "Door opened",
                    "Car stopped", "Person fell"],
        "answer": 1,
    }


def world_item():
    return {
        "id": "world001/task1",
        "video_id": "world001",
        "video": None,
        "type": "Temporal Reasoning",
        "duration": 60.0,
        "question": "What happened first?",
        "choices": ["A", "B", "C"],
        "answer": 0,
    }


class TestBenchmarkAdapter(unittest.TestCase):

    def test_dailyomni_conversion(self):
        converted = convert_item(daily_item(), "dailyomni")
        self.assertEqual(converted["answer"], 1)
        self.assertEqual(converted["answer_type"], "multiple_choice")
        self.assertEqual(
            converted["meta"]["original_item_id"],
            "video123/5",
        )

    def test_worldsense_conversion(self):
        converted = convert_item(world_item(), "worldsense")
        self.assertEqual(converted["meta"]["duration"], 60.0)
        self.assertEqual(len(converted["choices"]), 3)

    def test_original_id_preserved(self):
        converted = convert_item(daily_item(), "dailyomni")
        self.assertEqual(
            converted["meta"]["probe_join_id"],
            "video123/5",
        )

    def test_duplicate_choices_rejected(self):
        item = daily_item()
        item["choices"][1] = item["choices"][0]
        with self.assertRaises(ValueError):
            convert_item(item, "dailyomni")

    def test_invalid_answer_rejected(self):
        item = daily_item()
        item["answer"] = 9
        with self.assertRaises(ValueError):
            convert_item(item, "dailyomni")

    def test_missing_field_rejected(self):
        item = daily_item()
        del item["video_id"]
        with self.assertRaises(ValueError):
            convert_item(item, "dailyomni")

    def test_duplicate_item_ids_rejected(self):
        item = daily_item()
        with self.assertRaises(ValueError):
            convert_dataset([item, item], "dailyomni")

    def test_unverified_by_default(self):
        converted = convert_item(daily_item(), "dailyomni")
        self.assertFalse(converted["modality_verified"])
        self.assertEqual(
            converted["verification_status"], "pending"
        )

    def test_jsonl_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "converted.jsonl"
            items = convert_dataset(
                [daily_item()], "dailyomni"
            )
            count = write_jsonl(items, path)
            self.assertEqual(count, 1)
            self.assertTrue(path.exists())
            self.assertEqual(
                len(path.read_text(encoding="utf-8").splitlines()),
                1,
            )

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "existing.jsonl"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_jsonl([], path)


if __name__ == "__main__":
    unittest.main()

