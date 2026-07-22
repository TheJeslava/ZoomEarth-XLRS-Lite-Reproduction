import json
from pathlib import Path
import unittest

from infer_xlrs_lite import score_records


ROOT = Path(__file__).resolve().parents[2]


class FormerResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "results" / "zoomearth-xlrs-lite.jsonl"
        with path.open(encoding="utf-8") as handle:
            cls.records = [json.loads(line) for line in handle if line.strip()]
        cls.metrics = json.loads(
            (ROOT / "results" / "zoomearth-xlrs-lite-metrics.json").read_text()
        )

    def test_complete_positions_and_runtime_status(self):
        positions = [record["dataset_position"] for record in self.records]
        self.assertEqual(len(positions), 3080)
        self.assertEqual(positions, list(range(3080)))
        self.assertTrue(all(record["status"] == "ok" for record in self.records))

    def test_stored_metrics_equal_fresh_scoring(self):
        self.assertEqual(score_records(self.records), self.metrics)
        self.assertEqual(self.metrics["correct"], 747)
        self.assertEqual(self.metrics["micro_accuracy"], 747 / 3080)


if __name__ == "__main__":
    unittest.main()
