import json
import tempfile
import unittest
from pathlib import Path

from experiments_v2.research_reporting import per_seed_statistics, write_seed_statistics


def _row(seed: int, strategy: str, task_id: str, genuine: int, accepted: int, success: int = 1):
    return {
        "experiment": "E1",
        "strategy": strategy,
        "seed": str(seed),
        "task_id": task_id,
        "end_to_end_ms": "100" if genuine else "120",
        "deadline_met": "1",
        "decision_time_ms": "0.25",
        "success": str(success),
        "authentication_success": str(int(success and accepted)),
        "authentication_accepted": str(accepted),
        "is_genuine": str(genuine),
        "operation": "login",
    }


class ResearchReportingTests(unittest.TestCase):
    def test_per_seed_separates_authentication_from_system_failure(self):
        rows = [
            _row(1, "ddqn", "a", 1, 1),
            _row(1, "ddqn", "b", 0, 0),
            _row(2, "ddqn", "a", 1, 0),
            _row(2, "ddqn", "b", 0, 1, success=0),
        ]
        result = per_seed_statistics(rows)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0]["far"], 0.0)
        self.assertAlmostEqual(result[0]["fnmr"], 0.0)
        self.assertAlmostEqual(result[1]["fnmr"], 1.0)
        self.assertAlmostEqual(result[1]["system_failure_rate"], 0.5)

    def test_writes_seed_and_ci_outputs(self):
        rows = [_row(1, "ddqn", "a", 1, 1), _row(2, "ddqn", "a", 1, 1)]
        with tempfile.TemporaryDirectory() as directory:
            outputs = write_seed_statistics(rows, directory)
            self.assertTrue(outputs["per_seed"].exists())
            self.assertTrue(outputs["confidence_intervals"].exists())
            payload = outputs["confidence_intervals"].read_text(encoding="utf-8")
            self.assertIn("mean_latency_ms_ci95_low", payload)


if __name__ == "__main__":
    unittest.main()
