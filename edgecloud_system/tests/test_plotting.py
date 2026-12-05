import json
import tempfile
import unittest
from pathlib import Path

from edgecloud.plotting import plot_experiment_suite


class PlottingTests(unittest.TestCase):
    def test_complete_suite_writes_manifest_and_figures(self):
        rows = [
            {
                "experiment": "E1", "scenario": "S01", "strategy": strategy,
                "task_id": f"t-{index}", "chosen_node": strategy if strategy in {"local", "edge", "cloud"} else "edge",
                "decision_time_ms": "0.1", "transfer_ms": "1.0", "queue_wait_ms": "2.0",
                "compute_ms": str(10 + index), "end_to_end_ms": str(13 + index),
                "deadline_met": "1", "success": "1", "reward": "-0.1", "regret_ms": "1.0",
                "metadata": "{}",
            }
            for index, strategy in enumerate(("local", "edge", "cloud"))
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "task_results.csv"
            with input_path.open("w", encoding="utf-8", newline="") as handle:
                fields = list(rows[0].keys())
                handle.write(",".join(fields) + "\n")
                for row in rows:
                    handle.write(",".join(str(row[field]) for field in fields) + "\n")
            output = root / "plots"
            generated = plot_experiment_suite(input_path, output)
            manifest = json.loads((output / "plot_manifest.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(generated), 7)
            self.assertEqual(manifest["figure_count"], len(generated))
            self.assertTrue(all(path.exists() for path in generated))


if __name__ == "__main__":
    unittest.main()
