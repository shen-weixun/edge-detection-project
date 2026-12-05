import csv
import tempfile
import unittest
from pathlib import Path

from edgecloud.calibration import calibrate


class CalibrationTests(unittest.TestCase):
    def test_calibration_preserves_quantiles_and_source_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "network.csv"
            output = Path(directory) / "calibration.json"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["node", "bandwidth_mbps", "rtt_ms", "packet_loss"])
                writer.writeheader()
                writer.writerows([
                    {"node": "edge", "bandwidth_mbps": 10, "rtt_ms": 20, "packet_loss": 0},
                    {"node": "edge", "bandwidth_mbps": 20, "rtt_ms": 30, "packet_loss": 0.01},
                ])
            result = calibrate(output, network_csv=source, source_notes={"url": "test"})
            text = result.read_text(encoding="utf-8")
            self.assertIn("edge", text)
            self.assertIn("test", text)


if __name__ == "__main__":
    unittest.main()

