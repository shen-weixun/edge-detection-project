import json
import unittest
from pathlib import Path

from edgecloud.core import OffloadingSimulator
from edgecloud.opensource import FutureLlmMecStrategy, SmartEdgeOffloadStrategy
from edgecloud.workloads import DEFAULT_NODES, StaticProfile, task_from_type


class OpenSourceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.simulator = OffloadingSimulator(DEFAULT_NODES, profile=StaticProfile(), seed=17)
        self.observation = self.simulator.observe(task_from_type("t0", 0.0, "A"))

    def test_futurellm_reference_prompt_and_decoder(self):
        strategy = FutureLlmMecStrategy(
            {
                "repo_path": str(self.root / "references" / "opensource" / "futurellm-mec"),
                "backend": "mock",
                "simulated_latency_ms": 1.0,
            }
        )
        decision = strategy.choose(self.observation)
        self.assertIn(decision.action, {"local", "edge", "cloud"})
        self.assertGreaterEqual(decision.decision_time_ms, 1.0)
        self.assertIn("futurellm_mec", decision.reason)

    def test_smart_edgeoffload_reference_engine(self):
        strategy = SmartEdgeOffloadStrategy(
            {
                "repo_path": str(self.root / "references" / "opensource" / "smart-edgeoffload"),
                "alpha": 0.75,
                "beta": 0.0,
                "gamma": 0.25,
            }
        )
        decision = strategy.choose(self.observation)
        self.assertIn(decision.action, {"local", "edge", "cloud"})
        self.assertIn("smart_edgeoffload", decision.reason)


if __name__ == "__main__":
    unittest.main()
