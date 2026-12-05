import unittest

from edgecloud.core import OffloadingSimulator
from edgecloud.strategies import RuleStrategy, StateCostStrategy, MockLlamaClient, LlamaApiStrategy
from edgecloud.workloads import DEFAULT_NODES, StaticProfile, task_from_type


class StrategyTests(unittest.TestCase):
    def setUp(self):
        self.simulator = OffloadingSimulator(DEFAULT_NODES, profile=StaticProfile(), seed=11)
        self.task = task_from_type("t0", 0.0, "A")
        self.observation = self.simulator.observe(self.task)

    def test_rule_and_state_return_valid_action(self):
        self.assertIn(RuleStrategy().choose(self.observation).action, {"local", "edge", "cloud"})
        self.assertIn(StateCostStrategy().choose(self.observation).action, {"local", "edge", "cloud"})

    def test_mock_api_has_json_contract(self):
        decision = LlamaApiStrategy(MockLlamaClient(1.0)).choose(self.observation)
        self.assertIn(decision.action, {"local", "edge", "cloud"})
        self.assertGreaterEqual(decision.decision_time_ms, 1.0)


if __name__ == "__main__":
    unittest.main()

