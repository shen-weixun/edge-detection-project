import unittest

from edgecloud.core import Decision, OffloadingSimulator, ObservationPerturbation
from edgecloud.workloads import DEFAULT_NODES, StaticProfile, task_from_type


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.simulator = OffloadingSimulator(DEFAULT_NODES, profile=StaticProfile(), seed=7)

    def test_observation_vector_is_stable(self):
        task = task_from_type("t0", 0.0, "A")
        observation = self.simulator.observe(task)
        # Five task values + six endpoint-model values + 3 * 18 node values.
        self.assertEqual(observation.vector().shape, (65,))
        self.assertAlmostEqual(observation.nodes["cloud"].packet_loss_rate, 0.001)

    def test_remote_transfer_and_queue_are_recorded(self):
        tasks = [task_from_type(f"t{i}", i * 1.0, "C") for i in range(4)]
        outcomes = self.simulator.run(tasks, type("Fixed", (), {"choose": lambda self, obs: Decision("edge", 0.0), "reset": lambda self: None})())
        self.assertEqual(len(outcomes), 4)
        self.assertTrue(all(outcome.transfer_ms > 0 for outcome in outcomes))
        self.assertTrue(any(outcome.queue_wait_ms > 0 for outcome in outcomes))

    def test_face_task_uses_endpoint_specific_model_cost(self):
        task = task_from_type("face0", 0.0, "A")
        self.assertEqual(
            {name: task.model_profile_for(name) for name in ("local", "edge", "cloud")},
            {"local": "small", "edge": "medium", "cloud": "cloud_light"},
        )
        self.assertLess(task.compute_cycles_for("local"), task.compute_cycles_for("edge"))
        self.assertLess(task.compute_cycles_for("edge"), task.compute_cycles_for("cloud"))
        self.assertEqual(task.metadata["endpoint_model_names"], {"local": "MFN_S8_V1", "edge": "MobileFaceNet", "cloud": "GhostNet ×1.3"})
        outcomes = [self.simulator.preview(task, action) for action in ("local", "edge", "cloud")]
        self.assertEqual([outcome.model_profile for outcome in outcomes], ["small", "medium", "cloud_light"])

    def test_missing_observation_field_is_masked(self):
        task = task_from_type("t0", 0.0, "A")
        observation = self.simulator.observe(
            task,
            perturbation=ObservationPerturbation(missing_fields=frozenset({"bandwidth_mbps"})),
        )
        self.assertEqual(observation.nodes["edge"].bandwidth_mbps, 0.0)
        self.assertIn("bandwidth_mbps", observation.nodes["edge"].missing_fields)


if __name__ == "__main__":
    unittest.main()

