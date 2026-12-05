from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from edgecloud.node_server import create_app


class NodeServerContractTests(unittest.TestCase):
    def test_profile_state_and_manual_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(Path("node_server/profiles/edge.json"), directory)
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                profile = client.get("/profile").json()["profile"]
                self.assertEqual(profile["role"], "edge")
                response = client.post(
                    "/resources",
                    json={
                        "cpu_mode": "manual",
                        "cpu_percent": 55,
                        "bandwidth_mode": "manual",
                        "bandwidth_mbps": 50,
                        "rtt_mode": "manual",
                        "rtt_ms": 12,
                        "packet_loss_mode": "manual",
                        "packet_loss_percent": 1,
                        "scenario": "manual_test",
                    },
                )
                self.assertEqual(response.status_code, 200)
                values = response.json()["resources"]
                self.assertEqual(values["scenario"], "manual_test")
                self.assertEqual(values["bandwidth_mbps"], 50.0)
                self.assertEqual(values["rtt_ms"], 12.0)
                state = response.json()["state"]
                self.assertEqual(state["cpu_mode"], "manual")
                self.assertEqual(state["configured_cpu_percent"], 55.0)
                self.assertIn(state["cpu_usage_source"], {"host_psutil", "unavailable"})

    def test_template_management_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(Path("node_server/profiles/edge.json"), directory)
            with TestClient(app) as client:
                response = client.get("/templates")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["templates"], [])

                response = client.delete("/templates", params={"user_id": "test-user"})
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json()["success"])


if __name__ == "__main__":
    unittest.main()
