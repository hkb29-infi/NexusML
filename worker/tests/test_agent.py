import threading
import unittest
from unittest.mock import patch

import requests

from agent.main import NodeAgent
from agent.sources import SimulatedSource


class NodeAgentTests(unittest.TestCase):
    def make_agent(self):
        return NodeAgent(
            node_id="node-1",
            api_url="http://backend/",
            worker_token="token",
            source=SimulatedSource("node-1", gpu_count=4),
            job_slots=2,
            memory_gb=64,
            interval_seconds=0,
        )

    def test_report_describes_the_node_and_its_gpus(self):
        with patch("agent.main.requests.post") as post:
            self.make_agent().send_report()

        [url] = post.call_args.args
        body = post.call_args.kwargs["json"]
        self.assertEqual(url, "http://backend/api/fleet/internal/nodes/node-1/report")
        self.assertEqual(post.call_args.kwargs["headers"], {"X-Worker-Token": "token"})
        self.assertEqual((body["source"], body["job_slots"]), ("simulated", 2))
        self.assertEqual(len({gpu["id"] for gpu in body["gpus"]}), 4)

    def test_gpu_ids_stay_the_same_and_differ_between_nodes(self):
        source = SimulatedSource("node-1", gpu_count=2)
        other = SimulatedSource("node-2", gpu_count=2)
        ids = [gpu["id"] for gpu in source.read_gpus()]

        self.assertEqual(ids, [gpu["id"] for gpu in source.read_gpus()])
        self.assertTrue(set(ids).isdisjoint(gpu["id"] for gpu in other.read_gpus()))

    def test_agent_keeps_reporting_after_a_failure(self):
        agent = self.make_agent()
        stop = threading.Event()
        attempts = []

        def fail_once():
            attempts.append(1)
            if len(attempts) == 1:
                raise requests.ConnectionError("API is down")
            stop.set()

        with patch.object(agent, "send_report", side_effect=fail_once):
            with self.assertLogs("agent.main", level="ERROR"):
                agent.run(stop)

        self.assertEqual(len(attempts), 2)


if __name__ == "__main__":
    unittest.main()
