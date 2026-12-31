import threading
import unittest
from unittest.mock import Mock, patch

import docker
import requests

from agent.containers import NodeContainers
from agent.main import NodeAgent
from agent.sources import SimulatedSource


class NodeAgentTests(unittest.TestCase):
    def make_agent(self, containers=None):
        return NodeAgent(
            node_id="node-1",
            api_url="http://backend/",
            worker_token="token",
            source=SimulatedSource("node-1", gpu_count=4),
            job_slots=2,
            memory_gb=64,
            interval_seconds=0,
            containers=containers,
        )

    def test_report_describes_the_node_and_its_gpus(self):
        with patch("agent.main.requests.post") as post:
            post.return_value.json.return_value = {"ended_placements": []}
            self.make_agent().send_report()

        [url] = post.call_args.args
        body = post.call_args.kwargs["json"]
        self.assertEqual(url, "http://backend/api/fleet/internal/nodes/node-1/report")
        self.assertEqual(post.call_args.kwargs["headers"], {"X-Worker-Token": "token"})
        self.assertEqual((body["source"], body["job_slots"]), ("simulated", 2))
        self.assertEqual(len({gpu["id"] for gpu in body["gpus"]}), 4)
        self.assertIsNone(body["placements"])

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

    def report_containers(self, docker_client, ended):
        with patch("agent.main.requests.post") as post:
            post.return_value.json.return_value = {"ended_placements": ended}
            self.make_agent(NodeContainers("node-1", docker_client)).send_report()
        return post.call_args.kwargs["json"]

    def test_only_containers_of_ended_placements_are_removed(self):
        leftover = Mock(labels={"nexusml.placement_id": "7"})
        adopted = Mock(labels={"nexusml.placement_id": "8"})
        docker_client = Mock()
        docker_client.containers.list.return_value = [leftover, adopted]

        body = self.report_containers(docker_client, ended=[7])

        self.assertEqual(body["placements"], [7, 8])
        leftover.remove.assert_called_once_with(force=True)
        adopted.remove.assert_not_called()
        self.assertIn(
            "nexusml.node_id=node-1",
            docker_client.containers.list.call_args.kwargs["filters"]["label"],
        )

    def test_one_container_that_cannot_be_removed_does_not_hold_up_the_rest(self):
        containers = [Mock(labels={"nexusml.placement_id": str(number)}) for number in (1, 2, 3)]
        containers[0].remove.side_effect = docker.errors.NotFound("already gone")
        containers[1].remove.side_effect = docker.errors.APIError("busy")
        docker_client = Mock()
        docker_client.containers.list.return_value = containers

        with self.assertLogs("agent.containers", level="ERROR"):
            self.report_containers(docker_client, ended=[1, 2, 3])

        containers[2].remove.assert_called_once_with(force=True)

    def test_gpus_are_still_reported_when_docker_does_not_answer(self):
        docker_client = Mock()
        docker_client.containers.list.side_effect = docker.errors.APIError("down")

        with self.assertLogs("agent.main", level="ERROR"):
            body = self.report_containers(docker_client, ended=[])

        self.assertIsNone(body["placements"])
        self.assertEqual(len(body["gpus"]), 4)


if __name__ == "__main__":
    unittest.main()
