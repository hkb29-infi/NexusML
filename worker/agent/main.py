import logging
import os
import signal
import threading

import docker
import requests

from agent.containers import NodeContainers
from agent.sources import SimulatedSource


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NodeAgent:
    """Reports what is really on one node. The API decides what it means."""

    def __init__(
        self,
        *,
        node_id: str,
        api_url: str,
        worker_token: str,
        source,
        job_slots: int,
        memory_gb: int,
        interval_seconds: float,
        containers: NodeContainers | None = None,
    ):
        self.node_id = node_id
        self.api_url = api_url.rstrip("/")
        self.worker_token = worker_token
        self.source = source
        self.job_slots = job_slots
        self.memory_gb = memory_gb
        self.interval_seconds = interval_seconds
        # None when this agent does not look after containers.
        self.containers = containers

    def send_report(self) -> None:
        response = requests.post(
            f"{self.api_url}/api/fleet/internal/nodes/{self.node_id}/report",
            json={
                "source": self.source.name,
                "job_slots": self.job_slots,
                "memory_gb": self.memory_gb,
                "gpus": self.source.read_gpus(),
                "placements": self.list_placements(),
            },
            headers={"X-Worker-Token": self.worker_token},
            timeout=10,
        )
        response.raise_for_status()
        ended_placements = response.json()["ended_placements"]
        if ended_placements:
            self.containers.remove(ended_placements)

    def list_placements(self) -> list[int] | None:
        """Placements with a container on this node, or None if that is not known."""
        if self.containers is None:
            return None
        try:
            return self.containers.list_placements()
        except Exception:
            # The health of the GPUs must still be reported.
            logger.exception("Unable to list the containers of node %s", self.node_id)
            return None

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            try:
                self.send_report()
            except Exception:
                # A failed report must not stop the agent: the next one replaces it.
                logger.exception("Unable to report node %s", self.node_id)
            stop_event.wait(self.interval_seconds)


def agent_from_environment() -> NodeAgent:
    node_id = os.environ["NODE_ID"]
    interval_seconds = float(os.getenv("AGENT_REPORT_INTERVAL_SECONDS", "10"))
    if interval_seconds <= 0:
        raise ValueError("AGENT_REPORT_INTERVAL_SECONDS must be positive")
    containers = None
    if os.getenv("AGENT_REMOVES_CONTAINERS", "false").lower() == "true":
        containers = NodeContainers(node_id, docker.from_env())
    return NodeAgent(
        node_id=node_id,
        api_url=os.getenv("API_URL", "http://backend:8000"),
        worker_token=os.environ["WORKER_TOKEN"],
        source=SimulatedSource(node_id, int(os.getenv("SIMULATED_GPU_COUNT", "4"))),
        job_slots=int(os.getenv("NODE_JOB_SLOTS", "1")),
        memory_gb=int(os.getenv("NODE_MEMORY_GB", "64")),
        interval_seconds=interval_seconds,
        containers=containers,
    )


if __name__ == "__main__":
    stop = threading.Event()
    # Without a handler, the container's main process ignores the stop signal.
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    agent = agent_from_environment()
    logger.info("Agent started for node %s", agent.node_id)
    agent.run(stop)
