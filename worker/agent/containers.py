import logging

import docker


logger = logging.getLogger(__name__)
# Set by the worker on each training container that it starts for a placement.
NODE_LABEL = "nexusml.node_id"
PLACEMENT_LABEL = "nexusml.placement_id"


class NodeContainers:
    """The training containers of one node.

    Simulated nodes share one Docker host, so only containers that carry this
    node's label are ever looked at.
    """

    def __init__(self, node_id: str, docker_client):
        self.node_id = node_id
        self.docker_client = docker_client

    def list_placements(self) -> list[int]:
        """Placements that still have a container here, whether or not it is running."""
        return sorted({placement_id for placement_id, _ in self._containers()})

    def remove(self, placement_ids: list[int]) -> None:
        for placement_id, container in self._containers():
            if placement_id not in placement_ids:
                continue
            logger.warning(
                "Removing %s, left over from placement %s", container.name, placement_id
            )
            try:
                # Killed, not stopped politely: the job may already be running
                # elsewhere, and saving now could replace its newer checkpoint.
                container.remove(force=True)
            except docker.errors.NotFound:
                pass
            except docker.errors.APIError:
                # It will be in the next report, which tries again.
                logger.exception("Unable to remove %s", container.name)

    def _containers(self):
        containers = self.docker_client.containers.list(
            all=True,
            filters={"label": [f"{NODE_LABEL}={self.node_id}", PLACEMENT_LABEL]},
            # One that disappears while Docker lists them is not an error.
            ignore_removed=True,
        )
        return [(int(container.labels[PLACEMENT_LABEL]), container) for container in containers]
