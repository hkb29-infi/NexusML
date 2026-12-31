import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import docker
import requests

from executor.main import JobExecutor


JOB_ID = "11111111-1111-1111-1111-111111111111"
CONTAINER_NAME = f"nexusml-job-{JOB_ID}"


class StopPolling(BaseException):
    """Break out of the endless polling loop once the queue is drained."""


class FakeRedis:
    def __init__(self, queue):
        self.queue = list(queue)

    def bzpopmin(self, key, timeout):
        if not self.queue:
            raise StopPolling
        return key, self.queue.pop(0), 0.0

    def set(self, key, value, ex):
        pass

    def delete(self, key):
        pass

    def exists(self, key):
        return False


class FakeContainer:
    def __init__(self, containers, name, status):
        self.containers = containers
        self.name = name
        self.status = status
        self.labels = {}

    def reload(self):
        pass

    def wait(self):
        return {"StatusCode": 0}

    def logs(self, tail):
        return b""

    def remove(self, force=False):
        if self.status == "running" and not force:
            raise docker.errors.APIError("container is running")
        if self.containers.by_name.pop(self.name, None) is None:
            raise docker.errors.NotFound("no such container")
        self.containers.events.append(f"removed {self.status}")


class FakeContainers:
    """Enforces unique container names, as the Docker daemon does."""

    def __init__(self, events):
        self.events = events
        self.by_name = {}
        self.start_error = None

    def add(self, name, status):
        container = FakeContainer(self, name, status)
        self.by_name[name] = container
        return container

    def get(self, name):
        if name not in self.by_name:
            raise docker.errors.NotFound("no such container")
        return self.by_name[name]

    def run(self, image, *, name, **kwargs):
        if name in self.by_name:
            raise docker.errors.APIError("container name is already in use")
        if self.start_error:
            # Docker creates the container first, and keeps it if it cannot start.
            self.add(name, "created").labels = kwargs["labels"]
            raise self.start_error
        self.events.append("started")
        return self.add(name, "exited")


class JobRetryTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        template_path = Path(workspace.name) / "template.py"
        template_path.write_text("JOB_ID = '{job_id}'\n", encoding="utf-8")

        self.events = []
        self.containers = FakeContainers(self.events)
        self.job = {
            "id": JOB_ID,
            "status": "queued",
            "attempt_id": 0,
            "gpu_count": 0,
            "memory_gb": 1,
            "config": {
                "model": "resnet18",
                "dataset": "cifar10",
                "epochs": 1,
                "batch_size": 1,
                "learning_rate": 0.1,
                "optimizer": "sgd",
            },
        }
        self.reject_claim = False

        executor = JobExecutor.__new__(JobExecutor)
        executor.redis_client = FakeRedis([JOB_ID])
        executor.docker_client = SimpleNamespace(containers=self.containers)
        executor.api_url = "http://backend"
        executor.worker_token = "token"
        executor.worker_id = "worker-a"
        executor.training_image = "image"
        executor.training_volume = "volume"
        executor.docker_network = "network"
        executor.heartbeat_interval_seconds = 10
        executor.heartbeat_ttl_seconds = 30
        executor.workspace = Path(workspace.name)
        executor.template_path = template_path
        executor.request = self.request
        self.executor = executor

    def request(self, method, path, **kwargs):
        if method == "POST":
            if self.reject_claim:
                raise requests.HTTPError(response=SimpleNamespace(status_code=409))
            self.job["status"] = "running"
            self.job["attempt_id"] += 1
            self.events.append("running")
        elif method == "PATCH":
            status = kwargs["json"]["status"]
            self.job["status"] = status
            self.events.append(status)
            return None
        if path.endswith(("/running", "/queued")):
            return SimpleNamespace(json=lambda: [])
        return SimpleNamespace(json=lambda: dict(self.job))

    def poll_until_queue_is_empty(self):
        with self.assertRaises(StopPolling):
            self.executor.poll_jobs()

    def test_first_attempt_runs_without_an_old_container(self):
        self.poll_until_queue_is_empty()

        self.assertEqual(
            self.events, ["running", "started", "completed", "removed exited"]
        )

    def test_retry_replaces_container_left_by_crashed_worker(self):
        for old_status in ("running", "exited", "created"):
            with self.subTest(old_status=old_status):
                self.events.clear()
                self.job["status"] = "queued"
                self.executor.redis_client = FakeRedis([JOB_ID])
                self.containers.add(CONTAINER_NAME, old_status)

                self.poll_until_queue_is_empty()

                self.assertEqual(
                    self.events,
                    [
                        "running",
                        f"removed {old_status}",
                        "started",
                        "completed",
                        "removed exited",
                    ],
                )
                self.assertEqual(self.containers.by_name, {})

    def test_container_that_cannot_start_is_removed(self):
        self.containers.start_error = docker.errors.APIError("no GPU")

        with self.assertLogs("executor.main", "ERROR"):
            self.poll_until_queue_is_empty()

        self.assertEqual(self.events, ["running", "removed created", "failed"])
        self.assertEqual(self.containers.by_name, {})

    def test_failed_start_leaves_a_newer_attempts_container_alone(self):
        newer = self.containers.add(CONTAINER_NAME, "running")
        newer.labels = {"nexusml.attempt_id": "2"}

        self.executor.remove_unstarted_container(JOB_ID, attempt_id=1)

        self.assertIs(self.containers.by_name[CONTAINER_NAME], newer)

    def test_job_is_reported_as_failed_when_docker_does_not_answer(self):
        def fail(_):
            raise requests.ConnectionError

        self.containers.get = fail

        with self.assertLogs("executor.main", "ERROR"):
            self.poll_until_queue_is_empty()

        self.assertEqual(self.events, ["running", "failed"])

    def test_old_container_is_kept_when_the_job_cannot_be_claimed(self):
        old_container = self.containers.add(CONTAINER_NAME, "running")
        self.reject_claim = True

        self.poll_until_queue_is_empty()

        self.assertIs(self.containers.by_name[CONTAINER_NAME], old_container)
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
