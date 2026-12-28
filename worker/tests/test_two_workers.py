import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import docker
import requests

from executor.main import JobExecutor


JOB_ID = "11111111-1111-1111-1111-111111111111"
CONTAINER_NAME = f"nexusml-job-{JOB_ID}"


class FakeRedis:
    def __init__(self):
        self.values = {}

    def set(self, key, value, ex):
        self.values[key] = value

    def delete(self, key):
        self.values.pop(key, None)

    def exists(self, key):
        return key in self.values


class FakeApi:
    """Follows the ownership rules of the backend's JobService."""

    def __init__(self, redis_client):
        self.redis = redis_client
        self.lock = threading.Lock()
        self.results = []
        self.job = {
            "id": JOB_ID,
            "status": "queued",
            "attempt_id": 0,
            "worker_id": None,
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

    def heartbeat_key(self):
        return f"heartbeat:{JOB_ID}:{self.job['attempt_id']}"

    def request(self, method, path, json=None):
        with self.lock:
            if path.endswith("/running"):
                body = [dict(self.job)] if self.job["status"] == "running" else []
                return SimpleNamespace(json=lambda: body)
            if method == "POST":
                self.claim(**json)
            elif method == "PATCH":
                if (json["attempt_id"], "running") != (
                    self.job["attempt_id"],
                    self.job["status"],
                ):
                    self.conflict()
                self.job["status"] = json["status"]
                self.results.append(json["status"])
            body = dict(self.job)
            return SimpleNamespace(json=lambda: body)

    def claim(self, worker_id, takeover):
        if self.job["status"] != ("running" if takeover else "queued"):
            self.conflict()
        if (
            takeover
            and self.job["worker_id"] != worker_id
            and self.redis.exists(self.heartbeat_key())
        ):
            self.conflict()
        self.job["status"] = "running"
        self.job["worker_id"] = worker_id
        self.job["attempt_id"] += 1
        self.redis.set(self.heartbeat_key(), "alive", ex=30)

    @staticmethod
    def conflict():
        raise requests.HTTPError(response=SimpleNamespace(status_code=409))


class FakeContainer:
    def __init__(self, labels=None):
        self.status = "running"
        self.labels = labels or {}
        self.removed = 0

    def reload(self):
        if self.removed:
            raise docker.errors.NotFound("no such container")

    def wait(self):
        return {"StatusCode": 0}

    def logs(self, tail):
        return b""

    def remove(self, force=False):
        self.reload()
        self.removed += 1


class FakeContainers:
    def __init__(self):
        self.started = []

    def get(self, name):
        if not self.started or self.started[-1].removed:
            raise docker.errors.NotFound("no such container")
        return self.started[-1]

    def run(self, image, labels=None, **kwargs):
        if self.started and not self.started[-1].removed:
            raise docker.errors.APIError(
                "name in use", response=SimpleNamespace(status_code=409)
            )
        self.started.append(FakeContainer(labels))
        return self.started[-1]


class TwoWorkerTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        (self.workspace / "template.py").write_text("JOB_ID = '{job_id}'\n")
        self.redis = FakeRedis()
        self.api = FakeApi(self.redis)
        self.containers = FakeContainers()

    def make_worker(self, worker_id, heartbeat_interval=60):
        worker = JobExecutor.__new__(JobExecutor)
        worker.worker_id = worker_id
        worker.redis_client = self.redis
        worker.docker_client = SimpleNamespace(containers=self.containers)
        worker.api_url = "http://backend"
        worker.worker_token = "token"
        worker.training_image = "image"
        worker.training_volume = "volume"
        worker.docker_network = "network"
        worker.heartbeat_interval_seconds = heartbeat_interval
        worker.heartbeat_ttl_seconds = 30
        worker.workspace = self.workspace
        worker.template_path = self.workspace / "template.py"
        worker.request = self.api.request
        return worker

    def run_in_background(self, target, *args):
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    def start_job(self, worker):
        thread = self.run_in_background(worker.execute_job, JOB_ID)
        self.wait_until(lambda: self.containers.started)
        return thread

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(0.01)

    def join(self, thread):
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())

    def crash_worker(self, worker_id="worker-a"):
        """Leave a running job and container behind, with no process."""
        self.api.request("POST", "/claim", {"worker_id": worker_id, "takeover": False})
        self.containers.run("image")

    def test_idle_worker_leaves_a_live_workers_job_alone(self):
        running = self.start_job(self.make_worker("worker-a"))

        self.join(self.run_in_background(self.make_worker("worker-b").recover_running_jobs))

        self.assertEqual(self.api.job["worker_id"], "worker-a")
        self.containers.started[0].status = "exited"
        self.join(running)
        self.assertEqual(self.api.results, ["completed"])
        self.assertEqual(self.containers.started[0].removed, 1)

    def test_losing_a_claim_does_not_disturb_the_winner(self):
        running = self.start_job(self.make_worker("worker-a"))

        self.make_worker("worker-b").execute_job(JOB_ID)

        self.assertEqual(self.api.job["status"], "running")
        self.assertTrue(self.redis.exists(self.api.heartbeat_key()))
        self.assertEqual(len(self.containers.started), 1)
        self.containers.started[0].status = "exited"
        self.join(running)
        self.assertEqual(self.api.results, ["completed"])

    def test_job_is_taken_over_only_after_the_owners_heartbeat_expires(self):
        self.crash_worker()
        self.containers.started[0].status = "exited"
        other = self.make_worker("worker-b")

        other.recover_running_jobs()
        self.assertEqual(self.api.results, [])

        self.redis.values.clear()
        other.recover_running_jobs()
        self.assertEqual(self.api.job["worker_id"], "worker-b")
        self.assertEqual(self.api.results, ["completed"])
        self.assertEqual(len(self.containers.started), 1)

    def test_restarted_worker_resumes_its_own_job_immediately(self):
        self.crash_worker()
        self.containers.started[0].status = "exited"

        self.make_worker("worker-a").recover_running_jobs()

        self.assertEqual(self.api.results, ["completed"])

    def test_container_that_never_started_is_not_adopted(self):
        self.crash_worker()
        self.containers.started[0].status = "created"
        self.redis.values.clear()

        self.make_worker("worker-b").recover_running_jobs()

        self.assertEqual(self.api.job["worker_id"], "worker-a")

    def test_worker_that_was_frozen_lets_go_after_a_takeover(self):
        frozen = self.start_job(self.make_worker("worker-a", heartbeat_interval=0.2))
        with self.api.lock:
            self.redis.values.clear()
            self.api.claim("worker-b", takeover=True)

        self.join(frozen)

        self.assertEqual(self.api.results, [])
        self.assertEqual(self.containers.started[0].removed, 0)
        self.assertTrue(self.redis.exists(self.api.heartbeat_key()))

    def test_late_result_does_not_remove_the_new_owners_container(self):
        late = self.start_job(self.make_worker("worker-a"))
        with self.api.lock:
            self.redis.values.clear()
            self.api.claim("worker-b", takeover=True)
        self.containers.started[0].status = "exited"

        self.join(late)

        self.assertEqual(self.api.results, [])
        self.assertEqual(self.containers.started[0].removed, 0)

    def test_brief_monitoring_errors_do_not_fail_the_job(self):
        patcher = patch("executor.main.MONITOR_RETRY_SECONDS", 0.01)
        patcher.start()
        self.addCleanup(patcher.stop)
        worker = self.make_worker("worker-a")
        failures = {"redis": 1, "docker": 1, "api": 1}

        def fail_once(name, call):
            def wrapper(*args, **kwargs):
                if failures[name]:
                    failures[name] -= 1
                    raise ConnectionError(name)
                return call(*args, **kwargs)

            return wrapper

        running = self.start_job(worker)
        container = self.containers.started[0]
        self.redis.exists = fail_once("redis", self.redis.exists)
        container.reload = fail_once("docker", container.reload)
        finish = fail_once("api", self.api.request)
        worker.request = lambda method, *args, **kwargs: (
            finish if method == "PATCH" else self.api.request
        )(method, *args, **kwargs)
        self.wait_until(lambda: not failures["redis"] and not failures["docker"])
        self.assertEqual(self.api.job["status"], "running")
        container.status = "exited"

        self.join(running)
        self.assertEqual(failures["api"], 0)
        self.assertEqual(self.api.results, ["completed"])
        self.assertEqual(container.removed, 1)

    def stall_before_start(self, worker, meanwhile):
        """Run a job on a worker that stalls between claiming and starting."""
        generate = worker.generate_training_script

        def stalled(*args):
            meanwhile()
            return generate(*args)

        worker.generate_training_script = stalled
        worker.execute_job(JOB_ID)

    def test_worker_that_stalled_before_starting_leaves_the_new_container_alone(self):
        new_owner = []

        def retry_elsewhere():
            self.redis.values.clear()
            self.api.job["status"] = "queued"
            new_owner.append(self.start_job(self.make_worker("worker-b")))

        self.stall_before_start(self.make_worker("worker-a"), retry_elsewhere)

        self.assertEqual(len(self.containers.started), 1)
        self.assertEqual(self.containers.started[0].removed, 0)
        self.assertEqual(self.api.job["status"], "running")
        self.containers.started[0].status = "exited"
        self.join(new_owner[0])
        self.assertEqual(self.api.results, ["completed"])

    def test_worker_that_stalled_before_starting_does_not_take_the_name(self):
        def claimed_elsewhere():
            self.api.claim("worker-a", takeover=True)

        self.stall_before_start(self.make_worker("worker-a"), claimed_elsewhere)

        self.assertEqual(self.containers.started, [])
        self.assertEqual(self.api.results, [])

    def test_owner_replaces_a_container_that_an_older_attempt_started_late(self):
        worker = self.make_worker("worker-b")
        self.api.job["attempt_id"] = 1
        run = self.containers.run

        def run_after_older_attempt(image, **kwargs):
            if not self.containers.started:
                run(image, labels={"nexusml.attempt_id": "1"})
            return run(image, **kwargs)

        self.containers.run = run_after_older_attempt
        running = self.run_in_background(worker.execute_job, JOB_ID)
        self.wait_until(lambda: len(self.containers.started) == 2)

        self.assertEqual(self.containers.started[0].removed, 1)
        self.assertEqual(
            self.containers.started[1].labels["nexusml.attempt_id"], "2"
        )
        self.containers.started[1].status = "exited"
        self.join(running)
        self.assertEqual(self.api.results, ["completed"])

    def test_container_is_removed_when_the_job_was_already_given_up(self):
        frozen = self.start_job(self.make_worker("worker-a", heartbeat_interval=0.2))
        with self.api.lock:
            self.api.job["status"] = "failed"

        self.join(frozen)

        self.assertEqual(self.containers.started[0].removed, 1)


if __name__ == "__main__":
    unittest.main()
