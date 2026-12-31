import json
import logging
import os
import socket
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import docker
import redis
import requests
from docker.types import DeviceRequest


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

QUEUE_RECONCILIATION_SECONDS = 30
# Shorter than the API's stale-job scan, so an idle worker can usually adopt a
# container that is still training before the API restarts the job.
RUNNING_RECOVERY_SECONDS = 5
MONITOR_RETRY_SECONDS = 5
FINISHED_STATUSES = {"completed", "failed", "cancelled"}


class OwnershipLost(Exception):
    """Another worker has claimed the job since this attempt began."""


class JobExecutor:
    def __init__(self):
        self.redis_client = redis.Redis.from_url(
            os.getenv("REDIS_URL", "redis://redis:6379/0"),
            decode_responses=True,
            socket_timeout=10,
        )
        self.docker_client = docker.from_env()
        self.api_url = os.getenv("API_URL", "http://backend:8000").rstrip("/")
        self.worker_token = os.environ["WORKER_TOKEN"]
        # The container ID under Compose: unique to each worker, and kept when
        # the same container restarts.
        self.worker_id = socket.gethostname()
        self.training_image = os.getenv(
            "TRAINING_IMAGE",
            "pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime",
        )
        self.training_volume = os.getenv("TRAINING_VOLUME_NAME", "nexusml_training_data")
        self.docker_network = os.getenv("DOCKER_NETWORK", "nexusml_default")
        self.heartbeat_interval_seconds = int(
            os.getenv("JOB_HEARTBEAT_INTERVAL_SECONDS", "10")
        )
        self.heartbeat_ttl_seconds = int(
            os.getenv("JOB_HEARTBEAT_TTL_SECONDS", "30")
        )
        if self.heartbeat_interval_seconds < 1:
            raise ValueError("JOB_HEARTBEAT_INTERVAL_SECONDS must be positive")
        if self.heartbeat_ttl_seconds <= self.heartbeat_interval_seconds:
            raise ValueError(
                "JOB_HEARTBEAT_TTL_SECONDS must be greater than "
                "JOB_HEARTBEAT_INTERVAL_SECONDS"
            )
        self.workspace = Path("/data/jobs")
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.template_path = Path("/workspace/templates/pytorch_template.py")

    def poll_jobs(self):
        """Block on the priority queue and run one job at a time."""
        next_reconciliation = 0.0
        next_recovery = 0.0
        while True:
            if time.monotonic() >= next_reconciliation:
                try:
                    self.reconcile_queued_jobs()
                except Exception:
                    logger.exception("Unable to reconcile the Redis queue with persisted jobs")
                next_reconciliation = time.monotonic() + QUEUE_RECONCILIATION_SECONDS
            if time.monotonic() >= next_recovery:
                try:
                    self.recover_running_jobs()
                except Exception:
                    logger.exception("Unable to recover persisted running jobs")
                next_recovery = time.monotonic() + RUNNING_RECOVERY_SECONDS

            queued = self.redis_client.bzpopmin("job_queue", timeout=5)
            if queued is None:
                continue
            job_id = queued[1]
            logger.info("Received job %s", job_id)
            try:
                self.execute_job(job_id)
            except Exception:
                logger.exception("Unable to execute job %s", job_id)

    def execute_job(self, job_id: str):
        job_data = self.claim_job(job_id)
        if job_data is None:
            logger.info("Ignoring job %s; it is no longer queued", job_id)
            return

        attempt_id = job_data["attempt_id"]
        with self.job_heartbeat(job_id, attempt_id) as ownership_lost:
            try:
                container = self.start_container(job_data)
            except OwnershipLost:
                logger.warning("Lost job %s before its container started", job_id)
                return
            except Exception:
                logger.exception("Unable to start job %s", job_id)
                self.remove_unstarted_container(job_id, attempt_id)
                self.finish_job(
                    job_id,
                    attempt_id,
                    "failed",
                    error_message="Worker could not start the training container",
                )
                return
            self.follow_container(job_id, attempt_id, container, ownership_lost)

    def claim_job(self, job_id: str, takeover: bool = False) -> dict | None:
        """Become the job's only owner, or return None if another worker has it."""
        try:
            return self.request(
                "POST",
                f"/api/jobs/internal/{job_id}/claim",
                json={"worker_id": self.worker_id, "takeover": takeover},
            ).json()
        except requests.HTTPError as exc:
            if exc.response.status_code == 409:
                return None
            raise

    def start_container(self, job_data: dict):
        job_id = job_data["id"]
        attempt_id = job_data["attempt_id"]
        job_dir = self.workspace / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        with (job_dir / "config.json").open("w", encoding="utf-8") as config_file:
            json.dump(job_data["config"], config_file, indent=2)

        script_path = self.generate_training_script(job_data, job_dir)
        device_requests = None
        if job_data["gpu_count"] > 0:
            device_requests = [
                DeviceRequest(
                    count=job_data["gpu_count"],
                    capabilities=[["gpu"]],
                )
            ]

        options = dict(
            command=["python", f"/workspace/jobs/{job_id}/{script_path.name}"],
            name=self.container_name(job_id),
            detach=True,
            remove=False,
            network=self.docker_network,
            working_dir=f"/workspace/jobs/{job_id}",
            volumes={
                self.training_volume: {
                    "bind": "/workspace",
                    "mode": "rw",
                }
            },
            environment={
                "API_URL": self.api_url,
                "WORKER_TOKEN": self.worker_token,
            },
            mem_limit=f"{job_data['memory_gb']}g",
            shm_size=1024 * 1024 * 1024,
            device_requests=device_requests,
            labels={
                "nexusml.job_id": job_id,
                "nexusml.attempt_id": str(attempt_id),
            },
        )
        # All attempts share one container name, so Docker lets only one exist.
        # If a stalled older attempt takes the name first, replace its container.
        for tries_left in (2, 1, 0):
            self.remove_old_container(job_id, attempt_id)
            try:
                return self.docker_client.containers.run(self.training_image, **options)
            except docker.errors.APIError as exc:
                if exc.status_code != 409 or not tries_left:
                    raise

    @staticmethod
    def container_name(job_id: str) -> str:
        return f"nexusml-job-{job_id}"

    def remove_old_container(self, job_id: str, attempt_id: int) -> None:
        """Remove a container left by an older attempt, if this one still owns the job."""
        try:
            container = self.docker_client.containers.get(self.container_name(job_id))
        except docker.errors.NotFound:
            container = None
        # Checked last, because this worker may have stalled since its claim.
        if not self.owns_job(job_id, attempt_id):
            raise OwnershipLost(job_id)
        if container is None:
            return
        if int(container.labels.get("nexusml.attempt_id", 0)) > attempt_id:
            raise OwnershipLost(job_id)
        try:
            logger.warning(
                "Removing %s training container from an earlier attempt of job %s",
                container.status,
                job_id,
            )
            container.remove(force=True)
        except docker.errors.NotFound:
            pass

    def remove_unstarted_container(self, job_id: str, attempt_id: int) -> None:
        """Remove what Docker leaves behind when it creates a container but cannot start it."""
        try:
            container = self.docker_client.containers.get(self.container_name(job_id))
            # Under the same name there may be a newer attempt's container.
            if container.labels.get("nexusml.attempt_id") == str(attempt_id):
                container.remove(force=True)
        except docker.errors.NotFound:
            pass
        except Exception:
            # The job must still be reported as failed.
            logger.exception("Unable to remove the container of job %s", job_id)

    @contextmanager
    def job_heartbeat(self, job_id: str, attempt_id: int) -> Iterator[threading.Event]:
        """Keep an attempt alive; the yielded event is set if it loses the job."""
        heartbeat_key = f"heartbeat:{job_id}:{attempt_id}"
        self.redis_client.set(
            heartbeat_key,
            "alive",
            ex=self.heartbeat_ttl_seconds,
        )
        stop_event = threading.Event()
        ownership_lost = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._refresh_heartbeat,
            args=(job_id, attempt_id, heartbeat_key, stop_event, ownership_lost),
            name=f"heartbeat-{job_id}",
            daemon=True,
        )
        try:
            heartbeat_thread.start()
            yield ownership_lost
        finally:
            stop_event.set()
            if heartbeat_thread.is_alive():
                heartbeat_thread.join()
            try:
                self.redis_client.delete(heartbeat_key)
            except redis.RedisError:
                logger.exception("Unable to delete heartbeat for job %s", job_id)

    def _refresh_heartbeat(
        self,
        job_id: str,
        attempt_id: int,
        heartbeat_key: str,
        stop_event: threading.Event,
        ownership_lost: threading.Event,
    ) -> None:
        while not stop_event.wait(self.heartbeat_interval_seconds):
            try:
                self.redis_client.set(
                    heartbeat_key,
                    "alive",
                    ex=self.heartbeat_ttl_seconds,
                )
            except redis.RedisError:
                logger.exception("Unable to refresh heartbeat for job %s", job_id)
            try:
                if not self.owns_job(job_id, attempt_id):
                    ownership_lost.set()
                    return
            except Exception:
                logger.exception("Unable to check who owns job %s", job_id)

    def follow_container(
        self,
        job_id: str,
        attempt_id: int,
        container,
        ownership_lost: threading.Event,
    ) -> None:
        """Monitor a container to its end, through Redis, Docker and API outages.

        Such an error says nothing about the training, so it must not fail the job.
        """
        while True:
            try:
                self.monitor_container(job_id, attempt_id, container, ownership_lost)
                return
            except docker.errors.NotFound:
                # Letting the heartbeat lapse makes the API retry the job, unless
                # it already has a new owner.
                logger.warning("Training container for job %s has disappeared", job_id)
                return
            except Exception:
                logger.exception("Unable to monitor job %s; trying again", job_id)
                ownership_lost.wait(MONITOR_RETRY_SECONDS)

    def monitor_container(
        self,
        job_id: str,
        attempt_id: int,
        container,
        ownership_lost: threading.Event,
    ):
        cancelled = False
        while True:
            if ownership_lost.is_set():
                self.release_container(job_id, container)
                return
            container.reload()
            if container.status == "exited":
                break
            if self.redis_client.exists(f"cancel_job:{job_id}"):
                cancelled = True
                container.kill()
                break
            time.sleep(1)

        result = container.wait()
        try:
            logs = container.logs(tail=2000).decode("utf-8", errors="replace")
            if logs:
                logger.info("Training output for %s:\n%s", job_id, logs[-12000:])
        except Exception:
            logger.exception("Unable to read the training output of job %s", job_id)

        if cancelled:
            accepted = self.finish_job(job_id, attempt_id, "cancelled")
        elif result["StatusCode"] == 0:
            accepted = self.finish_job(
                job_id,
                attempt_id,
                "completed",
                output_path=f"/data/jobs/{job_id}/output",
            )
        else:
            accepted = self.finish_job(
                job_id,
                attempt_id,
                "failed",
                error_message=f"Training container exited with code {result['StatusCode']}",
            )

        # Removed only after the result is recorded: if this worker has lost the
        # job, its new owner may still need the container.
        if accepted:
            self.remove_container(container)
        else:
            self.release_container(job_id, container)

    def release_container(self, job_id: str, container) -> None:
        """Let go of a job that this worker no longer owns."""
        status = self.get_job(job_id)["status"]
        logger.warning("No longer the owner of job %s, which is now %s", job_id, status)
        # A running job's container belongs to its new owner, and a queued job's
        # is replaced by the next claim. No one else will clean up a finished one.
        if status in FINISHED_STATUSES:
            self.remove_container(container)

    @staticmethod
    def remove_container(container) -> None:
        try:
            container.remove(force=True)
        except docker.errors.APIError:
            logger.warning("Unable to remove a training container", exc_info=True)

    def reconcile_queued_jobs(self):
        jobs = self.request("GET", "/api/jobs/internal/queued").json()
        for job in jobs:
            created_at = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))
            if created_at.tzinfo is None:
                created_at = created_at.replace(tzinfo=timezone.utc)
            score = (10 - job["priority"]) * 10_000_000_000 + created_at.timestamp()
            self.redis_client.zadd("job_queue", {job["id"]: score}, nx=True)

    def recover_running_jobs(self):
        try:
            jobs = self.request("GET", "/api/jobs/internal/running").json()
        except Exception:
            logger.exception("Unable to recover jobs already marked as running")
            return

        for job in jobs:
            job_id = job["id"]
            # The API makes the final decision; this only avoids pointless claims.
            if job["worker_id"] != self.worker_id and self.redis_client.exists(
                f"heartbeat:{job_id}:{job['attempt_id']}"
            ):
                continue
            try:
                container = self.docker_client.containers.get(self.container_name(job_id))
            except docker.errors.NotFound:
                logger.warning(
                    "Training container for job %s is missing; waiting for "
                    "heartbeat expiration recovery",
                    job_id,
                )
                continue
            if container.status not in {"running", "exited"}:
                # It never started, so there is nothing to adopt. The API requeues
                # the job and the retry replaces the container.
                continue
            claimed = self.claim_job(job_id, takeover=True)
            if claimed is None:
                continue
            logger.info("Took over job %s from worker %s", job_id, job["worker_id"])
            attempt_id = claimed["attempt_id"]
            with self.job_heartbeat(job_id, attempt_id) as ownership_lost:
                self.follow_container(job_id, attempt_id, container, ownership_lost)

    def generate_training_script(self, job_data: dict, job_dir: Path) -> Path:
        config = job_data["config"]
        template = self.template_path.read_text(encoding="utf-8")
        script_content = template.format(
            model=config["model"],
            dataset=config["dataset"],
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            learning_rate=config["learning_rate"],
            optimizer=config["optimizer"],
            job_id=job_data["id"],
        )
        script_path = job_dir / "train.py"
        script_path.write_text(script_content, encoding="utf-8")
        return script_path

    def get_job(self, job_id: str) -> dict:
        return self.request("GET", f"/api/jobs/internal/{job_id}").json()

    def owns_job(self, job_id: str, attempt_id: int) -> bool:
        job = self.get_job(job_id)
        return job["attempt_id"] == attempt_id and job["status"] == "running"

    def finish_job(self, job_id: str, attempt_id: int, status: str, **kwargs) -> bool:
        """Record the result; return False if this attempt no longer owns the job."""
        try:
            self.request(
                "PATCH",
                f"/api/jobs/internal/{job_id}",
                json={
                    "attempt_id": attempt_id,
                    "status": status,
                    "completed_at": datetime.utcnow().isoformat(),
                    **kwargs,
                },
            )
        except requests.HTTPError as exc:
            if exc.response.status_code == 409:
                logger.warning(
                    "Result %s for job %s was rejected; attempt %s no longer owns it",
                    status,
                    job_id,
                    attempt_id,
                )
                return False
            raise
        return True

    def request(self, method: str, path: str, **kwargs):
        response = requests.request(
            method,
            f"{self.api_url}{path}",
            headers={"X-Worker-Token": self.worker_token},
            timeout=30,
            **kwargs,
        )
        response.raise_for_status()
        return response


if __name__ == "__main__":
    executor = JobExecutor()
    logger.info("Job executor started, polling the priority queue")
    executor.poll_jobs()
