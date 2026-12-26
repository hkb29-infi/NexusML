import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import docker
import redis
import requests
from docker.types import DeviceRequest


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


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
        self.training_image = os.getenv(
            "TRAINING_IMAGE",
            "pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime",
        )
        self.training_volume = os.getenv("TRAINING_VOLUME_NAME", "nexusml_training_data")
        self.docker_network = os.getenv("DOCKER_NETWORK", "nexusml_default")
        self.workspace = Path("/data/jobs")
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.template_path = Path("/workspace/templates/pytorch_template.py")

    def poll_jobs(self):
        """Block on the priority queue and run one job at a time."""
        self.recover_running_jobs()
        next_reconciliation = 0.0
        while True:
            if time.monotonic() >= next_reconciliation:
                try:
                    self.reconcile_queued_jobs()
                except Exception:
                    logger.exception("Unable to reconcile the Redis queue with persisted jobs")
                try:
                    self.recover_running_jobs()
                except Exception:
                    logger.exception("Unable to recover persisted running jobs")
                next_reconciliation = time.monotonic() + 30

            queued = self.redis_client.bzpopmin("job_queue", timeout=5)
            if queued is None:
                continue
            job_id = queued[1]
            logger.info("Received job %s", job_id)
            try:
                self.execute_job(job_id)
            except Exception:
                logger.exception("Unable to execute job %s", job_id)
                try:
                    self.update_job_status(
                        job_id,
                        "failed",
                        completed_at=datetime.utcnow().isoformat(),
                        error_message="Worker could not start or monitor the training container",
                    )
                except Exception:
                    logger.exception("Unable to record failure for job %s", job_id)

    def execute_job(self, job_id: str):
        job_data = self.request(
            "GET",
            f"/api/jobs/internal/{job_id}",
        ).json()
        if job_data["status"] != "queued":
            logger.info("Ignoring job %s with status %s", job_id, job_data["status"])
            return

        job_dir = self.workspace / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        with (job_dir / "config.json").open("w", encoding="utf-8") as config_file:
            json.dump(job_data["config"], config_file, indent=2)

        script_path = self.generate_training_script(job_data, job_dir)
        self.update_job_status(
            job_id,
            "running",
            started_at=datetime.utcnow().isoformat(),
        )

        device_requests = None
        if job_data["gpu_count"] > 0:
            device_requests = [
                DeviceRequest(
                    count=job_data["gpu_count"],
                    capabilities=[["gpu"]],
                )
            ]

        container = self.docker_client.containers.run(
            self.training_image,
            command=["python", f"/workspace/jobs/{job_id}/{script_path.name}"],
            name=f"nexusml-job-{job_id}",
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
            labels={"nexusml.job_id": job_id},
        )

        self.monitor_container(job_id, container)

    def monitor_container(self, job_id: str, container):
        cancelled = False
        while True:
            container.reload()
            if container.status == "exited":
                break
            if self.redis_client.exists(f"cancel_job:{job_id}"):
                cancelled = True
                container.kill()
                break
            time.sleep(1)

        result = container.wait()
        logs = container.logs(tail=2000).decode("utf-8", errors="replace")
        container.remove(force=True)

        if logs:
            logger.info("Training output for %s:\n%s", job_id, logs[-12000:])
        if cancelled:
            self.update_job_status(
                job_id,
                "cancelled",
                completed_at=datetime.utcnow().isoformat(),
            )
        elif result["StatusCode"] == 0:
            self.update_job_status(
                job_id,
                "completed",
                completed_at=datetime.utcnow().isoformat(),
                output_path=f"/data/jobs/{job_id}/output",
            )
        else:
            self.update_job_status(
                job_id,
                "failed",
                completed_at=datetime.utcnow().isoformat(),
                error_message=f"Training container exited with code {result['StatusCode']}",
            )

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
            try:
                container = self.docker_client.containers.get(f"nexusml-job-{job['id']}")
            except docker.errors.NotFound:
                self.update_job_status(
                    job["id"],
                    "failed",
                    completed_at=datetime.utcnow().isoformat(),
                    error_message="Worker restarted after the training container was lost",
                )
                continue
            self.monitor_container(job["id"], container)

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

    def update_job_status(self, job_id: str, status: str, **kwargs):
        self.request(
            "PATCH",
            f"/api/jobs/internal/{job_id}",
            json={"status": status, **kwargs},
        )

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
