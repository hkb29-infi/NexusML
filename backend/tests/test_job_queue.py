import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from backend.schemas.job import JobConfig
from backend.schemas.job import WorkerJobClaim
from backend.services.job_service import JobService


class FakePriorityQueue:
    def __init__(self):
        self.entries = {}

    def zadd(self, key, entries):
        self.entries.update(entries)

    def bzpopmin(self, key, timeout):
        if not self.entries:
            return None
        member = min(self.entries, key=self.entries.get)
        score = self.entries.pop(member)
        return key, member, score


class JobQueueTests(unittest.TestCase):
    def test_high_priority_jobs_are_dequeued_first(self):
        service = JobService.__new__(JobService)
        service.redis_client = FakePriorityQueue()
        jobs = {
            str(uuid.uuid4()): SimpleNamespace(priority=1, status="queued"),
            str(uuid.uuid4()): SimpleNamespace(priority=10, status="queued"),
        }

        for job_id, job in jobs.items():
            with patch.object(service, "get_job", return_value=job):
                self.assertTrue(service.enqueue_job(None, uuid.UUID(job_id)))

        expected_first = max(jobs, key=lambda job_id: jobs[job_id].priority)
        self.assertEqual(service.dequeue_job(), expected_first)

    def test_non_queued_jobs_are_not_enqueued(self):
        service = JobService.__new__(JobService)
        service.redis_client = FakePriorityQueue()
        job_id = uuid.uuid4()
        with patch.object(service, "get_job", return_value=SimpleNamespace(status="cancelled")):
            self.assertFalse(service.enqueue_job(None, job_id))
        self.assertEqual(service.redis_client.entries, {})

    def test_cancelled_job_cannot_be_started_by_a_late_worker(self):
        service = JobService.__new__(JobService)
        job = SimpleNamespace(status="cancelled")
        with patch.object(service, "lock_job", return_value=job):
            self.assertIsNone(
                service.claim_job(None, uuid.uuid4(), WorkerJobClaim(worker_id="worker-a"))
            )
        self.assertEqual(job.status, "cancelled")

    def test_job_configuration_accepts_supported_training_settings(self):
        config = JobConfig(
            model="resnet18",
            dataset="cifar10",
            epochs=3,
            batch_size=32,
            learning_rate=0.001,
            optimizer="adam",
        )
        self.assertEqual(config.model, "resnet18")

    def test_job_configuration_rejects_unsupported_datasets(self):
        with self.assertRaises(ValidationError):
            JobConfig(
                model="resnet18",
                dataset="imagenet",
                epochs=3,
                batch_size=32,
                learning_rate=0.001,
                optimizer="adam",
            )


if __name__ == "__main__":
    unittest.main()
