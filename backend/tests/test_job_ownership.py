import unittest
import uuid

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.models import Base
from backend.models.job import Job
from backend.schemas.job import WorkerJobClaim, WorkerJobUpdate
from backend.services.job_service import JobService, heartbeat_key


class FakeRedis:
    def __init__(self):
        self.values = {}

    def exists(self, key):
        return key in self.values

    def set(self, key, value, ex):
        self.values[key] = value


class JobOwnershipTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.db = sessionmaker(bind=engine)()
        self.addCleanup(self.db.close)
        self.service = JobService.__new__(JobService)
        self.service.redis_client = FakeRedis()
        job = Job(user_id=uuid.uuid4(), name="job", config={}, status="queued")
        self.db.add(job)
        self.db.commit()
        self.job_id = job.id

    def claim(self, worker_id, takeover=False):
        job = self.service.claim_job(
            self.db, self.job_id, WorkerJobClaim(worker_id=worker_id, takeover=takeover)
        )
        return job and job.attempt_id

    def finish(self, attempt_id, status="completed"):
        return self.service.update_job(
            self.db, self.job_id, WorkerJobUpdate(attempt_id=attempt_id, status=status)
        )

    def expire_heartbeats(self):
        self.service.redis_client.values.clear()

    def job(self):
        return self.service.get_job(self.db, self.job_id)

    def test_only_the_first_worker_can_claim_a_queued_job(self):
        self.assertEqual(self.claim("worker-a"), 1)
        self.assertIsNone(self.claim("worker-b"))

        self.assertEqual(self.job().worker_id, "worker-a")
        self.assertEqual(self.job().status, "running")
        self.assertIsNotNone(self.job().started_at)
        self.assertIn(heartbeat_key(self.job_id, 1), self.service.redis_client.values)

    def test_running_job_cannot_be_taken_over_while_its_worker_is_alive(self):
        self.claim("worker-a")

        self.assertIsNone(self.claim("worker-b", takeover=True))
        self.assertEqual(self.job().worker_id, "worker-a")

    def test_running_job_can_be_taken_over_once_after_its_heartbeat_expires(self):
        self.claim("worker-a")
        self.expire_heartbeats()

        self.assertEqual(self.claim("worker-b", takeover=True), 2)
        self.assertIsNone(self.claim("worker-c", takeover=True))
        self.assertEqual(self.job().worker_id, "worker-b")

    def test_restarted_worker_resumes_its_own_job_without_waiting(self):
        self.claim("worker-a")

        self.assertEqual(self.claim("worker-a", takeover=True), 2)

    def test_only_running_jobs_can_be_taken_over(self):
        self.assertIsNone(self.claim("worker-a", takeover=True))
        self.finish(self.claim("worker-a"))
        self.assertIsNone(self.claim("worker-a", takeover=True))

    def test_result_from_a_replaced_attempt_is_rejected(self):
        old_attempt = self.claim("worker-a")
        self.expire_heartbeats()
        new_attempt = self.claim("worker-b", takeover=True)

        self.assertIsNone(self.finish(old_attempt, "failed"))
        self.assertEqual(self.job().status, "running")
        self.assertIsNotNone(self.finish(new_attempt))
        self.assertEqual(self.job().status, "completed")


if __name__ == "__main__":
    unittest.main()
