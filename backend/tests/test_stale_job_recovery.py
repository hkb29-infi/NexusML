import unittest
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace

import redis

from backend.models.job import Job
from backend.services.job_service import JobService, STALE_JOB_ERROR


class FakeRedis:
    def __init__(self, heartbeats=()):
        self.heartbeats = set(heartbeats)
        self.entries = {}

    def exists(self, key):
        return key in self.heartbeats

    def zadd(self, key, entries):
        self.entries.update(entries)


class FakeQuery:
    def __init__(self, jobs):
        self.jobs = jobs

    def filter(self, *_):
        return self

    def with_for_update(self):
        return self

    def all(self):
        return self.jobs

    def first(self):
        return self.jobs[0] if self.jobs else None


class FakeSession:
    def __init__(self, jobs):
        self.jobs = jobs
        self.saved = []

    def query(self, _):
        return FakeQuery(self.jobs)

    def commit(self):
        self.saved.append([(job.status, job.retry_count) for job in self.jobs])

    def rollback(self):
        pass


def make_running_job(*, retry_count=0, max_retries=3, started_at=None):
    return SimpleNamespace(
        id=uuid.uuid4(),
        status="running",
        attempt_id=2,
        priority=4,
        retry_count=retry_count,
        max_retries=max_retries,
        started_at=started_at or datetime.utcnow() - timedelta(minutes=1),
        completed_at=None,
        error_message=None,
    )


class StaleJobRecoveryTests(unittest.TestCase):
    def make_service(self, heartbeats=()):
        service = JobService.__new__(JobService)
        service.redis_client = FakeRedis(heartbeats)
        return service

    def test_running_job_with_heartbeat_is_left_untouched(self):
        job = make_running_job()
        service = self.make_service({f"heartbeat:{job.id}:2"})

        stale_count = service.reconcile_stale_jobs(FakeSession([job]))

        self.assertEqual(stale_count, 0)
        self.assertEqual(job.status, "running")
        self.assertEqual(job.retry_count, 0)
        self.assertIsNone(job.error_message)
        self.assertEqual(service.redis_client.entries, {})

    def test_heartbeat_from_an_older_attempt_does_not_keep_job_alive(self):
        job = make_running_job()
        service = self.make_service({f"heartbeat:{job.id}:1"})

        self.assertEqual(service.reconcile_stale_jobs(FakeSession([job])), 1)
        self.assertEqual(job.status, "queued")

    def test_missing_heartbeat_marks_and_requeues_job_with_retries_left(self):
        job = make_running_job()
        service = self.make_service()

        stale_count = service.reconcile_stale_jobs(FakeSession([job]))

        self.assertEqual(stale_count, 1)
        self.assertEqual(job.status, "queued")
        self.assertEqual(job.retry_count, 1)
        self.assertEqual(job.error_message, STALE_JOB_ERROR)
        self.assertIsNone(job.started_at)
        self.assertEqual(set(service.redis_client.entries), {str(job.id)})

    def test_retry_is_saved_in_one_step(self):
        # A crash after any save must leave a job that still gets its retry.
        db = FakeSession([make_running_job()])

        self.make_service().reconcile_stale_jobs(db)

        self.assertEqual(db.saved, [[("queued", 1)]])

    def test_job_stays_queued_when_redis_is_down(self):
        job = make_running_job()
        service = self.make_service()

        def fail(*_):
            raise redis.ConnectionError

        service.redis_client.zadd = fail
        with self.assertLogs("backend.services.job_service", "ERROR"):
            service.reconcile_stale_jobs(FakeSession([job]))

        self.assertEqual((job.status, job.retry_count), ("queued", 1))

    def test_missing_heartbeat_fails_job_after_retry_limit(self):
        job = make_running_job(retry_count=3, max_retries=3)
        service = self.make_service()

        stale_count = service.reconcile_stale_jobs(FakeSession([job]))

        self.assertEqual(stale_count, 1)
        self.assertEqual(job.status, "failed")
        self.assertEqual(job.retry_count, 3)
        self.assertEqual(job.error_message, STALE_JOB_ERROR)
        self.assertEqual(service.redis_client.entries, {})

    def test_recently_started_job_gets_heartbeat_grace_period(self):
        job = make_running_job(started_at=datetime.utcnow())
        service = self.make_service()

        stale_count = service.reconcile_stale_jobs(FakeSession([job]))

        self.assertEqual(stale_count, 0)
        self.assertEqual(job.status, "running")
        self.assertEqual(job.retry_count, 0)


if __name__ == "__main__":
    unittest.main()
