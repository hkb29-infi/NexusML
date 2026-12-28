import threading
import time
import unittest

from executor.main import JobExecutor


class FakeRedis:
    def __init__(self):
        self.lock = threading.Lock()
        self.values = {}
        self.set_calls = 0

    def set(self, key, value, ex):
        with self.lock:
            self.values[key] = (value, ex)
            self.set_calls += 1

    def delete(self, key):
        with self.lock:
            self.values.pop(key, None)


class JobHeartbeatTests(unittest.TestCase):
    def test_heartbeat_refreshes_in_background_and_is_deleted_on_exit(self):
        executor = JobExecutor.__new__(JobExecutor)
        executor.redis_client = FakeRedis()
        executor.heartbeat_interval_seconds = 0.01
        executor.heartbeat_ttl_seconds = 0.03
        executor.get_job = lambda _: {"attempt_id": 1, "status": "running"}
        heartbeat_key = "heartbeat:test-job:1"

        with executor.job_heartbeat("test-job", 1):
            self.assertEqual(
                executor.redis_client.values[heartbeat_key],
                ("alive", 0.03),
            )
            time.sleep(0.04)

        self.assertGreaterEqual(executor.redis_client.set_calls, 2)
        self.assertNotIn(heartbeat_key, executor.redis_client.values)


if __name__ == "__main__":
    unittest.main()
