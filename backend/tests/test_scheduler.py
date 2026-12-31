import os
import random
import threading
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from unittest.mock import patch

from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from backend.models import Base, Gpu, GpuAllocation, Job, Node, Placement, User
from backend.services.scheduler import Scheduler

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")


@unittest.skipUnless(DATABASE_URL, "TEST_DATABASE_URL is not set")
class SchedulerTests(unittest.TestCase):
    """Run on PostgreSQL, because locks and partial indexes are what is tested."""

    def setUp(self):
        schema = f"scheduler_test_{uuid.uuid4().hex}"
        admin = create_engine(DATABASE_URL)
        self.addCleanup(admin.dispose)
        with admin.begin() as connection:
            connection.execute(text(f"CREATE SCHEMA {schema}"))
        self.addCleanup(self.drop_schema, admin, schema)
        engine = create_engine(
            DATABASE_URL, connect_args={"options": f"-csearch_path={schema}"}
        )
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.new_session = sessionmaker(bind=engine, autoflush=False)
        self.db = self.new_session()
        self.addCleanup(self.db.close)
        self.user = User(username="test", email="test@example.com", hashed_password="x")
        self.db.add(self.user)
        self.db.commit()
        self.scheduler = Scheduler()
        # The lock covers the whole database, where a running API may hold the real one.
        self.lock_id = random.getrandbits(62)
        lock = patch("backend.services.scheduler.SCHEDULER_LOCK_ID", self.lock_id)
        lock.start()
        self.addCleanup(lock.stop)
        self.job_count = 0

    @staticmethod
    def drop_schema(admin, schema):
        with admin.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))

    def add_node(self, node_id, gpus=4, **changes):
        node = Node(
            **{
                "id": node_id,
                "state": "healthy",
                "job_slots": 4,
                "memory_gb": 64,
                "last_seen_at": datetime.utcnow(),
                **changes,
            }
        )
        node.gpus = [
            Gpu(id=f"{node_id}-gpu-{index}", index=index, model="Test GPU", memory_mb=1024)
            for index in range(gpus)
        ]
        self.db.add(node)
        self.db.commit()
        return node

    def add_job(self, gpu_count=1, **changes):
        self.job_count += 1
        job = Job(
            **{
                "user_id": self.user.id,
                "name": "test",
                "config": {},
                "gpu_count": gpu_count,
                "memory_gb": 1,
                "created_at": datetime(2026, 1, 1) + timedelta(seconds=self.job_count),
                **changes,
            }
        )
        self.db.add(job)
        self.db.commit()
        return job.id

    def book(self):
        """Run one pass and return its decisions by job."""
        return {
            decision.job_id: decision
            for decision in self.scheduler.run_pass(self.db, book=True)
        }

    def test_job_gets_all_its_gpus_on_the_tightest_node(self):
        self.add_node("node-1", gpus=4)
        self.add_node("node-2", gpus=2)
        job_id = self.add_job(gpu_count=2)

        self.book()

        placement = self.db.query(Placement).one()
        self.assertEqual(
            (placement.job_id, placement.node_id, placement.state), (job_id, "node-2", "placed")
        )
        self.assertEqual(
            {allocation.gpu_id for allocation in placement.allocations},
            {"node-2-gpu-0", "node-2-gpu-1"},
        )

    def test_job_that_does_not_fit_on_one_node_holds_nothing(self):
        self.add_node("node-1", gpus=2)
        self.add_node("node-2", gpus=4)
        self.add_job(gpu_count=1)
        self.add_job(gpu_count=2)
        large = self.add_job(gpu_count=4)

        decision = self.book()[large]

        self.assertIsNone(decision.node_id)
        self.assertEqual(
            decision.waiting_reason, "Needs 4 GPUs; the most free on one node is 2"
        )
        self.assertEqual(self.db.query(Placement).filter_by(job_id=large).count(), 0)

    def test_higher_priority_then_older_jobs_go_first(self):
        self.add_node("node-1", gpus=2)
        newer = self.add_job(created_at=datetime(2026, 2, 1))
        older = self.add_job(created_at=datetime(2026, 1, 1))
        urgent = self.add_job(created_at=datetime(2026, 3, 1), priority=5)

        decisions = self.book()

        self.assertEqual(list(decisions), [urgent, older, newer])
        self.assertIsNone(decisions[newer].node_id)

    def test_a_placed_job_is_not_placed_again(self):
        self.add_node("node-1")
        self.add_job()

        self.assertEqual(len(self.book()), 1)
        self.assertEqual(self.book(), {})

    def test_jobs_without_an_owner_take_no_capacity(self):
        # Databases from before jobs had owners still allow and hold such jobs.
        self.db.execute(text("ALTER TABLE jobs ALTER COLUMN user_id DROP NOT NULL"))
        self.add_node("node-1", job_slots=1)
        self.add_job(user_id=None)
        owned = self.add_job()

        decisions = self.book()

        self.assertEqual(list(decisions), [owned])
        self.assertEqual(decisions[owned].node_id, "node-1")

    def test_degraded_node_is_used_only_when_no_healthy_node_fits(self):
        self.add_node("node-1", gpus=1, state="degraded")
        self.add_node("node-2", gpus=1)
        first, second = self.add_job(), self.add_job()

        decisions = self.book()

        self.assertEqual(decisions[first].node_id, "node-2")
        self.assertEqual(decisions[second].node_id, "node-1")

    def test_cordoned_and_offline_nodes_get_no_jobs(self):
        self.add_node("node-1", state="cordoned")
        self.add_node("node-2", last_seen_at=datetime.utcnow() - timedelta(minutes=5))
        job_id = self.add_job()

        self.assertEqual(self.book()[job_id].waiting_reason, "No node is taking jobs")

    def test_unhealthy_gpus_are_not_used(self):
        node = self.add_node("node-1", gpus=2)
        node.gpus[0].health = "warning"
        self.db.commit()
        job_id = self.add_job()

        self.assertEqual(self.book()[job_id].gpu_ids, ["node-1-gpu-1"])

    def test_job_slots_and_memory_limit_jobs_without_gpus(self):
        self.add_node("node-1", job_slots=1, memory_gb=64)
        self.add_node("node-2", job_slots=4, memory_gb=10)
        jobs = [self.add_job(gpu_count=0, memory_gb=8) for _ in range(3)]

        decisions = self.book()

        self.assertEqual(
            [decisions[job_id].node_id for job_id in jobs], ["node-1", "node-2", None]
        )
        self.assertEqual(
            decisions[jobs[2]].waiting_reason,
            "No node has a free job slot with enough GPUs and memory",
        )

    def test_job_larger_than_every_node_says_so(self):
        self.add_node("node-1", gpus=4)
        too_many_gpus = self.add_job(gpu_count=8)
        too_much_memory = self.add_job(memory_gb=128)

        decisions = self.book()

        self.assertEqual(
            decisions[too_many_gpus].waiting_reason, "Needs 8 GPUs; the largest node has 4"
        )
        self.assertEqual(
            decisions[too_much_memory].waiting_reason,
            "Needs 128 GB of memory; the largest node has 64 GB",
        )

    def test_gpus_stay_held_until_they_are_released(self):
        self.add_node("node-1", gpus=1)
        finished = self.add_job()
        self.book()
        self.db.get(Job, finished).status = "completed"
        placement = self.db.query(Placement).one()
        placement.state = "releasing"
        self.db.commit()
        waiting = self.add_job()
        self.assertIsNone(self.book()[waiting].node_id)

        placement.state = "released"
        placement.released_at = placement.allocations[0].released_at = datetime.utcnow()
        self.db.commit()

        self.assertEqual(self.book()[waiting].node_id, "node-1")

    def test_two_schedulers_never_book_the_same_gpu(self):
        # Without the lock that makes them take turns, so the others are tested too.
        for index in range(3):
            self.add_node(f"node-{index}", gpus=4)
        for _ in range(20):
            self.add_job()
        start = threading.Barrier(4)

        def run(_):
            with self.new_session() as db:
                start.wait()
                return Scheduler().run_pass(db, book=True)

        with patch(
            "backend.services.scheduler.text", return_value=text("SELECT :id IS NOT NULL")
        ), ThreadPoolExecutor(4) as pool:
            list(pool.map(run, range(4)))

        held = [gpu_id for (gpu_id,) in self.db.query(GpuAllocation.gpu_id)]
        self.assertEqual((len(held), len(set(held))), (12, 12))
        self.assertEqual(self.db.query(Placement).count(), 12)

    def test_schedulers_take_turns(self):
        self.add_node("node-1")
        self.add_job()
        with self.new_session() as other:
            other.execute(text("SELECT pg_advisory_xact_lock(:id)"), {"id": self.lock_id})
            self.assertEqual(self.book(), {})

        self.assertEqual(len(self.book()), 1)

    def test_database_refuses_to_book_a_gpu_twice(self):
        self.add_node("node-1")
        for _ in range(2):
            self.db.add(
                Placement(
                    job_id=self.add_job(),
                    node_id="node-1",
                    state="placed",
                    placed_at=datetime.utcnow(),
                    allocations=[GpuAllocation(gpu_id="node-1-gpu-0")],
                )
            )

        with self.assertRaises(IntegrityError):
            self.db.commit()

    def test_logging_choices_stores_nothing_and_does_not_repeat_itself(self):
        self.add_node("node-1", gpus=1)
        placed, waiting = self.add_job(), self.add_job()

        with self.assertLogs("backend.services.scheduler", "INFO") as logs:
            self.scheduler.log_choices(self.db)
            self.scheduler.log_choices(self.db)

        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                f"Job {placed} would go to node-1 with GPUs node-1-gpu-0",
                f"Job {waiting} would wait: Needs 1 GPU; the most free on one node is 0",
            ],
        )
        self.assertEqual(self.db.query(Placement).count(), 0)
        self.assertEqual({job.status for job in self.db.query(Job)}, {"queued"})
