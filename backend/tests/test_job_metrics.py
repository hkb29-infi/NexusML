import unittest
import uuid
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.models import Base
from backend.models.job import Metric
from backend.services.job_service import JobService


class JobMetricsTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        self.db = sessionmaker(bind=engine)()
        self.addCleanup(self.db.close)
        self.service = JobService.__new__(JobService)
        self.job_id = uuid.uuid4()
        self.now = datetime(2026, 1, 1)

    def log(self, run, *steps, name="train_loss"):
        """Log steps one second apart, each with the number of its run as the value."""
        for step in steps:
            self.now += timedelta(seconds=1)
            self.db.add(
                Metric(
                    job_id=self.job_id,
                    step=step,
                    metric_name=name,
                    metric_value=run,
                    timestamp=self.now,
                )
            )
        self.db.commit()

    def points(self, name="train_loss"):
        metrics = self.service.get_job_metrics(self.db, self.job_id)
        return [(point["step"], point["value"]) for point in metrics[name]]

    def test_run_without_a_retry_is_returned_whole(self):
        self.log(1, 1, 11, 21)

        self.assertEqual(self.points(), [(1, 1), (11, 1), (21, 1)])

    def test_retry_that_starts_over_replaces_the_old_run(self):
        self.log(1, 1, 11, 21)
        self.log(2, 1, 11)

        self.assertEqual(self.points(), [(1, 2), (11, 2)])

    def test_retry_that_continues_keeps_what_came_before(self):
        self.log(1, 1, 11, 21, 31)
        self.log(2, 21, 31, 41)

        self.assertEqual(self.points(), [(1, 1), (11, 1), (21, 2), (31, 2), (41, 2)])

    def test_late_point_from_the_old_container_does_not_stay(self):
        self.log(1, 1, 11, 21)
        self.log(2, 1)
        self.log(1, 31)
        self.log(2, 11)

        self.assertEqual(self.points(), [(1, 2), (11, 2)])

    def test_metrics_do_not_affect_each_other(self):
        self.log(1, 100, 200)
        self.log(1, 1, 2, name="epoch_loss")

        self.assertEqual(self.points(), [(100, 1), (200, 1)])
        self.assertEqual(self.points("epoch_loss"), [(1, 1), (2, 1)])


if __name__ == "__main__":
    unittest.main()
