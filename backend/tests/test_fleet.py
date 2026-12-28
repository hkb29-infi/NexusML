import unittest
from datetime import datetime, timedelta

from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.api.routes import fleet
from backend.core.config import settings
from backend.models.fleet import FleetEvent, Gpu, Node
from backend.schemas.fleet import FleetEventResponse, NodeReport


def gpu(index, **metrics):
    return {
        "id": f"GPU-{index}",
        "index": index,
        "model": "Test GPU",
        "memory_mb": 1024,
        "metrics": metrics,
    }


def fault(code="79", key="fault-1", occurred_at="2026-12-27T12:00:00Z"):
    return {
        "kind": "xid",
        "code": code,
        "gpu_id": "GPU-0",
        "occurred_at": occurred_at,
        "dedupe_key": key,
    }


class FleetTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        for model in (Node, Gpu, FleetEvent):
            model.__table__.create(engine)
        self.db = sessionmaker(bind=engine, autoflush=False)()
        self.addCleanup(self.db.close)

    def report(self, token=settings.WORKER_TOKEN, **changes):
        report = NodeReport(
            **{
                "source": "simulated",
                "job_slots": 1,
                "memory_gb": 64,
                "gpus": [gpu(0), gpu(1)],
                **changes,
            }
        )
        return fleet.report_node(report, "node-1", token, self.db)

    def nodes(self):
        self.db.expire_all()
        return [node.model_dump() for node in fleet.list_nodes(self.db, None)]

    def events(self):
        return [
            FleetEventResponse.model_validate(event).model_dump()
            for event in fleet.list_events(50, self.db, None)
        ]

    def test_first_report_adds_the_node_and_its_gpus(self):
        response = self.report(gpus=[gpu(1), gpu(0, temperature_c=41.5)])

        self.assertEqual((response.node_id, response.state), ("node-1", "healthy"))
        [node] = self.nodes()
        self.assertTrue(node["online"])
        self.assertEqual([item["index"] for item in node["gpus"]], [0, 1])
        self.assertEqual(node["gpus"][0]["last_metrics"], {"temperature_c": 41.5})
        self.assertEqual([event["kind"] for event in self.events()], ["node_joined"])

    def test_later_reports_update_the_node_without_new_events(self):
        self.report()
        self.report(memory_gb=128, gpus=[gpu(0, temperature_c=60), gpu(1)])

        [node] = self.nodes()
        self.assertEqual(node["memory_gb"], 128)
        self.assertEqual(node["gpus"][0]["last_metrics"], {"temperature_c": 60})
        self.assertEqual(len(self.events()), 1)

    def test_silent_node_is_offline_and_keeps_its_state_when_it_returns(self):
        self.report()
        node = self.db.get(Node, "node-1")
        node.state = "quarantined"
        node.last_seen_at = datetime.utcnow() - timedelta(
            seconds=settings.FLEET_NODE_TIMEOUT_SECONDS + 1
        )
        self.db.commit()
        [node] = self.nodes()
        self.assertFalse(node["online"])

        self.report()

        [node] = self.nodes()
        self.assertTrue(node["online"])
        self.assertEqual(node["state"], "quarantined")

    def test_gpu_left_out_of_a_report_is_missing_until_it_returns(self):
        self.report()
        self.report(gpus=[gpu(0)])
        self.report(gpus=[gpu(0)])

        [node] = self.nodes()
        self.assertEqual([item["health"] for item in node["gpus"]], ["ok", "missing"])

        self.report()

        [node] = self.nodes()
        self.assertEqual([item["health"] for item in node["gpus"]], ["ok", "ok"])
        self.assertEqual(
            [event["kind"] for event in self.events()],
            ["gpu_returned", "gpu_missing", "node_joined"],
        )

    def test_repeated_fault_is_stored_once(self):
        self.report(events=[fault(), fault()])
        self.report(events=[fault(), fault(code="63", key="fault-2")])

        faults = [event for event in self.events() if event["kind"] == "xid"]
        self.assertEqual(sorted(event["code"] for event in faults), ["63", "79"])

    def test_api_decides_how_serious_a_fault_is(self):
        self.report(
            events=[fault(code=code, key=code) for code in ("79", "63", "13")]
        )

        severities = {
            event["code"]: event["severity"]
            for event in self.events()
            if event["kind"] == "xid"
        }
        self.assertEqual(severities, {"79": "critical", "63": "warning", "13": "info"})

    def test_fault_time_is_stored_in_utc(self):
        self.report(events=[fault(occurred_at="2026-12-27T07:00:00-05:00")])

        [event] = [event for event in self.events() if event["kind"] == "xid"]
        self.assertEqual(event["occurred_at"], datetime(2026, 12, 27, 12))

    def test_report_with_a_repeated_gpu_id_is_rejected(self):
        with self.assertRaises(ValidationError):
            self.report(gpus=[gpu(0), gpu(0)])

    def test_report_needs_the_worker_token(self):
        with self.assertRaises(HTTPException) as raised:
            self.report(token="wrong")

        self.assertEqual(raised.exception.status_code, 401)
        self.assertEqual(self.nodes(), [])


if __name__ == "__main__":
    unittest.main()
