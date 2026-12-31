import unittest
import uuid
from datetime import datetime, timedelta
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.api.routes import fleet
from backend.core.config import settings
from backend.models.fleet import FleetEvent, Gpu, Node, Placement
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
        for model in (Node, Gpu, FleetEvent, Placement):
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
        self.assertEqual([item["health"] for item in node["gpus"]], ["ok", "warning"])
        self.assertEqual(
            [event["kind"] for event in self.events() if event["kind"] != "state_changed"],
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

    def test_reply_names_reported_placements_that_are_over(self):
        self.report()
        ids = {}
        for state in ("placed", "running", "releasing", "released"):
            # A high attempt number stands for a job that was taken over.
            placement = Placement(
                job_id=uuid.uuid4(),
                node_id="node-1",
                state=state,
                attempt_id=5,
                placed_at=datetime.utcnow(),
            )
            self.db.add(placement)
            self.db.commit()
            ids[state] = placement.id
        unknown = 999

        response = self.report(placements=[*ids.values(), unknown])

        self.assertEqual(
            response.ended_placements, [ids["releasing"], ids["released"], unknown]
        )
        self.assertEqual(self.report().ended_placements, [])

    def node(self):
        [node] = self.nodes()
        return node

    def let_time_pass(self, **duration):
        """Pretend the node has reported without problems for this much longer."""
        node = self.db.get(Node, "node-1")
        node.clean_since -= timedelta(**duration)
        self.db.commit()

    def go_silent(self, **duration):
        """Pretend this long has gone by since the node's last report."""
        node = self.db.get(Node, "node-1")
        node.clean_since -= timedelta(**duration)
        node.last_seen_at -= timedelta(**duration)
        self.db.commit()

    def act(self, action, enabled=True, node_id="node-1"):
        with patch.object(settings, "FLEET_ACTIONS_ENABLED", enabled):
            return action(node_id, self.db, None)

    def assert_refused(self, status_code, action, **options):
        with self.assertRaises(HTTPException) as raised:
            self.act(action, **options)
        self.assertEqual(raised.exception.status_code, status_code)

    def test_critical_fault_cordons_the_node_until_an_operator_returns_it(self):
        response = self.report(events=[fault("79")])

        self.assertEqual(response.state, "cordoned")
        self.assertEqual(self.node()["state_reason"], "Xid 79 on GPU 0")
        self.assertEqual(self.node()["gpus"][0]["health"], "failed")

        self.let_time_pass(days=1)
        self.report(events=[fault("79")])
        self.assertEqual(self.node()["state"], "cordoned")

        self.act(fleet.return_node)
        self.assertEqual(self.node()["state"], "healthy")
        self.assertIsNone(self.node()["state_reason"])
        self.assertEqual(self.node()["gpus"][0]["health"], "ok")

        # The agent may send the old fault again; it must not count twice.
        self.assertEqual(self.report(events=[fault("79")]).state, "healthy")

    def test_warning_degrades_the_node_until_it_has_been_clean_for_a_while(self):
        self.assertEqual(self.report(events=[fault("63")]).state, "degraded")
        self.assertEqual(self.node()["gpus"][0]["health"], "warning")

        self.let_time_pass(minutes=9)
        self.assertEqual(self.report().state, "degraded")

        self.let_time_pass(minutes=1)
        self.assertEqual(self.report().state, "healthy")
        self.assertEqual(self.node()["gpus"][0]["health"], "ok")

    def test_critical_fault_cordons_a_degraded_node(self):
        self.report(events=[fault("63", key="a")])

        self.assertEqual(self.report(events=[fault("48", key="b")]).state, "cordoned")

    def test_application_fault_leaves_the_node_healthy(self):
        self.assertEqual(self.report(events=[fault("13")]).state, "healthy")
        self.assertEqual(self.node()["gpus"][0]["health"], "ok")

    def test_node_cannot_recover_while_a_gpu_is_missing(self):
        self.report()
        self.assertEqual(self.report(gpus=[gpu(0)]).state, "degraded")

        self.let_time_pass(hours=1)
        self.assertEqual(self.report(gpus=[gpu(0)]).state, "degraded")

        self.report()
        self.let_time_pass(minutes=10)
        self.assertEqual(self.report().state, "healthy")

    def test_operator_can_cordon_and_return_a_healthy_node(self):
        self.report()

        self.assertEqual(self.act(fleet.cordon_node).state, "cordoned")
        self.assertEqual(self.report().state, "cordoned")
        self.assert_refused(409, fleet.cordon_node)
        self.assertEqual(self.act(fleet.return_node).state, "healthy")
        self.assert_refused(409, fleet.return_node)

    def test_critical_fault_on_a_cordoned_node_replaces_the_reason(self):
        self.report()
        self.act(fleet.cordon_node)

        self.report(events=[fault("79")])

        self.assertEqual(self.node()["state_reason"], "Xid 79 on GPU 0")
        self.assert_refused(409, fleet.return_node)

    def test_node_is_only_returned_when_it_reports_cleanly(self):
        self.report(events=[fault("79")])
        self.assert_refused(409, fleet.return_node)

        self.go_silent(minutes=5)
        self.assert_refused(409, fleet.return_node)

        self.report(gpus=[gpu(0)])
        self.let_time_pass(minutes=5)
        self.assert_refused(409, fleet.return_node)

    def test_time_offline_does_not_count_as_time_without_problems(self):
        self.report(events=[fault("63", key="a")])
        self.go_silent(hours=1)
        self.assertEqual(self.report().state, "degraded")

        self.report(events=[fault("79", key="b")])
        self.go_silent(hours=1)
        self.report()
        self.assert_refused(409, fleet.return_node)
        self.let_time_pass(minutes=1)
        self.assertEqual(self.act(fleet.return_node).state, "healthy")

    def remove_gpu(self, gpu_id):
        return lambda node_id, db, user: fleet.remove_gpu(node_id, gpu_id, db, user)

    def test_node_returns_after_a_failed_gpu_is_replaced(self):
        self.report(events=[fault("79")])
        replaced = [{**gpu(0), "id": "GPU-NEW"}, gpu(1)]
        self.report(gpus=replaced)
        self.let_time_pass(minutes=5)
        self.assert_refused(409, fleet.return_node)

        self.act(self.remove_gpu("GPU-0"))
        self.report(gpus=replaced)

        self.assertEqual(self.act(fleet.return_node).state, "healthy")
        self.assertEqual([item["id"] for item in self.node()["gpus"]], ["GPU-NEW", "GPU-1"])
        self.assertIn("gpu_removed", [event["kind"] for event in self.events()])

    def test_degraded_node_recovers_after_a_missing_gpu_is_removed(self):
        self.report()
        self.report(gpus=[gpu(0)])
        self.act(self.remove_gpu("GPU-1"))

        self.let_time_pass(minutes=10)
        self.assertEqual(self.report(gpus=[gpu(0)]).state, "healthy")

    def test_only_a_missing_gpu_can_be_removed(self):
        self.report()

        self.assert_refused(409, self.remove_gpu("GPU-0"))
        self.assert_refused(404, self.remove_gpu("GPU-9"))
        self.assert_refused(403, self.remove_gpu("GPU-0"), enabled=False)

    def test_state_changes_are_recorded(self):
        self.report(events=[fault("79")])

        [change] = [event for event in self.events() if event["kind"] == "state_changed"]
        self.assertEqual(
            change["details"],
            {"from": "healthy", "to": "cordoned", "reason": "Xid 79 on GPU 0"},
        )

    def test_actions_are_refused_when_turned_off_or_the_node_is_unknown(self):
        self.report()

        for action in (fleet.cordon_node, fleet.return_node):
            self.assert_refused(403, action, enabled=False)
            self.assert_refused(404, action, node_id="node-9")
        self.assertEqual(self.node()["state"], "healthy")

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
