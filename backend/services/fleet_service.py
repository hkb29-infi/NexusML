from datetime import datetime, timedelta
from typing import List, Optional

from sqlalchemy.orm import Session, selectinload

from backend.core.config import settings
from backend.models.fleet import FleetEvent, Gpu, Node
from backend.schemas.fleet import NodeReport, NodeResponse

# Based on NVIDIA's Xid catalog and GPU node triage guide:
# https://docs.nvidia.com/deploy/xid-errors/latest/analyzing-xid-catalog.html
# Any other Xid usually ends the job rather than the node, so it is only recorded.
CRITICAL_XIDS = {
    "48",  # uncorrectable memory error
    "64",  # memory remapping failed
    "79",  # GPU has fallen off the bus
    "95",  # uncontained memory error
}
WARNING_XIDS = {"63"}  # memory remapped, reset due


def xid_severity(code: str) -> str:
    if code in CRITICAL_XIDS:
        return "critical"
    if code in WARNING_XIDS:
        return "warning"
    return "info"


class FleetService:
    def record_report(self, db: Session, node_id: str, report: NodeReport) -> Node:
        """Store what an agent sees on its node, in one transaction."""
        now = datetime.utcnow()
        # The lock keeps two reports for one node from storing the same event twice.
        node = db.query(Node).filter(Node.id == node_id).with_for_update().first()
        is_new = node is None
        if is_new:
            node = Node(id=node_id, state="healthy", state_changed_at=now)
            db.add(node)
        node.job_slots = report.job_slots
        node.memory_gb = report.memory_gb
        node.labels = report.labels
        node.last_seen_at = now
        # GPUs and events refer to the node, so it has to be written first.
        db.flush()

        if is_new:
            self._add_event(db, node_id, "node_joined", "info", report.source, now)
        self._update_gpus(db, node_id, report, now)
        self._store_faults(db, node_id, report)
        db.commit()
        return node

    def list_nodes(self, db: Session) -> List[NodeResponse]:
        online_after = datetime.utcnow() - timedelta(seconds=settings.FLEET_NODE_TIMEOUT_SECONDS)
        nodes = db.query(Node).options(selectinload(Node.gpus)).order_by(Node.id).all()
        return [
            NodeResponse(
                id=node.id,
                state=node.state,
                state_reason=node.state_reason,
                state_changed_at=node.state_changed_at,
                online=node.last_seen_at > online_after,
                job_slots=node.job_slots,
                memory_gb=node.memory_gb,
                labels=node.labels,
                last_seen_at=node.last_seen_at,
                gpus=node.gpus,
            )
            for node in nodes
        ]

    def list_events(self, db: Session, limit: int) -> List[FleetEvent]:
        return (
            db.query(FleetEvent)
            .order_by(FleetEvent.occurred_at.desc(), FleetEvent.id.desc())
            .limit(limit)
            .all()
        )

    def _update_gpus(self, db: Session, node_id: str, report: NodeReport, now: datetime) -> None:
        reported_ids = [gpu.id for gpu in report.gpus]
        known = {
            gpu.id: gpu
            for gpu in db.query(Gpu).filter(
                (Gpu.node_id == node_id) | Gpu.id.in_(reported_ids)
            )
        }
        for reported in report.gpus:
            gpu = known.pop(reported.id, None)
            if gpu is None:
                gpu = Gpu(id=reported.id, health="ok")
                db.add(gpu)
            elif gpu.health == "missing":
                gpu.health = "ok"
                self._add_event(
                    db, node_id, "gpu_returned", "info", report.source, now, reported.id
                )
            gpu.node_id = node_id
            gpu.index = reported.index
            gpu.model = reported.model
            gpu.memory_mb = reported.memory_mb
            gpu.last_metrics = reported.metrics

        # A GPU that drops off the bus disappears from the report instead of failing in it.
        for gpu in known.values():
            if gpu.health != "missing":
                gpu.health = "missing"
                gpu.last_metrics = {}
                self._add_event(
                    db, node_id, "gpu_missing", "warning", report.source, now, gpu.id
                )

    def _store_faults(self, db: Session, node_id: str, report: NodeReport) -> None:
        # A dict drops repeats inside this report; the query drops earlier ones.
        faults = {fault.dedupe_key: fault for fault in report.events}
        if not faults:
            return
        stored = {
            key
            for (key,) in db.query(FleetEvent.dedupe_key).filter(
                FleetEvent.node_id == node_id, FleetEvent.dedupe_key.in_(list(faults))
            )
        }
        for key, fault in faults.items():
            if key not in stored:
                db.add(
                    FleetEvent(
                        node_id=node_id,
                        gpu_id=fault.gpu_id,
                        kind=fault.kind,
                        code=fault.code,
                        severity=xid_severity(fault.code),
                        source=report.source,
                        occurred_at=fault.occurred_at,
                        details=fault.details,
                        dedupe_key=key,
                    )
                )

    @staticmethod
    def _add_event(
        db: Session,
        node_id: str,
        kind: str,
        severity: str,
        source: str,
        occurred_at: datetime,
        gpu_id: Optional[str] = None,
    ) -> None:
        db.add(
            FleetEvent(
                node_id=node_id,
                gpu_id=gpu_id,
                kind=kind,
                severity=severity,
                source=source,
                occurred_at=occurred_at,
                details={},
            )
        )


fleet_service = FleetService()
