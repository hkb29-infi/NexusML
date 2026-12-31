from datetime import datetime, timedelta
from typing import List, Optional

from sqlalchemy.orm import Session, selectinload

from backend.core.config import settings
from backend.models.fleet import LIVE_PLACEMENT_STATES, FleetEvent, Gpu, Node, Placement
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

ACCEPTING_STATES = {"healthy", "degraded"}
DEGRADED_RECOVERY = timedelta(minutes=10)
# How long reports must stay clean before an operator can return a node.
RETURN_CLEAN_PERIOD = timedelta(minutes=1)


class FleetActionError(Exception):
    """The node cannot do what was asked in its current condition."""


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
        node = self._lock_node(db, node_id)
        is_new = node is None
        if is_new:
            node = Node(id=node_id, state="healthy", state_changed_at=now)
            db.add(node)
        elif not self.is_online(node, now):
            # Nobody knows what happened while the node was silent.
            node.clean_since = now
        node.job_slots = report.job_slots
        node.memory_gb = report.memory_gb
        node.labels = report.labels
        node.last_seen_at = now
        # GPUs and events refer to the node, so it has to be written first.
        db.flush()

        if is_new:
            self._add_event(db, node_id, "node_joined", "info", report.source, now)
        self._update_gpus(db, node, report, now)
        # The fault rules look GPUs up, so new ones have to be written first.
        db.flush()
        self._store_faults(db, node, report, now)
        self._recover_if_clean(db, node, now)
        db.commit()
        return node

    def cordon(self, db: Session, node_id: str) -> Optional[Node]:
        """Stop new jobs on a node and leave running ones alone."""
        node = self._lock_node(db, node_id)
        if node is None:
            return None
        if node.state not in ACCEPTING_STATES:
            raise FleetActionError(f"{node_id} is already {node.state}")
        self._set_state(
            db, node, "cordoned", "Cordoned by an operator", "operator", datetime.utcnow()
        )
        db.commit()
        return node

    def return_to_service(self, db: Session, node_id: str) -> Optional[Node]:
        """Let a node take jobs again, once its reports have been clean for a while."""
        node = self._lock_node(db, node_id)
        if node is None:
            return None
        now = datetime.utcnow()
        if node.state not in {"cordoned", "quarantined"}:
            raise FleetActionError(f"{node_id} is {node.state}, so there is nothing to return")
        if not self.is_online(node, now):
            raise FleetActionError(f"{node_id} is offline")
        if self._has_missing_gpu(db, node_id):
            raise FleetActionError(f"{node_id} still has a missing GPU")
        if node.clean_since and node.last_seen_at - node.clean_since < RETURN_CLEAN_PERIOD:
            raise FleetActionError(
                f"{node_id} has not reported without problems for a minute yet. Try again shortly."
            )
        self._set_state(db, node, "healthy", None, "operator", now)
        self._clear_gpu_health(db, node_id)
        db.commit()
        return node

    def remove_gpu(self, db: Session, node_id: str, gpu_id: str) -> Optional[Node]:
        """Forget a missing GPU, for example after it was replaced by one with a new ID."""
        node = self._lock_node(db, node_id)
        gpu = db.query(Gpu).filter(Gpu.id == gpu_id, Gpu.node_id == node_id).first()
        if node is None or gpu is None:
            return None
        if gpu.health != "missing":
            raise FleetActionError(f"GPU {gpu.index} on {node_id} is not missing")
        self._add_event(
            db, node_id, "gpu_removed", "info", "operator", datetime.utcnow(), gpu_id
        )
        db.delete(gpu)
        db.commit()
        return node

    def ended_placements(self, db: Session, placement_ids: List[int]) -> List[int]:
        """Which of these placements are over, so that no container should be left.

        Attempt numbers do not matter here: when another worker takes over a job,
        the number rises but the placement and its container stay the same.
        """
        live = {
            placement_id
            for (placement_id,) in db.query(Placement.id).filter(
                Placement.id.in_(placement_ids), Placement.state.in_(LIVE_PLACEMENT_STATES)
            )
        }
        return [placement_id for placement_id in placement_ids if placement_id not in live]

    def list_nodes(self, db: Session) -> List[NodeResponse]:
        now = datetime.utcnow()
        nodes = db.query(Node).options(selectinload(Node.gpus)).order_by(Node.id).all()
        return [
            NodeResponse(
                id=node.id,
                state=node.state,
                state_reason=node.state_reason,
                state_changed_at=node.state_changed_at,
                online=self.is_online(node, now),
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

    @staticmethod
    def _lock_node(db: Session, node_id: str) -> Optional[Node]:
        return (
            db.query(Node)
            .filter(Node.id == node_id)
            .populate_existing()
            .with_for_update()
            .first()
        )

    @staticmethod
    def is_online(node: Node, now: datetime) -> bool:
        return now - node.last_seen_at < timedelta(seconds=settings.FLEET_NODE_TIMEOUT_SECONDS)

    @staticmethod
    def _has_missing_gpu(db: Session, node_id: str) -> bool:
        return (
            db.query(Gpu.id).filter(Gpu.node_id == node_id, Gpu.health == "missing").first()
            is not None
        )

    @staticmethod
    def _clear_gpu_health(db: Session, node_id: str) -> None:
        for gpu in db.query(Gpu).filter(Gpu.node_id == node_id, Gpu.health != "missing"):
            gpu.health = "ok"

    def _set_state(
        self,
        db: Session,
        node: Node,
        state: str,
        reason: Optional[str],
        source: str,
        now: datetime,
    ) -> None:
        details = {"from": node.state, "to": state, "reason": reason}
        node.state = state
        node.state_reason = reason
        node.state_changed_at = now
        self._add_event(db, node.id, "state_changed", "info", source, now, details=details)

    def _apply_problem(
        self, db: Session, node: Node, severity: str, reason: str, source: str, now: datetime
    ) -> None:
        """Move a node to the state that a new fault calls for."""
        node.clean_since = now
        if severity == "critical" and node.state in ACCEPTING_STATES:
            self._set_state(db, node, "cordoned", reason, source, now)
        elif severity == "critical":
            # Already out of service, but the fault matters more than why it was.
            node.state_reason = reason
        elif node.state == "healthy":
            self._set_state(db, node, "degraded", reason, source, now)

    def _recover_if_clean(self, db: Session, node: Node, now: datetime) -> None:
        if node.state != "degraded" or now - node.clean_since < DEGRADED_RECOVERY:
            return
        self._set_state(db, node, "healthy", None, "api", now)
        self._clear_gpu_health(db, node.id)

    def _update_gpus(self, db: Session, node: Node, report: NodeReport, now: datetime) -> None:
        node_id = node.id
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
                # Not trusted again until the node recovers or an operator returns it.
                gpu.health = "warning"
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
            # Applied on every report, so a node cannot recover while a GPU is missing.
            self._apply_problem(
                db, node, "warning", f"GPU {gpu.index} is missing", report.source, now
            )

    def _store_faults(self, db: Session, node: Node, report: NodeReport, now: datetime) -> None:
        node_id = node.id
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
            if key in stored:
                continue
            severity = xid_severity(fault.code)
            db.add(
                FleetEvent(
                    node_id=node_id,
                    gpu_id=fault.gpu_id,
                    kind=fault.kind,
                    code=fault.code,
                    severity=severity,
                    source=report.source,
                    occurred_at=fault.occurred_at,
                    details=fault.details,
                    dedupe_key=key,
                )
            )
            if severity == "info":
                continue
            gpu = (
                db.query(Gpu).filter(Gpu.id == fault.gpu_id, Gpu.node_id == node_id).first()
                if fault.gpu_id
                else None
            )
            reason = f"Xid {fault.code}"
            if gpu is not None:
                reason += f" on GPU {gpu.index}"
                if severity == "critical" and gpu.health != "missing":
                    gpu.health = "failed"
                elif gpu.health == "ok":
                    gpu.health = "warning"
            self._apply_problem(db, node, severity, reason, report.source, now)

    @staticmethod
    def _add_event(
        db: Session,
        node_id: str,
        kind: str,
        severity: str,
        source: str,
        occurred_at: datetime,
        gpu_id: Optional[str] = None,
        details: Optional[dict] = None,
    ) -> None:
        db.add(
            FleetEvent(
                node_id=node_id,
                gpu_id=gpu_id,
                kind=kind,
                severity=severity,
                source=source,
                occurred_at=occurred_at,
                details=details or {},
            )
        )


fleet_service = FleetService()
