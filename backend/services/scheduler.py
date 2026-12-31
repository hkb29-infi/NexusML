import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from backend.models.fleet import LIVE_PLACEMENT_STATES, Gpu, GpuAllocation, Node, Placement
from backend.models.job import Job
from backend.services.fleet_service import ACCEPTING_STATES, fleet_service

logger = logging.getLogger(__name__)
# Any fixed number works, as long as nothing else in this database uses it.
SCHEDULER_LOCK_ID = 7_301_942


@dataclass
class Decision:
    """Where a queued job goes, or why it has to wait."""

    job_id: uuid.UUID
    node_id: Optional[str] = None
    gpu_ids: List[str] = field(default_factory=list)
    waiting_reason: Optional[str] = None


@dataclass
class NodeCapacity:
    """What a node has left. It shrinks as a pass places jobs."""

    node: Node
    free_gpus: List[Gpu]
    free_slots: int
    free_memory_gb: int

    def fits(self, job: Job) -> bool:
        return (
            self.free_slots > 0
            and len(self.free_gpus) >= job.gpu_count
            and self.free_memory_gb >= job.memory_gb
        )

    def take(self, job: Job) -> List[Gpu]:
        taken, self.free_gpus = (
            self.free_gpus[: job.gpu_count],
            self.free_gpus[job.gpu_count :],
        )
        self.free_slots -= 1
        self.free_memory_gb -= job.memory_gb
        return taken


class Scheduler:
    def __init__(self):
        self._logged: Dict[uuid.UUID, Decision] = {}

    def run_pass(self, db: Session, book: bool) -> List[Decision]:
        """Choose a node and GPUs for every queued job, all or nothing for each.

        Only stores the choices when book is true. Returns nothing when another
        scheduler is already running a pass.
        """
        try:
            # Held until the transaction ends, so two backends take turns.
            if not db.scalar(
                text("SELECT pg_try_advisory_xact_lock(:id)"), {"id": SCHEDULER_LOCK_ID}
            ):
                return []

            # The locks keep a node from being cordoned while jobs are put on it.
            # Everything else is read after them, so that it is up to date.
            nodes = db.query(Node).order_by(Node.id).populate_existing().with_for_update().all()
            if not nodes:
                return []
            capacities = self._free_capacity(db, nodes)
            largest_gpu_count = max(len(node.gpus) for node in nodes)
            largest_memory_gb = max(node.memory_gb for node in nodes)

            decisions = []
            for job in self._waiting_jobs(db):
                fitting = [capacity for capacity in capacities if capacity.fits(job)]
                if not fitting:
                    reason = self._waiting_reason(
                        job, capacities, largest_gpu_count, largest_memory_gb
                    )
                    decisions.append(Decision(job.id, waiting_reason=reason))
                    continue
                # The tightest fit keeps large blocks of GPUs free for large jobs.
                best = min(
                    fitting,
                    key=lambda capacity: (
                        capacity.node.state == "degraded",
                        len(capacity.free_gpus),
                        capacity.node.id,
                    ),
                )
                gpu_ids = [gpu.id for gpu in best.take(job)]
                decisions.append(Decision(job.id, best.node.id, gpu_ids))
                if book:
                    db.add(
                        Placement(
                            job_id=job.id,
                            node_id=best.node.id,
                            state="placed",
                            placed_at=datetime.utcnow(),
                            allocations=[GpuAllocation(gpu_id=gpu_id) for gpu_id in gpu_ids],
                        )
                    )
            if book:
                db.commit()
            return decisions
        finally:
            # Also gives the locks back when there was nothing to store.
            db.rollback()

    def log_choices(self, db: Session) -> None:
        """Log where queued jobs would go, once for each new answer."""
        decisions = {decision.job_id: decision for decision in self.run_pass(db, book=False)}
        for job_id, decision in decisions.items():
            if self._logged.get(job_id) == decision:
                continue
            if decision.node_id is None:
                logger.info("Job %s would wait: %s", job_id, decision.waiting_reason)
            else:
                logger.info(
                    "Job %s would go to %s with GPUs %s",
                    job_id,
                    decision.node_id,
                    ", ".join(decision.gpu_ids) or "none",
                )
        self._logged = decisions

    @staticmethod
    def _waiting_jobs(db: Session) -> List[Job]:
        placed = db.query(Placement.id).filter(
            Placement.job_id == Job.id, Placement.state.in_(LIVE_PLACEMENT_STATES)
        )
        return (
            db.query(Job)
            # Workers skip jobs without an owner, which old databases can still hold.
            .filter(Job.status == "queued", Job.user_id.is_not(None), ~placed.exists())
            .order_by(Job.priority.desc(), Job.created_at, Job.id)
            .populate_existing()
            # A job that is being claimed or cancelled is left for the next pass.
            .with_for_update(skip_locked=True)
            .all()
        )

    @staticmethod
    def _free_capacity(db: Session, nodes: List[Node]) -> List[NodeCapacity]:
        now = datetime.utcnow()
        held_gpu_ids = {
            gpu_id
            for (gpu_id,) in db.query(GpuAllocation.gpu_id).filter(
                GpuAllocation.released_at.is_(None)
            )
        }
        # A placement keeps its slot and memory until its container is gone.
        used = {
            node_id: (slots, memory_gb)
            for node_id, slots, memory_gb in db.query(
                Placement.node_id, func.count(), func.sum(Job.memory_gb)
            )
            .join(Job, Job.id == Placement.job_id)
            .filter(Placement.released_at.is_(None))
            .group_by(Placement.node_id)
        }
        capacities = []
        for node in nodes:
            if node.state not in ACCEPTING_STATES or not fleet_service.is_online(node, now):
                continue
            used_slots, used_memory_gb = used.get(node.id, (0, 0))
            capacities.append(
                NodeCapacity(
                    node=node,
                    free_gpus=[
                        gpu
                        for gpu in node.gpus
                        if gpu.health == "ok" and gpu.id not in held_gpu_ids
                    ],
                    free_slots=node.job_slots - used_slots,
                    free_memory_gb=node.memory_gb - used_memory_gb,
                )
            )
        return capacities

    @staticmethod
    def _waiting_reason(
        job: Job,
        capacities: List[NodeCapacity],
        largest_gpu_count: int,
        largest_memory_gb: int,
    ) -> str:
        gpus = "1 GPU" if job.gpu_count == 1 else f"{job.gpu_count} GPUs"
        if job.gpu_count > largest_gpu_count:
            return f"Needs {gpus}; the largest node has {largest_gpu_count}"
        if job.memory_gb > largest_memory_gb:
            return f"Needs {job.memory_gb} GB of memory; the largest node has {largest_memory_gb} GB"
        if not capacities:
            return "No node is taking jobs"
        most_free = max(len(capacity.free_gpus) for capacity in capacities)
        if job.gpu_count > most_free:
            return f"Needs {gpus}; the most free on one node is {most_free}"
        return "No node has a free job slot with enough GPUs and memory"


scheduler = Scheduler()
