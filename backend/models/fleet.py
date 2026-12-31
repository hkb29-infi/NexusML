from datetime import datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from backend.database import Base


class Node(Base):
    __tablename__ = "nodes"

    id = Column(String(64), primary_key=True)
    state = Column(String(20), nullable=False, default="healthy", server_default="healthy")
    state_reason = Column(Text, nullable=True)
    state_changed_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    # How many jobs the node may run at once: one per worker process.
    job_slots = Column(Integer, nullable=False)
    memory_gb = Column(Integer, nullable=False)
    labels = Column(JSON, nullable=False, default=dict)
    # Whether a node is offline is worked out from this, not stored as a state,
    # so a node that comes back keeps the state it had.
    last_seen_at = Column(DateTime, nullable=False)
    # Start of the current run of reports without problems, by the API's clock.
    # A new problem or a silent spell restarts it. Empty if there was never either.
    clean_since = Column(DateTime, nullable=True)

    gpus = relationship("Gpu", back_populates="node", order_by="Gpu.index")


class Gpu(Base):
    __tablename__ = "gpus"

    id = Column(String(64), primary_key=True)
    node_id = Column(String(64), ForeignKey("nodes.id"), nullable=False, index=True)
    index = Column(Integer, nullable=False)
    model = Column(String(100), nullable=False)
    memory_mb = Column(Integer, nullable=False)
    health = Column(String(20), nullable=False, default="ok", server_default="ok")
    last_metrics = Column(JSON, nullable=False, default=dict)

    node = relationship("Node", back_populates="gpus")


class FleetEvent(Base):
    __tablename__ = "fleet_events"
    # Agents resend a report they are not sure arrived, so each event is stored once.
    __table_args__ = (UniqueConstraint("node_id", "dedupe_key"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    node_id = Column(String(64), ForeignKey("nodes.id"), nullable=False)
    gpu_id = Column(String(64), nullable=True)
    kind = Column(String(40), nullable=False)
    code = Column(String(40), nullable=True)
    severity = Column(String(20), nullable=False)
    source = Column(String(20), nullable=False)
    occurred_at = Column(DateTime, nullable=False, index=True)
    details = Column(JSON, nullable=False, default=dict)
    dedupe_key = Column(String(128), nullable=True)


# In these states a job is meant to run. A placement that is "releasing" is over,
# but holds its GPUs until its container is gone.
LIVE_PLACEMENT_STATES = ("placed", "running")


class Placement(Base):
    """One run of a job on a node. Rows are kept as history."""

    __tablename__ = "placements"
    __table_args__ = (
        Index(
            "one_live_placement_per_job",
            "job_id",
            unique=True,
            postgresql_where=text("state IN ('placed', 'running')"),
        ),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id"), nullable=False)
    node_id = Column(String(64), ForeignKey("nodes.id"), nullable=False, index=True)
    # The job's latest claim. A takeover raises it while the container keeps running.
    attempt_id = Column(Integer, nullable=True)
    # placed, running, releasing, released
    state = Column(String(20), nullable=False)
    placed_at = Column(DateTime, nullable=False)
    claimed_at = Column(DateTime, nullable=True)
    released_at = Column(DateTime, nullable=True)
    release_reason = Column(Text, nullable=True)

    allocations = relationship("GpuAllocation")


class GpuAllocation(Base):
    __tablename__ = "gpu_allocations"
    # The database refuses to book a GPU twice, even if the scheduler has a bug.
    __table_args__ = (
        Index(
            "one_live_allocation_per_gpu",
            "gpu_id",
            unique=True,
            postgresql_where=text("released_at IS NULL"),
        ),
    )

    placement_id = Column(Integer, ForeignKey("placements.id"), primary_key=True)
    # Not a foreign key, so that the history outlives a GPU that was replaced.
    gpu_id = Column(String(64), primary_key=True)
    released_at = Column(DateTime, nullable=True)
