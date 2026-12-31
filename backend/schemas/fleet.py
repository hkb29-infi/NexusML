from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class GpuReport(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    index: int = Field(ge=0)
    model: str = Field(min_length=1, max_length=100)
    memory_mb: int = Field(ge=0)
    metrics: Dict[str, float] = Field(default_factory=dict)


class FaultReport(BaseModel):
    """A fault seen by an agent. The API decides how serious it is."""

    kind: Literal["xid"]
    code: str = Field(min_length=1, max_length=40)
    gpu_id: Optional[str] = Field(default=None, max_length=64)
    occurred_at: datetime
    dedupe_key: str = Field(min_length=1, max_length=128)
    details: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("occurred_at")
    @classmethod
    def store_as_naive_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value
        return value.astimezone(timezone.utc).replace(tzinfo=None)


class NodeReport(BaseModel):
    source: Literal["simulated", "dcgm"]
    job_slots: int = Field(ge=1)
    memory_gb: int = Field(ge=1)
    labels: Dict[str, str] = Field(default_factory=dict)
    gpus: List[GpuReport] = Field(default_factory=list)
    events: List[FaultReport] = Field(default_factory=list)
    # Placements that have a container on the node, or None if the agent cannot tell.
    placements: Optional[List[int]] = None

    @model_validator(mode="after")
    def gpu_ids_are_unique(self) -> "NodeReport":
        if len({gpu.id for gpu in self.gpus}) != len(self.gpus):
            raise ValueError("GPU IDs must be unique within a report")
        return self


class NodeReportResponse(BaseModel):
    node_id: str
    state: str
    # Reported placements that are over, so their containers must go.
    ended_placements: List[int]


class FleetSettingsResponse(BaseModel):
    actions_enabled: bool


class NodeStateResponse(BaseModel):
    node_id: str
    state: str
    state_reason: Optional[str] = None


class GpuResponse(BaseModel):
    id: str
    index: int
    model: str
    memory_mb: int
    health: str
    last_metrics: Dict[str, float]

    class Config:
        from_attributes = True


class NodeResponse(BaseModel):
    id: str
    state: str
    state_reason: Optional[str] = None
    state_changed_at: datetime
    online: bool
    job_slots: int
    memory_gb: int
    labels: Dict[str, str]
    last_seen_at: datetime
    gpus: List[GpuResponse]


class FleetEventResponse(BaseModel):
    id: int
    node_id: str
    gpu_id: Optional[str] = None
    kind: str
    code: Optional[str] = None
    severity: str
    source: str
    occurred_at: datetime
    details: Dict[str, Any]

    class Config:
        from_attributes = True
