from pydantic import BaseModel, Field
from typing import Literal, Optional, Dict, Any
from datetime import datetime
import uuid


class JobConfig(BaseModel):
    model: Literal["resnet18", "resnet50"]
    dataset: Literal["cifar10"]
    epochs: int = Field(ge=1, le=1000)
    batch_size: int = Field(ge=1, le=1024)
    learning_rate: float = Field(gt=0, le=1)
    optimizer: Literal["adam", "sgd"] = "adam"


class JobCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    config: JobConfig
    gpu_count: int = Field(default=0, ge=0, le=8)
    memory_gb: int = Field(default=8, ge=1, le=128)
    priority: int = Field(default=0, ge=0, le=10)
    max_retries: int = Field(default=3, ge=0)


class WorkerJobUpdate(BaseModel):
    status: Literal["running", "completed", "failed", "cancelled"]
    error_message: Optional[str] = None
    output_path: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class JobResponse(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    name: str
    status: str
    priority: int
    retry_count: int
    max_retries: int
    config: Dict[str, Any]
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    output_path: Optional[str] = None
    gpu_count: int
    memory_gb: int
    
    class Config:
        from_attributes = True
