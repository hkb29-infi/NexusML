from fastapi import APIRouter, Depends, Header, HTTPException, status
from sqlalchemy.orm import Session
import uuid

from backend.database import get_db
from backend.schemas.metric import MetricCreate
from backend.services.metric_service import metric_service
from backend.api.deps import get_current_user
from backend.models.user import User
from backend.core.config import settings
from backend.services.job_service import job_service

router = APIRouter()

@router.post("/api/jobs/{job_id}/metrics", status_code=status.HTTP_201_CREATED)
def create_metric_for_job(
    job_id: uuid.UUID,
    metric_data: MetricCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    job = job_service.get_job(db, job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    metric = metric_service.create_metric(db, job_id, metric_data)
    return metric


@router.post(
    "/api/internal/jobs/{job_id}/metrics",
    status_code=status.HTTP_201_CREATED,
    include_in_schema=False,
)
def create_metric_from_worker(
    job_id: uuid.UUID,
    metric_data: MetricCreate,
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    if x_worker_token != settings.WORKER_TOKEN:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid worker token")
    if job_service.get_job(db, job_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return metric_service.create_metric(db, job_id, metric_data)
