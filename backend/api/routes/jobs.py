from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from typing import List
import tempfile
import uuid
import zipfile
from pathlib import Path

from backend.database import get_db
from backend.schemas.job import (
    JobCreate,
    JobResponse,
    WorkerJobClaim,
    WorkerJobResponse,
    WorkerJobUpdate,
)
from backend.services.job_service import job_service
from backend.api.deps import get_current_user
from backend.models.user import User
from backend.models.job import Job
from backend.core.config import settings

router = APIRouter()
JOB_ARTIFACTS_ROOT = Path("/data/jobs")
ARTIFACT_DIRECTORIES = ("checkpoints", "output")

@router.post("/", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
def create_job(
    job_data: JobCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Submit a new training job.
    
    Example request body:
    {
        "name": "ResNet50 Training",
        "config": {
            "model": "resnet50",
            "dataset": "cifar10",
            "epochs": 100,
            "batch_size": 256,
            "learning_rate": 0.1,
            "optimizer": "sgd"
        },
        "gpu_count": 1,
        "memory_gb": 16
    }
    """
    # Create job in database
    job = job_service.create_job(db, job_data, current_user.id)
    
    try:
        if not job_service.enqueue_job(db, job.id):
            raise RuntimeError("Job was not queued")
    except Exception as exc:
        job.status = "failed"
        job.error_message = "Unable to enqueue job; Redis is unavailable"
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to enqueue job",
        ) from exc
    
    return job

@router.get("/", response_model=List[JobResponse])
def list_jobs(
    skip: int = 0,
    limit: int = 100,
    status: str = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """List all jobs for the current user."""
    jobs = job_service.get_user_jobs(
        db, 
        user_id=current_user.id,
        skip=skip,
        limit=limit,
        status_filter=status
    )
    return jobs

@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get details of a specific job."""
    job = job_service.get_job(db, job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")
    
    return job

@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def cancel_job(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Cancel a running or queued job."""
    job = job_service.get_job(db, job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")
    
    if job.status in ["completed", "failed", "cancelled"]:
        raise HTTPException(status_code=400, detail="Job already finished")
    
    job_service.cancel_job(db, job_id)
    return None

@router.get("/{job_id}/metrics")
def get_job_metrics(
    job_id: uuid.UUID,
    metric_name: str = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get training metrics for a job."""
    job = job_service.get_job(db, job_id)
    
    if not job or job.user_id != current_user.id:
        raise HTTPException(status_code=404, detail="Job not found")
    
    metrics = job_service.get_job_metrics(db, job_id, metric_name)
    return {"job_id": str(job_id), "metrics": metrics}


@router.get("/{job_id}/artifacts")
def download_job_artifacts(
    job_id: uuid.UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Download a job's available checkpoints and final model as a ZIP archive."""
    job = job_service.get_job(db, job_id)
    if job is None or job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if job.status in {"queued", "running"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Artifacts are available after the training job finishes",
        )

    job_dir = JOB_ARTIFACTS_ROOT / str(job_id)
    archive_file = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    has_artifacts = False
    try:
        with zipfile.ZipFile(archive_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for directory_name in ARTIFACT_DIRECTORIES:
                artifact_dir = job_dir / directory_name
                if artifact_dir.is_symlink() or not artifact_dir.is_dir():
                    continue
                for file_path in sorted(artifact_dir.rglob("*")):
                    if file_path.is_file() and not file_path.is_symlink():
                        archive.write(file_path, file_path.relative_to(job_dir))
                        has_artifacts = True
    except OSError as exc:
        archive_file.close()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Unable to package job artifacts",
        ) from exc

    if not has_artifacts:
        archive_file.close()
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No checkpoints or final model are available for this job",
        )

    archive_file.seek(0)

    def stream_archive():
        try:
            while chunk := archive_file.read(64 * 1024):
                yield chunk
        finally:
            archive_file.close()

    return StreamingResponse(
        stream_archive(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="nexusml-job-{job_id}-artifacts.zip"'
        },
    )


def require_worker_token(token: str) -> None:
    if token != settings.WORKER_TOKEN:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid worker token")


@router.get("/internal/queued", response_model=List[WorkerJobResponse], include_in_schema=False)
def get_queued_jobs_for_worker(
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    require_worker_token(x_worker_token)
    return (
        db.query(Job)
        .filter(Job.status == "queued", Job.user_id.is_not(None))
        .order_by(Job.priority.desc(), Job.created_at.asc())
        .all()
    )


@router.get("/internal/running", response_model=List[WorkerJobResponse], include_in_schema=False)
def get_running_jobs_for_worker(
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    require_worker_token(x_worker_token)
    return (
        db.query(Job)
        .filter(Job.status == "running", Job.user_id.is_not(None))
        .all()
    )


@router.get("/internal/{job_id}", response_model=WorkerJobResponse, include_in_schema=False)
def get_job_for_worker(
    job_id: uuid.UUID,
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    require_worker_token(x_worker_token)
    job = job_service.get_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return job


@router.post("/internal/{job_id}/claim", response_model=WorkerJobResponse, include_in_schema=False)
def claim_job_for_worker(
    job_id: uuid.UUID,
    claim: WorkerJobClaim,
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    require_worker_token(x_worker_token)
    job = job_service.claim_job(db, job_id, claim)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is not available to this worker",
        )
    return job


@router.patch("/internal/{job_id}", response_model=WorkerJobResponse, include_in_schema=False)
def update_job_for_worker(
    job_id: uuid.UUID,
    update_data: WorkerJobUpdate,
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    require_worker_token(x_worker_token)
    job = job_service.update_job(db, job_id, update_data)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job status or owner changed before the worker update could be applied",
        )
    return job
