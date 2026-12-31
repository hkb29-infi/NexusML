import logging
import time
import redis
from sqlalchemy.orm import Session
from typing import List, Optional
import uuid
from datetime import datetime, timedelta

from backend.core.config import settings
from backend.models.job import Job
from backend.schemas.job import JobCreate, WorkerJobClaim, WorkerJobUpdate


logger = logging.getLogger(__name__)
STALE_JOB_ERROR = "failed mid-execution: worker heartbeat expired"


def heartbeat_key(job_id: uuid.UUID, attempt_id: int) -> str:
    """Each attempt has its own key, so an old worker cannot keep a new one alive."""
    return f"heartbeat:{job_id}:{attempt_id}"


class JobService:
    def __init__(self):
        self.redis_client = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    
    def create_job(self, db: Session, job_data: JobCreate, user_id: uuid.UUID) -> Job:
        """Create a new job in database."""
        job = Job(
            user_id=user_id,
            name=job_data.name,
            config=job_data.config.model_dump(),
            status="queued",
            priority=job_data.priority,
            gpu_count=job_data.gpu_count,
            memory_gb=job_data.memory_gb,
            max_retries=job_data.max_retries,
        )
        db.add(job)
        db.commit()
        db.refresh(job)
        return job
    
    def enqueue_job(self, db: Session, job_id: uuid.UUID) -> bool:
        """Add job to Redis queue for execution."""
        job = self.get_job(db, job_id)
        if job is None or job.status != "queued":
            return False

        # The timestamp preserves FIFO ordering within each priority band.
        score = (10 - job.priority) * 10_000_000_000 + time.time()
        self.redis_client.zadd("job_queue", {str(job_id): score})
        return True

    def dequeue_job(self):
        """Block until the highest-priority job is available."""
        job_id = self.redis_client.bzpopmin("job_queue", timeout=5)
        if job_id:
            return job_id[1]
        return None

    def reconcile_stale_jobs(self, db: Session) -> int:
        """Fail running jobs without heartbeats and requeue those with retries left."""
        now = datetime.utcnow()
        running_job_ids = [
            job.id
            for job in db.query(Job)
            .filter(Job.status == "running")
            .all()
        ]
        stale_count = 0

        for job_id in running_job_ids:
            job = (
                db.query(Job)
                .filter(Job.id == job_id, Job.status == "running")
                .with_for_update()
                .first()
            )
            if job is None:
                continue

            try:
                if self.redis_client.exists(heartbeat_key(job.id, job.attempt_id)):
                    continue
            except redis.RedisError:
                logger.exception("Unable to check heartbeat for job %s", job.id)
                continue

            if job.started_at and job.started_at > now - timedelta(
                seconds=settings.JOB_HEARTBEAT_TTL_SECONDS
            ):
                continue

            job.error_message = STALE_JOB_ERROR
            stale_count += 1
            logger.warning("Job %s %s", job.id, STALE_JOB_ERROR)

            if job.retry_count >= job.max_retries:
                job.status = "failed"
                job.completed_at = now
                db.commit()
                continue

            job.retry_count += 1
            self.requeue_job(db, job)

        return stale_count

    def requeue_job(self, db: Session, job: Job) -> None:
        """Put a locked job back in the queue, along with the caller's changes to it.

        Everything is saved in one commit, so a crash cannot leave the job half
        requeued. Workers add queued jobs that are missing from Redis.
        """
        job_id = job.id
        job.status = "queued"
        job.started_at = None
        job.completed_at = None
        db.commit()

        try:
            if not self.enqueue_job(db, job_id):
                logger.error("Could not requeue job %s; it is no longer queued", job_id)
        except redis.RedisError:
            db.rollback()
            logger.exception(
                "Could not add job %s to Redis; a worker will add it from PostgreSQL", job_id
            )
    
    def get_job(self, db: Session, job_id: uuid.UUID) -> Optional[Job]:
        """Get job by ID."""
        return db.query(Job).filter(Job.id == job_id).first()

    def lock_job(self, db: Session, job_id: uuid.UUID) -> Optional[Job]:
        """Get the current row and hold its lock until the transaction ends."""
        return (
            db.query(Job)
            .filter(Job.id == job_id)
            .populate_existing()
            .with_for_update()
            .first()
        )
    
    def get_user_jobs(
        self,
        db: Session,
        user_id: uuid.UUID,
        skip: int = 0,
        limit: int = 100,
        status_filter: Optional[str] = None
    ) -> List[Job]:
        """Get all jobs for a user."""
        query = db.query(Job).filter(Job.user_id == user_id)
        
        if status_filter:
            query = query.filter(Job.status == status_filter)
        
        return query.order_by(Job.created_at.desc()).offset(skip).limit(limit).all()
    
    def claim_job(
        self,
        db: Session,
        job_id: uuid.UUID,
        claim: WorkerJobClaim,
    ) -> Optional[Job]:
        """Make a worker the only owner of a job, or return None if it cannot be.

        The row lock serializes competing claims with each other and with
        reconcile_stale_jobs.
        """
        job = self.lock_job(db, job_id)
        if job is None:
            return None

        if claim.takeover:
            if job.status != "running":
                return None
            # A worker that asks for its own job has restarted. Any other worker
            # must wait until the owner's heartbeat has expired.
            if job.worker_id != claim.worker_id and self.redis_client.exists(
                heartbeat_key(job.id, job.attempt_id)
            ):
                return None
        else:
            if job.status != "queued":
                return None
            job.status = "running"
            job.started_at = datetime.utcnow()
            job.error_message = None

        job.attempt_id += 1
        job.worker_id = claim.worker_id
        # Written before the commit, so the job is never running without one.
        self.redis_client.set(
            heartbeat_key(job.id, job.attempt_id),
            "alive",
            ex=settings.JOB_HEARTBEAT_TTL_SECONDS,
        )
        db.commit()
        db.refresh(job)
        return job

    def update_job(
        self,
        db: Session,
        job_id: uuid.UUID,
        update_data: WorkerJobUpdate,
    ) -> Optional[Job]:
        """Record how an attempt ended, if that attempt still owns the job."""
        job = self.lock_job(db, job_id)
        if job is None or job.attempt_id != update_data.attempt_id:
            return None
        target_status = update_data.status
        if job.status == "cancelled":
            return job if target_status == "cancelled" else None
        if job.status in {"completed", "failed"}:
            return job if target_status == job.status else None
        if job.status != "running":
            return None

        update_dict = update_data.model_dump(exclude_unset=True)
        for key, value in update_dict.items():
            setattr(job, key, value)
        
        db.commit()
        db.refresh(job)
        return job
    
    def cancel_job(self, db: Session, job_id: uuid.UUID) -> bool:
        """Cancel a job."""
        job = self.get_job(db, job_id)
        if not job:
            return False
        
        if job.status == "queued":
            self.redis_client.zrem("job_queue", str(job_id))
        self.redis_client.set(f"cancel_job:{job_id}", "1", ex=3600)
        
        job.status = "cancelled"
        db.commit()
        return True
    
    def get_job_metrics(
        self,
        db: Session,
        job_id: uuid.UUID,
        metric_name: Optional[str] = None
    ) -> dict:
        """Get metrics for a job, as one line per metric with rising steps.

        A retry logs again the steps that it repeats. Its points replace the old
        ones from there on, whether it started over or continued partway.
        """
        from backend.models.job import Metric
        
        query = db.query(Metric).filter(Metric.job_id == job_id)
        
        if metric_name:
            query = query.filter(Metric.metric_name == metric_name)
        
        metrics = query.order_by(Metric.timestamp, Metric.id).all()
        
        # Group by metric name
        result = {}
        for metric in metrics:
            if metric.metric_name not in result:
                result[metric.metric_name] = []
            
            points = result[metric.metric_name]
            while points and points[-1]["step"] >= metric.step:
                points.pop()
            points.append({
                "step": metric.step,
                "value": metric.metric_value,
                "timestamp": metric.timestamp.isoformat()
            })
        
        return result

job_service = JobService()
