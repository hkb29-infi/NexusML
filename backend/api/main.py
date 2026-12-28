import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from backend.database import (
    SessionLocal,
    engine,
    migrate_fleet_columns,
    migrate_job_ownership_columns,
    migrate_job_retry_columns,
)
from backend.models import Base
from backend.api.routes import jobs, auth, experiments, fleet, metrics
from backend.core.config import settings
from backend.services.job_service import job_service
from backend.services.scheduler import scheduler

# Without this, only warnings and errors from this code would be shown.
logging.basicConfig(level=logging.INFO)

migrate_fleet_columns()
Base.metadata.create_all(bind=engine)
migrate_job_retry_columns()
migrate_job_ownership_columns()

logger = logging.getLogger(__name__)


def _reconcile_stale_jobs():
    with SessionLocal() as db:
        return job_service.reconcile_stale_jobs(db)


def _log_scheduler_choices():
    with SessionLocal() as db:
        scheduler.log_choices(db)


async def _run_every(seconds: int, task, name: str):
    while True:
        await asyncio.sleep(seconds)
        try:
            await asyncio.to_thread(task)
        except Exception:
            logger.exception("%s failed", name)


@asynccontextmanager
async def lifespan(app: FastAPI):
    loops = [
        asyncio.create_task(
            _run_every(
                settings.JOB_RECONCILIATION_INTERVAL_SECONDS,
                _reconcile_stale_jobs,
                "Stale job reconciliation",
            )
        ),
        asyncio.create_task(
            _run_every(
                settings.SCHEDULER_INTERVAL_SECONDS, _log_scheduler_choices, "Scheduler pass"
            )
        ),
    ]
    try:
        yield
    finally:
        for loop in loops:
            loop.cancel()
        await asyncio.gather(*loops, return_exceptions=True)


app = FastAPI(
    title="NexusML API",
    description="Distributed ML Training Platform",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(jobs.router, prefix="/api/jobs", tags=["jobs"])
app.include_router(experiments.router, prefix="/api/experiments", tags=["experiments"])
app.include_router(metrics.router, tags=["metrics"])
app.include_router(fleet.router, prefix="/api/fleet", tags=["fleet"])

@app.get("/")
def read_root():
    return {"message": "NexusML API", "version": "0.1.0"}

@app.get("/health")
def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api.main:app", host="0.0.0.0", port=8000, reload=True)
