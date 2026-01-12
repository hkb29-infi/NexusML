# NexusML

NexusML is a local, Docker Compose-based MLOps prototype for submitting and monitoring PyTorch training jobs.

## Stack and capabilities

- FastAPI REST API with account registration, bearer-token login, job management, and metrics endpoints.
- PostgreSQL persistence through SQLAlchemy ORM for users, jobs, metrics, and artifact metadata.
- Redis sorted-set queue ordered by descending priority and FIFO within a priority value.
- Worker service that runs each training run in a separate, memory-limited Docker container.
- Named Docker volume for job workspaces, checkpoints, and trained model outputs.
- React/TypeScript dashboard for account access, job submission/cancellation, live status, and metric history.
- PyTorch training template supporting ResNet-18/ResNet-50 on CIFAR-10 with Adam or SGD.

## Requirements

- Docker Engine with Docker Compose.
- Docker Desktop users need Linux containers enabled. The worker uses the Docker socket to launch isolated training containers.
- GPU jobs additionally require a Docker/NVIDIA setup that supports GPU device requests. Set GPU count to `0` for CPU training.

## Run locally

```powershell
docker compose up --build
```

The default Compose values are for local development only. For deployments, provide unique values for `POSTGRES_PASSWORD`, `SECRET_KEY`, and `WORKER_TOKEN` in the environment before starting Compose. `DATABASE_URL` can also be overridden if using a different PostgreSQL connection.

Open:

- Dashboard: <http://localhost:3000>
- API docs: <http://localhost:8000/docs>
- API health: <http://localhost:8000/health>

Create an account in the dashboard, then submit a run. The worker consumes jobs in priority order, creates a training container, and records status and metrics through authenticated internal API endpoints. Checkpoints and final model files remain in the `training_data` Docker volume, organized under `jobs/<job-id>/`.

To list the local volume:

```powershell
docker volume ls
```

## Job configuration

The API currently accepts these training settings:

- Models: `resnet18`, `resnet50`
- Dataset: `cifar10`
- Optimizers: `adam`, `sgd`
- Priority: `0`–`10` (higher values are dequeued first)
- GPU count: `0`–`8`
- Memory: `1`–`128` GB

## Main API endpoints

- `POST /api/auth/register` — create an account.
- `POST /api/auth/token` — exchange form fields `username` and `password` for a bearer token.
- `POST /api/jobs/` and `GET /api/jobs/` — submit and list the signed-in user's jobs.
- `DELETE /api/jobs/{job_id}` — cancel a queued or running job.
- `GET /api/jobs/{job_id}/metrics` — retrieve metrics grouped by metric name.

Worker-only endpoints require the configured `WORKER_TOKEN` and are excluded from the public OpenAPI schema.
