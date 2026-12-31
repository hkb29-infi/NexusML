<div align="center">
  <h1>NexusML</h1>
  <p><strong>A local-first MLOps workspace for queuing, running, and monitoring PyTorch training jobs.</strong></p>
  <p>FastAPI · PostgreSQL · Redis · Docker Compose · React · TypeScript · PyTorch</p>
</div>

<p align="center">
  <img src="docs/screenshots/nexusml-dashboard.png" alt="NexusML training workspace with job configuration and execution queue" width="100%">
</p>

NexusML brings job submission, isolated training, live metrics, and model artifact export into one dashboard. The current project is a **local Docker Compose prototype** that runs one worker by default and can run several on the same Docker host; it is not a cloud-hosted service.

## What you can do

- Create an account and manage your own training jobs.
- Configure a ResNet-18 or ResNet-50 run on CIFAR-10, with optimizer, learning rate, batch size, priority, GPU count, and memory limit.
- Queue jobs in Redis by priority, with FIFO ordering for jobs at the same priority.
- Run each job in its own Docker container and cancel queued or running work from the dashboard.
- Detect workers that stop heartbeating and automatically retry stale jobs up to their configured retry limit.
- Follow train and epoch loss/accuracy metrics in the dashboard, including charts and metric history.
- Download a job's available checkpoints and final model as a ZIP archive.
- See the health of simulated GPU nodes in the **Fleet** tab.

<p align="center">
  <img src="docs/screenshots/nexusml-telemetry.png" alt="NexusML telemetry panel with training metrics, loss and accuracy charts, and artifact download" width="100%">
</p>

## How it works

```mermaid
flowchart LR
    Browser["React / TypeScript dashboard"]
    API["FastAPI REST API"]
    DB[("PostgreSQL")]
    Queue[("Redis queue + heartbeat keys")]
    Worker["One or more workers"]
    Training["Isolated PyTorch container"]
    Volume[("training_data named volume")]

    Browser <-->|"Bearer-authenticated API"| API
    API --> DB
    API --> Queue
    Queue -->|"BZPOPMIN: priority, then FIFO"| Worker
    Worker -->|"heartbeat:<job_id>:<attempt_id>"| Queue
    API -->|"15-second stale-job scan"| Queue
    Worker <-->|"job lifecycle"| API
    Worker -->|"Docker socket"| Training
    Training -->|"status and metrics"| API
    Training <--> Volume
    API -->|"read-only artifact ZIP"| Volume
```

The dashboard refreshes job and metric data every five seconds. Each worker blocks on Redis `BZPOPMIN`, processes one job at a time, and starts a separate training container for each job. While a container runs, the worker refreshes `heartbeat:<job_id>:<attempt_id>` every 10 seconds with a 30-second expiration. The API checks running jobs every 15 seconds; if a heartbeat has expired, it records the failure and requeues the job while retries remain. A retry first removes any container left by the previous attempt, even if it is still running, and then continues from the newest checkpoint. Training saves one after every epoch, and also when its container is stopped politely, as `docker stop` does. By default, a job may be retried three times after its initial attempt.

### Running several workers

```bash
docker compose up --build --scale worker=2
```

A worker must claim a job through the API before running it. Each claim records the worker in `worker_id` and increases the job's `attempt_id`, and only the latest attempt can report a result. Another worker can take over a running job only after its owner's heartbeat has expired; a worker that restarts in the same container resumes its own job at once. A worker that was only frozen notices that it has lost the job and lets go.

When a worker disappears, an idle worker checks every five seconds and normally adopts the training container, so no progress is lost. If the API's stale-job scan gets there first, or every worker is busy, the job is retried from its last checkpoint instead.

All workers must share the same Docker host and `training_data` volume, and each needs its own hostname, which Compose provides. Workers do not coordinate GPU or memory use, so leave enough of both for every job that can run at once.

Checkpoints and final model files are kept in the shared `training_data` volume; the API mounts that volume read-only when assembling downloads.

## Run locally

### Requirements

- Docker Engine with Docker Compose.
- Linux containers enabled when using Docker Desktop.
- For GPU training, a Docker/NVIDIA setup that supports GPU device requests. Use a GPU count of `0` for CPU training.

### Start the stack

From the repository root:

```powershell
docker compose up --build
```

The first build downloads the service and PyTorch images. CIFAR-10 is downloaded when the first training job starts.

| Service | URL |
| --- | --- |
| Dashboard | <http://localhost:3000> |
| API health | <http://localhost:8000/health> |
| Interactive API docs | <http://localhost:8000/docs> |

Create an account in the dashboard, configure a run, and choose **Queue training job**. Select a job in the queue to monitor its status and metrics. Use **Cancel** for queued or running work. Once a job has finished, use **Download artifacts** if it produced files.

Stop the services with:

```powershell
docker compose down
```

The named data volumes are retained when the stack is stopped, so job data and database state are available the next time you start it.

### Simulated GPU fleet

Add three simulated nodes with four GPUs each, then open the **Fleet** tab:

```powershell
docker compose --profile fleet up --build
```

A small agent on each node reports its GPUs to the API every 10 seconds. A node that has not reported for 30 seconds shows as offline; try it with `docker compose stop agent-node-2`. Jobs do not run on these nodes yet, and the GPU readings are made up.

The API already works out where each queued job would go and logs its choice, but workers still take jobs from the shared queue. See the choices with `docker compose logs backend`.

A node's state follows its faults:

- **Degraded:** a warning, such as a missing GPU. The node recovers by itself after 10 minutes of reports without problems. Time spent offline does not count.
- **Cordoned:** a critical fault, such as Xid 79 (GPU fell off the bus), or an operator's choice. It stays cordoned until someone returns it to service.

Set `FLEET_ACTIONS_ENABLED=true` to show the **Cordon** and **Return to service** buttons. If a GPU was replaced, press **Remove** on the missing one first, or its node stays out of service. There is no admin role yet, so this gives them to every signed-in user.

<details>
  <summary>Sign-in screen</summary>
  <p align="center">
    <img src="docs/screenshots/nexusml-login.png" alt="NexusML sign-in screen in the current graphite and gold theme" width="80%">
  </p>
</details>

## Training options

| Setting | Supported values |
| --- | --- |
| Model | `resnet18`, `resnet50` |
| Dataset | `cifar10` |
| Optimizer | `adam`, `sgd` |
| Epochs | `1`-`1000` |
| Batch size | `1`-`1024` |
| Learning rate | Greater than `0`, up to `1` |
| Priority | `0`-`10`; higher values run first, FIFO within a priority |
| GPU count | `0`-`8` |
| Memory limit | `1`-`128` GB |
| Maximum retries | `0` or more; defaults to `3` retries after the first attempt |

Heartbeat and reconciliation timings can be overridden through the environment variables consumed by Compose:

| Variable | Default | Used by |
| --- | --- | --- |
| `JOB_HEARTBEAT_INTERVAL_SECONDS` | `10` | Worker heartbeat refresh |
| `JOB_HEARTBEAT_TTL_SECONDS` | `30` | Worker heartbeat expiration and API startup grace period |
| `JOB_RECONCILIATION_INTERVAL_SECONDS` | `15` | API stale-job scan |
| `AGENT_REPORT_INTERVAL_SECONDS` | `10` | Node agent reports |
| `AGENT_REMOVES_CONTAINERS` | `false` | Node agents remove training containers whose run on the node is over; has no effect until jobs run on these nodes |
| `FLEET_NODE_TIMEOUT_SECONDS` | `30` | Silence before a node shows as offline |
| `SCHEDULER_INTERVAL_SECONDS` | `2` | How often the API works out where jobs would go |
| `FLEET_ACTIONS_ENABLED` | `false` | Buttons that change a node's state |

Keep the heartbeat TTL greater than the refresh interval, and the node timeout greater than the report interval.

## Job artifacts

The `training_data` Docker volume stores job workspaces under `jobs/<job-id>/`. A completed run can contain:

```text
jobs/<job-id>/
├── checkpoints/
│   ├── checkpoint_epoch_<n>.pt
│   └── checkpoint_stopped.pt      Only if stopped partway through an epoch
└── output/
    └── final_model.pt
```

The **Download artifacts** action returns a ZIP containing the available `checkpoints/` and `output/` files. PyTorch `.pt` files are binary data, not documents to open in a text editor. `final_model.pt` contains the model state dictionary; each checkpoint also contains the epoch, optimizer state, loss, and what a retry needs to continue. For example, inspect a final model file with PyTorch:

```python
import torch

state_dict = torch.load(
    "output/final_model.pt",
    map_location="cpu",
    weights_only=True,
)
print(list(state_dict))
```

Load the state dictionary into the same model architecture to use it for inference. Keep model files from trusted sources and use `weights_only=True` when loading state dictionaries.

## API overview

User endpoints require a bearer token obtained from the login endpoint. Worker-only endpoints use the configured `WORKER_TOKEN` and are excluded from the public OpenAPI schema.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/api/auth/register` | Create an account |
| `POST` | `/api/auth/token` | Exchange `username` and `password` for a token |
| `POST` | `/api/jobs/` | Submit a training job |
| `GET` | `/api/jobs/` | List the signed-in user's jobs |
| `GET` | `/api/jobs/{job_id}` | Get job details |
| `DELETE` | `/api/jobs/{job_id}` | Cancel a queued or running job |
| `GET` | `/api/jobs/{job_id}/metrics` | Get metrics grouped by metric name; steps repeated by a retry replace the old ones |
| `GET` | `/api/jobs/{job_id}/artifacts` | Download available job artifacts as a ZIP |
| `GET` | `/api/fleet/nodes` | List every node with its GPUs |
| `GET` | `/api/fleet/events` | List recent faults and fleet changes |
| `GET` | `/api/fleet/settings` | Whether fleet actions are turned on |
| `POST` | `/api/fleet/nodes/{node_id}/cordon` | Stop new jobs on a node |
| `POST` | `/api/fleet/nodes/{node_id}/return` | Return a node to service |
| `DELETE` | `/api/fleet/nodes/{node_id}/gpus/{gpu_id}` | Forget a missing GPU |

## Tests

```powershell
pip install -r backend/requirements.txt docker pytest
pytest
```

The scheduler tests need a PostgreSQL database and are skipped without one. Set `TEST_DATABASE_URL` to run them; they work in a temporary schema and leave the rest of the database alone. The training script tests are skipped unless `torch` and `torchvision` are installed.

## Project layout

```text
backend/                   FastAPI routes, persistence, queue services, and tests
frontend/                  React + TypeScript dashboard
worker/executor/           Redis consumer and Docker job orchestration
worker/agent/              Node agent that reports GPU health and removes leftover containers
worker/templates/          PyTorch training script template
docker/                    Service Dockerfiles
docs/screenshots/          README UI screenshots
docker-compose.yml         Local development stack and named volumes
```

## Local development and security

Compose includes development defaults for `POSTGRES_PASSWORD`, `SECRET_KEY`, and `WORKER_TOKEN`. **Do not use those defaults in a shared or production environment.** Set unique values in your environment or a local `.env` file before starting the stack, and do not commit secrets.

The worker receives access to the Docker socket so it can create and manage per-job containers. This grants substantial control over the Docker host, so run this prototype only in an environment you trust. The current Compose configuration is intended for local development, not direct internet exposure.
