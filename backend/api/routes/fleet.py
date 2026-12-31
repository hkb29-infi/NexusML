from typing import List

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.core.config import settings
from backend.database import get_db
from backend.models.user import User
from backend.schemas.fleet import (
    FleetEventResponse,
    FleetSettingsResponse,
    NodeReport,
    NodeReportResponse,
    NodeResponse,
    NodeStateResponse,
)
from backend.services.fleet_service import FleetActionError, fleet_service

router = APIRouter()


@router.get("/nodes", response_model=List[NodeResponse])
def list_nodes(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List every node with its GPUs."""
    return fleet_service.list_nodes(db)


@router.get("/events", response_model=List[FleetEventResponse])
def list_events(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """List recent faults and fleet changes, newest first."""
    return fleet_service.list_events(db, limit)


@router.get("/settings", response_model=FleetSettingsResponse)
def get_settings(current_user: User = Depends(get_current_user)):
    return FleetSettingsResponse(actions_enabled=settings.FLEET_ACTIONS_ENABLED)


def change_node(action, db: Session, *ids: str) -> NodeStateResponse:
    if not settings.FLEET_ACTIONS_ENABLED:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Fleet actions are turned off on this server",
        )
    try:
        node = action(db, *ids)
    except FleetActionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    if node is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    return NodeStateResponse(node_id=node.id, state=node.state, state_reason=node.state_reason)


@router.post("/nodes/{node_id}/cordon", response_model=NodeStateResponse)
def cordon_node(
    node_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Stop new jobs on a node."""
    return change_node(fleet_service.cordon, db, node_id)


@router.post("/nodes/{node_id}/return", response_model=NodeStateResponse)
def return_node(
    node_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Return a cordoned or quarantined node to service."""
    return change_node(fleet_service.return_to_service, db, node_id)


@router.delete("/nodes/{node_id}/gpus/{gpu_id}", response_model=NodeStateResponse)
def remove_gpu(
    node_id: str,
    gpu_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Forget a missing GPU, for example after it was replaced."""
    return change_node(fleet_service.remove_gpu, db, node_id, gpu_id)


@router.post(
    "/internal/nodes/{node_id}/report",
    response_model=NodeReportResponse,
    include_in_schema=False,
)
def report_node(
    report: NodeReport,
    node_id: str = Path(min_length=1, max_length=64),
    x_worker_token: str = Header(default=""),
    db: Session = Depends(get_db),
):
    if x_worker_token != settings.WORKER_TOKEN:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid worker token")
    node = fleet_service.record_report(db, node_id, report)
    return NodeReportResponse(
        node_id=node.id,
        state=node.state,
        ended_placements=fleet_service.ended_placements(db, report.placements or []),
    )
