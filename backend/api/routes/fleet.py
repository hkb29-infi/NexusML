from typing import List

from fastapi import APIRouter, Depends, Header, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from backend.api.deps import get_current_user
from backend.core.config import settings
from backend.database import get_db
from backend.models.user import User
from backend.schemas.fleet import (
    FleetEventResponse,
    NodeReport,
    NodeReportResponse,
    NodeResponse,
)
from backend.services.fleet_service import fleet_service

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
    return NodeReportResponse(node_id=node.id, state=node.state)
