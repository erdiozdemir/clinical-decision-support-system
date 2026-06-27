"""V3 Dashboard — multi-patient clinical overview."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from src.db.database import get_db
from src.db import crud

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/overview")
def dashboard_overview(db: Session = Depends(get_db)):
    """Aggregate stats for the clinical dashboard."""
    return crud.get_dashboard_stats(db)
