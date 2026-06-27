"""
Database engine and session factory.
"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from .models import Base

# Falls back to SQLite for local dev without PostgreSQL
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./clinical.db"   # local fallback — easy to swap to PostgreSQL
)

# SQLite fix for check_same_thread
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def create_tables() -> None:
    """Create all tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
    _migrate_sqlite_columns()


def _migrate_sqlite_columns() -> None:
    """Add V2 columns to existing SQLite tables (idempotent)."""
    if not DATABASE_URL.startswith("sqlite"):
        return
    from sqlalchemy import inspect, text

    insp = inspect(engine)
    alters = {
        "predictions": [
            ("version_id", "INTEGER"),
            ("risk_score", "FLOAT"),
            ("risk_level", "VARCHAR(16)"),
        ],
        "reports": [("version_id", "INTEGER")],
        "pathway_scores": [("version_id", "INTEGER")],
        "drug_recommendations": [("version_id", "INTEGER")],
        "qc_results": [("version_id", "INTEGER")],
        "clinical_interpretations": [("version_id", "INTEGER")],
    }
    with engine.connect() as conn:
        for table, cols in alters.items():
            if table not in insp.get_table_names():
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for col_name, col_type in cols:
                if col_name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_type}"))
        conn.commit()


def get_db():
    """FastAPI dependency — yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
