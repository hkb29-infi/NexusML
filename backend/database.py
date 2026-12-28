from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker
from backend.core.config import settings

engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def migrate_fleet_columns():
    """Upgrade a fleet table made by an earlier version; create_all() adds new ones."""
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE IF EXISTS nodes "
                "ADD COLUMN IF NOT EXISTS clean_since TIMESTAMP"
            )
        )


def migrate_job_retry_columns():
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE jobs "
                "ADD COLUMN IF NOT EXISTS retry_count INTEGER NOT NULL DEFAULT 0"
            )
        )
        connection.execute(
            text(
                "ALTER TABLE jobs "
                "ADD COLUMN IF NOT EXISTS max_retries INTEGER NOT NULL DEFAULT 3"
            )
        )


def migrate_job_ownership_columns():
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE jobs "
                "ADD COLUMN IF NOT EXISTS attempt_id INTEGER NOT NULL DEFAULT 0"
            )
        )
        connection.execute(
            text("ALTER TABLE jobs ADD COLUMN IF NOT EXISTS worker_id VARCHAR(255)")
        )
