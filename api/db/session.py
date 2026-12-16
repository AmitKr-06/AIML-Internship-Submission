"""
Database connection management.

Development and tests:
    SQLite, with automatic table creation.

Production:
    PostgreSQL, with schema managed exclusively by Alembic.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from api.db.models import Base

DEFAULT_URL = "sqlite:///insureclaim_dev.db"

# Load project-root .env without overriding explicitly supplied environment variables.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def make_engine(url: Optional[str] = None):
    """Create the database engine using an explicit URL or DATABASE_URL."""

    if url is None:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        url = os.environ.get("DATABASE_URL", DEFAULT_URL)

    options = {}

    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}

        if url in ("sqlite://", "sqlite:///:memory:"):
            options["poolclass"] = StaticPool

    return create_engine(url, **options)


def init_db(engine) -> None:
    """
    Initialize SQLite tables for development and tests.

    PostgreSQL schema changes must be applied through Alembic.
    """

    if engine.dialect.name == "sqlite":
        Base.metadata.create_all(engine)
        return

    if engine.dialect.name == "postgresql":
        if not inspect(engine).has_table("alembic_version"):
            raise RuntimeError(
                "PostgreSQL schema is not initialized. "
                "Run 'alembic upgrade head' before starting the API."
            )
        return

    raise RuntimeError(
        f"Unsupported database dialect: {engine.dialect.name}"
    )


def make_session_factory(engine):
    """Create one database session per request."""

    return sessionmaker(bind=engine, expire_on_commit=False)
