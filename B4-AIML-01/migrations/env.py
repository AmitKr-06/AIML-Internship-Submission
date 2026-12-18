
"""
Alembic migration environment for InsureClaim-Vision.

Uses DATABASE_URL when configured.
Falls back to the same SQLite database used by the application.
"""

import os
from logging.config import fileConfig

from alembic import context
from dotenv import load_dotenv
from sqlalchemy import create_engine, pool

from api.db.models import Base

# Load environment variables from project-root .env.
load_dotenv()

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Importing Base from api.db.models registers all eight project tables.
target_metadata = Base.metadata

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///insureclaim_dev.db",
)


def run_migrations_offline() -> None:
    """Run migrations without creating a database connection."""

    context.configure(
        url=DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations using a live database connection."""

    connectable = create_engine(
        DATABASE_URL,
        poolclass=pool.NullPool,
        connect_args=(
            {"check_same_thread": False}
            if DATABASE_URL.startswith("sqlite")
            else {}
        ),
    )

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                compare_type=True,
            )

            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
