import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")

# Fail fast if required settings are missing
_missing = [k for k in ("PGUSER", "PGPASSWORD", "PGDATABASE") if not os.getenv(k)]
if _missing:
    raise RuntimeError(f"Missing environment variables in .env: {_missing}")

# Read PostgreSQL settings
DATABASE_URL = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("PGUSER"),
    password=os.getenv("PGPASSWORD"),
    host=os.getenv("PGHOST", "localhost"),
    port=int(os.getenv("PGPORT", "5432")),
    database=os.getenv("PGDATABASE"),
)

# Create SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    connect_args={"options": "-csearch_path=churnshield"},
)


def test_connection():
    """Check PostgreSQL database connectivity."""
    with engine.connect() as connection:
        result = connection.execute(text("SELECT current_database(), current_schema()"))
        database, schema = result.fetchone()

    print("PostgreSQL connection successful!")
    print("Database:", database)
    print("Schema:", schema)


if __name__ == "__main__":
    test_connection()