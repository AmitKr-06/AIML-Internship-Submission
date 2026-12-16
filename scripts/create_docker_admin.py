"""Explicit one-time bootstrap for a Docker database administrator."""

import getpass
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from passlib.context import CryptContext
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=False)

from api.db.models import User

password_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)


def main():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        sys.exit("DATABASE_URL is not configured.")

    username = input("Admin username: ").strip()

    if not username or len(username) > 64:
        sys.exit("Username must contain 1-64 characters.")

    password = getpass.getpass("Enter admin password: ")
    confirmation = getpass.getpass("Confirm admin password: ")

    if password != confirmation:
        sys.exit("Passwords do not match.")

    if len(password) < 12:
        sys.exit("Password must contain at least 12 characters.")

    if len(password.encode("utf-8")) > 72:
        sys.exit("Password must not exceed 72 UTF-8 bytes.")

    engine = create_engine(database_url)

    try:
        with Session(engine) as db:
            existing = db.scalar(
                select(User).where(User.username == username)
            )

            if existing:
                sys.exit(
                    "That username already exists. No changes made."
                )

            user = User(
                user_id=uuid.uuid4().hex,
                username=username,
                password_hash=password_context.hash(password),
                role="admin",
                is_active=True,
            )

            db.add(user)
            db.commit()
            db.refresh(user)

            print("Docker database admin created successfully.")
            print("User ID:", user.user_id)
            print("Role:", user.role)
            print("Active:", user.is_active)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
