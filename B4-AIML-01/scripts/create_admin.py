"""Secure one-time bootstrap for the first InsureClaim administrator."""

import getpass
import os
import sys
from pathlib import Path

# Make the project root importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from sqlalchemy import select
from passlib.context import CryptContext

load_dotenv(PROJECT_ROOT / ".env", override=False)

from api.db.models import User
from api.db.session import make_engine, make_session_factory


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
        sys.exit("Username must contain 1–64 characters.")

    password = getpass.getpass("Admin password: ")
    confirmation = getpass.getpass("Confirm admin password: ")

    if password != confirmation:
        sys.exit("Passwords do not match.")

    if len(password.encode("utf-8")) > 72:
        sys.exit("Password must not exceed 72 UTF-8 bytes.")

    if len(password) < 12:
        sys.exit("Use a password of at least 12 characters.")

    engine = make_engine(database_url)
    SessionLocal = make_session_factory(engine)

    try:
        with SessionLocal() as db:
            existing = db.scalar(
                select(User).where(User.username == username)
            )

            if existing:
                sys.exit("That username already exists.")

            admin = User(
                username=username,
                password_hash=password_context.hash(password),
                role="admin",
                is_active=True,
            )

            db.add(admin)
            db.commit()
            db.refresh(admin)

            print("Admin account created successfully.")
            print("User ID:", admin.user_id)
            print("Role:", admin.role)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
