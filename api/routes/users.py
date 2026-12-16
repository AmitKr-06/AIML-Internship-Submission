"""
User management (admin only):
  POST /api/v1/users                      create an adjuster or viewer account
  GET  /api/v1/users                      list accounts (never includes password hashes)
  POST /api/v1/users/{id}/activate        re-enable an account
  POST /api/v1/users/{id}/deactivate      disable an account

There is no public registration. Every endpoint requires an authenticated admin, and the admin role
is always read from the database, never from the JWT claim. Admin accounts are not created here.
Usernames are stored in lower case. Passwords and hashes are never returned, logged or written to the audit log.
"""
import re
from typing import List, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from api.db.models import AuditLog, User
from api.deps import get_db, require_role
from api.routes.auth import password_context
from api.schemas import UserOut

router = APIRouter(prefix="/api/v1/users", tags=["users"])

USERNAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]{2,63}$")
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_BYTES = 72                                   # bcrypt ignores everything after 72 bytes


class UserCreate(BaseModel):
    username: str
    password: str
    role: Literal["adjuster", "viewer"]

    @field_validator("username")
    @classmethod
    def _valid_username(cls, value: str) -> str:
        value = value.strip().lower()
        if not USERNAME_PATTERN.match(value):
            raise ValueError(
                "Username must be 3 to 64 characters: letters, digits, '.', '_' or '-', starting with a letter or digit"
            )
        return value


def _check_password(password: str) -> None:
    # Checked here, not in the schema, so a rejected password is never echoed back in a 422 body.
    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(status_code=422, detail=f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise HTTPException(status_code=422, detail=f"Password must be at most {MAX_PASSWORD_BYTES} bytes")


@router.post("", response_model=UserOut, status_code=201)
def create_user(
    body: UserCreate,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    _check_password(body.password)

    if db.scalar(select(User.user_id).where(func.lower(User.username) == body.username)) is not None:
        raise HTTPException(status_code=409, detail="A user with this username already exists")

    user = User(
        username=body.username,
        password_hash=password_context.hash(body.password),
        role=body.role,
        is_active=True,
    )
    db.add(user)

    try:
        db.flush()                                        # assigns user_id before the audit row is written
        db.add(AuditLog(
            actor=admin.user_id,
            action="user_created",
            entity_type="user",
            entity_id=user.user_id,
            details={"username": user.username, "role": user.role},
        ))
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="A user with this username already exists")

    return user


@router.get("", response_model=List[UserOut])
def list_users(
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
    limit: int = 100,
    offset: int = 0,
):
    return db.scalars(
        select(User)
        .order_by(User.created_at, User.user_id)
        .limit(min(max(limit, 1), 500))
        .offset(max(offset, 0))
    ).all()


def _set_active(db: Session, admin: User, user_id: str, active: bool) -> User:
    user = db.get(User, user_id)

    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    if not active and user.user_id == admin.user_id:
        raise HTTPException(status_code=400, detail="You cannot deactivate your own account")

    if user.is_active != active:
        user.is_active = active
        db.add(AuditLog(
            actor=admin.user_id,
            action="user_activated" if active else "user_deactivated",
            entity_type="user",
            entity_id=user.user_id,
            details={"username": user.username},
        ))
        db.commit()

    return user


@router.post("/{user_id}/activate", response_model=UserOut)
def activate_user(
    user_id: str,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    return _set_active(db, admin, user_id, True)


@router.post("/{user_id}/deactivate", response_model=UserOut)
def deactivate_user(
    user_id: str,
    db: Session = Depends(get_db),
    admin: User = Depends(require_role("admin")),
):
    return _set_active(db, admin, user_id, False)