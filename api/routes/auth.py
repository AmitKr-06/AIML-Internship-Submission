
"""Authentication endpoints: login and JWT access-token issuance."""

import os
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from jose import jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db.models import User
from api.deps import JWT_ALGORITHM, get_db
from api.schemas import LoginIn, TokenOut


router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])

password_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
)

ACCESS_TOKEN_MINUTES = 30


def _get_jwt_secret() -> str:
    """Require a sufficiently strong signing secret."""
    secret = os.getenv("JWT_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured correctly",
        )
    return secret


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a password without accepting bcrypt truncation."""
    if len(plain_password.encode("utf-8")) > 72:
        return False

    try:
        return password_context.verify(plain_password, password_hash)
    except (ValueError, TypeError):
        return False


def create_access_token(user: User) -> str:
    """Create a signed JWT identifying the authenticated user."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=ACCESS_TOKEN_MINUTES)

    payload = {
        "sub": user.user_id,
        "role": user.role,
        "iat": now,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        _get_jwt_secret(),
        algorithm=JWT_ALGORITHM,
    )


@router.post("/login", response_model=TokenOut)
def login(
    body: LoginIn,
    db: Session = Depends(get_db),
):
    """Authenticate a user and return a short-lived bearer token."""
    username = body.username.strip()

    user = db.scalar(
        select(User).where(User.username == username)
    )

    if (
        user is None
        or not user.is_active
        or not verify_password(body.password, user.password_hash)
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()

    token = create_access_token(user)

    return TokenOut(
        access_token=token,
        expires_in=ACCESS_TOKEN_MINUTES * 60,
    )
