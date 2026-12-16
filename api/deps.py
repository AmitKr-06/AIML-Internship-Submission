
"""Shared API dependencies: database sessions, authentication, authorization and inference."""

import os
from pathlib import Path
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.db.models import User


# Login endpoint used by the OAuth2 bearer-token documentation.
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")

JWT_ALGORITHM = "HS256"


def get_db(request: Request):
    """One database session per request."""
    with request.app.state.session_factory() as db:
        yield db


def _jwt_secret() -> str:
    """Load the signing secret without providing an insecure fallback."""
    secret = os.getenv("JWT_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured correctly",
        )
    return secret


def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Verify the bearer token and load the active database user."""
    try:
        payload = jwt.decode(
            token,
            _jwt_secret(),
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        user_id = payload.get("sub")
        if not isinstance(user_id, str) or not user_id:
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
    except HTTPException:
        raise
    except JWTError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user = db.scalar(select(User).where(User.user_id == user_id))

    if user is None or not user.is_active:
        raise HTTPException(
            status_code=401,
            detail="User is unavailable or inactive",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def require_role(*allowed_roles: str) -> Callable:
    """Create a dependency that permits only the specified roles."""

    def role_dependency(
        user: User = Depends(get_current_user),
    ) -> User:
        if user.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail="You do not have permission to perform this action",
            )
        return user

    return role_dependency


def get_actor(
    user: User = Depends(require_role("admin", "adjuster")),
) -> str:
    """
    Compatibility dependency for existing write routes.
    The actor is now the authenticated database user, never a request header.
    """
    return user.user_id


def run_pipeline(app: FastAPI, data: bytes) -> dict:
    """Run inference with the shared model pipeline protected by its lock."""
    with app.state.lock:
        return app.state.pipeline.assess(data)


def read_limited(file: UploadFile, max_bytes: int) -> bytes:
    """Read an upload in chunks and stop once its size exceeds the limit."""
    data = bytearray()

    while chunk := file.file.read(1024 * 1024):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File is larger than {max_bytes // 2**20} MB",
            )

    return bytes(data)


def stored_image_path(app: FastAPI, storage_path: str) -> Path:
    """Resolve a stored image path without allowing traversal outside uploads."""
    root = Path(app.state.upload_dir).resolve()
    path = (root / storage_path).resolve()

    if root not in path.parents:
        raise HTTPException(status_code=404, detail="Image file not found")

    return path
