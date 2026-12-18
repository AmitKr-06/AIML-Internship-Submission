import os, pytest
from datetime import datetime, timedelta, timezone


# Test-only signing secret. It is set when conftest is imported, which happens before
# test modules import api.main, so the app never sees a real secret (or none at all).
os.environ["JWT_SECRET_KEY"] = "test-only-jwt-secret-never-use-in-production-0123456789"

TEST_PASSWORD = "Test-Password-123!"

# key: (user_id, username, role, is_active)
TEST_USERS = {
    "admin": ("test-admin-0001", "test_admin", "admin", True),
    "adjuster": ("test-adjuster-0001", "test_adjuster", "adjuster", True),
    "reviewer": ("test-reviewer-0001", "test_reviewer", "adjuster", True),
    "viewer": ("test-viewer-0001", "test_viewer", "viewer", True),
    "inactive": ("test-inactive-0001", "test_inactive", "adjuster", False),
}


# Every test run uses its own in-memory database and upload folder, never the development files.
@pytest.fixture(scope="session", autouse=True)
def _test_storage(tmp_path_factory):
    os.environ["DATABASE_URL"] = "sqlite://"
    os.environ["UPLOAD_DIR"] = str(tmp_path_factory.mktemp("uploads"))
    yield


@pytest.fixture(scope="session")
def seed_users():
    """Return a function that creates the test users in the isolated SQLite database.

    It returns (user_ids, auth_headers), both keyed by test user name. The bearer tokens are
    issued with the real create_access_token, so they go through the real verification path.
    """

    def _seed(session_factory):
        from api.db.models import User
        from api.routes.auth import create_access_token, password_context

        password_hash = password_context.hash(TEST_PASSWORD)
        user_ids, headers = {}, {}

        with session_factory() as db:
            for user_id, username, role, active in TEST_USERS.values():
                if db.get(User, user_id) is None:
                    db.add(User(user_id=user_id, username=username, password_hash=password_hash,
                                role=role, is_active=active))
            db.commit()

            for key, (user_id, *_rest) in TEST_USERS.items():
                user = db.get(User, user_id)
                user_ids[key] = user.user_id
                headers[key] = {"Authorization": f"Bearer {create_access_token(user)}"}

        return user_ids, headers

    return _seed


@pytest.fixture(scope="session")
def make_token():
    """Return a function that builds a custom JWT (expired, wrong secret, unknown user...)."""
    from jose import jwt
    from api.deps import JWT_ALGORITHM

    def _make(user_id, role="adjuster", expires_in=timedelta(minutes=5), secret=None):
        now = datetime.now(timezone.utc)
        payload = {"sub": user_id, "role": role, "iat": now, "exp": now + expires_in}
        return jwt.encode(payload, secret or os.environ["JWT_SECRET_KEY"], algorithm=JWT_ALGORITHM)

    return _make