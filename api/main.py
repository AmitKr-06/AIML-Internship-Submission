
"""
FastAPI service for the advisory assessment.

  GET  /api/v1/health   service and model health (public)
  GET  /api/v1/models   model identifiers and thresholds (any authenticated user)
  GET  /metrics         Prometheus metrics
  POST /api/v1/assess   stateless image assessment (admin or adjuster)

Claims, assessments and decisions are handled by api/routes.

Startup loads the models once and opens the database. If the contract
or any model hash is wrong, or the JWT secret is missing or too short,
the service refuses to start.

Every response is advisory only. A bad image sent to /assess is a normal
200 result with outcome invalid_image_request_new_upload. Model/server
failures return HTTP 500.

Run with ONE worker because each worker loads its own copy of every model.

Environment:
    DATABASE_URL
    UPLOAD_DIR
    JWT_SECRET_KEY   (at least 32 bytes)
"""

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from starlette.exceptions import HTTPException as StarletteHTTPException
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from api.db.session import init_db, make_engine, make_session_factory
from api.deps import get_current_user, require_role, run_pipeline
from api.routes import assessments, claims, decisions, auth, users
from src.config import get_config
from src.logger import get_logger
from src.pipeline import ClaimPipeline
from src.schemas.assessment import AssessmentResponse, ErrorResponse

logger = get_logger(__name__)

# Prometheus metrics.
HTTP_REQUESTS = Counter(
    "insureclaim_http_requests",
    "Total number of HTTP requests handled by InsureClaim Vision.",
    ["method", "endpoint", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "insureclaim_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["method", "endpoint"],
)


def _record_http_metrics(
    method: str,
    endpoint: str,
    status_code: int,
    duration_seconds: float,
) -> None:
    """Record one completed HTTP request."""
    HTTP_REQUESTS.labels(
        method=method,
        endpoint=endpoint,
        status_code=str(status_code),
    ).inc()

    HTTP_REQUEST_DURATION.labels(
        method=method,
        endpoint=endpoint,
    ).observe(duration_seconds)


def _validate_auth_config() -> None:
    """Fail fast when the JWT signing secret is missing or too short.

    The secret itself is never logged or included in the error message.
    """
    secret = os.environ.get("JWT_SECRET_KEY", "")

    if len(secret.encode("utf-8")) < 32:
        raise RuntimeError(
            "JWT_SECRET_KEY is missing or shorter than 32 bytes; "
            "refusing to start"
        )


# Startup: verify the auth configuration, load and verify every model once,
# then initialize the database.
@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_auth_config()

    app.state.pipeline = ClaimPipeline()
    app.state.lock = Lock()
    app.state.max_bytes = get_config().policy.max_bytes

    engine = make_engine()
    init_db(engine)

    app.state.session_factory = make_session_factory(engine)
    app.state.upload_dir = Path(
        os.environ.get("UPLOAD_DIR", "storage/uploads")
    )
    app.state.upload_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Models loaded, database ready, service ready")

    yield

    engine.dispose()


app = FastAPI(
    title="InsureClaim Vision",
    version="1.0.0",
    lifespan=lifespan,
)

# API routes.
app.include_router(claims.router)
app.include_router(assessments.router)
app.include_router(decisions.router)
app.include_router(auth.router)
app.include_router(users.router)

# Serve the built React app at /ui/. Unknown non-asset paths fall back to
# index.html so a browser refresh on /ui/claims/<id> still works.
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"


class SPAStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404 and not path.startswith("assets/"):
                return await super().get_response("index.html", scope)
            raise


if FRONTEND_DIR.is_dir():
    app.mount(
        "/ui",
        SPAStaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="ui",
    )
else:
    # Not fatal: API tests and API-only runs work without a frontend build.
    logger.warning(
        "Frontend build not found at %s; run 'npm run build' in frontend/",
        FRONTEND_DIR,
    )


# Request ID, structured request logging and Prometheus instrumentation.
@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request.state.request_id = (
        request.headers.get("X-Request-ID")
        or uuid.uuid4().hex[:12]
    )[:64]

    started = time.perf_counter()
    method = request.method
    is_metrics_request = request.url.path == "/metrics"

    try:
        response = await call_next(request)
        status_code = response.status_code

        response.headers["X-Request-ID"] = request.state.request_id

        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        if not is_metrics_request:
            duration = time.perf_counter() - started
            _record_http_metrics(
                method,
                endpoint,
                status_code,
                duration,
            )

            logger.info(
                "request_id=%s %s %s -> %s in %.0f ms",
                request.state.request_id,
                method,
                request.url.path,
                status_code,
                duration * 1000,
            )

        return response

    except Exception:
        duration = time.perf_counter() - started

        if not is_metrics_request:
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")

            _record_http_metrics(
                method,
                endpoint,
                500,
                duration,
            )

        logger.exception(
            "request_id=%s unhandled request failure: %s %s",
            request.state.request_id,
            method,
            request.url.path,
        )
        raise


# Prometheus scrape endpoint.
@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


# Read the upload in 1 MB pieces and stop when it exceeds the limit.
async def _read_limited(file: UploadFile, max_bytes: int) -> bytes:
    data = bytearray()

    while chunk := await file.read(1024 * 1024):
        data.extend(chunk)

        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File is larger than {max_bytes // 2**20} MB",
            )

    return bytes(data)


@app.get("/api/v1/health")
def health(request: Request):
    return {
        "status": "ok",
        "models_loaded": request.app.state.pipeline is not None,
    }


@app.get(
    "/api/v1/models",
    dependencies=[Depends(get_current_user)],
)
def models(request: Request):
    pipeline = request.app.state.pipeline

    return {
        "model_versions": pipeline.versions,
        "device": str(pipeline.device),
        "contract_created": get_config().created,
    }


@app.post(
    "/api/v1/assess",
    response_model=AssessmentResponse,
    responses={
        401: {"description": "Missing or invalid token"},
        403: {"description": "Role not permitted"},
        413: {"description": "Upload too large"},
        500: {"model": ErrorResponse},
    },
    dependencies=[Depends(require_role("admin", "adjuster"))],
)
async def assess(
    request: Request,
    file: UploadFile = File(...),
):
    data = await _read_limited(
        file,
        request.app.state.max_bytes,
    )

    out = await run_in_threadpool(
        run_pipeline,
        request.app,
        data,
    )

    out["image"] = Path(
        file.filename or "upload"
    ).name[:100]

    if out["status"] == "error":
        logger.error(
            "request_id=%s assessment failed: %s",
            request.state.request_id,
            out["message"],
        )

        return JSONResponse(
            status_code=500,
            content=ErrorResponse.model_validate(
                out
            ).model_dump(by_alias=True),
        )

    logger.info(
        "request_id=%s outcome=%s",
        request.state.request_id,
        out["gate"]["outcome"],
    )

    return AssessmentResponse.model_validate(out)