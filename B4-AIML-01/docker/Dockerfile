# Stage 1: Build the React frontend 
FROM node:20-alpine AS frontend-build

WORKDIR /fe

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# Stage 2: API runtime 
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

# Native libraries required by OpenCV and ML inference.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch. The container does not require CUDA.
RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu \
    torchvision==0.20.1+cpu

# Production runtime dependencies.
# Keep critical inference-library versions aligned with validated models.
RUN python -m pip install \
    numpy==2.2.6 \
    pandas==2.3.3 \
    scikit-learn==1.7.2 \
    ultralytics==8.4.216 \
    catboost==1.2.10 \
    lightgbm==4.7.0 \
    dill \
    PyYAML \
    python-dotenv \
    ImageHash \
    Pillow \
    fastapi \
    "uvicorn[standard]" \
    pydantic \
    python-multipart \
    sqlalchemy \
    alembic \
    psycopg2-binary \
    prometheus-client \
    python-jose==3.5.0 \
    "passlib[bcrypt]==1.7.4" \
    bcrypt==4.0.1

# Application code and runtime assets.
COPY api/ ./api/
COPY src/ ./src/
COPY configs/ ./configs/
COPY models/ ./models/
COPY --from=frontend-build /fe/dist ./frontend/dist/
COPY migrations/ ./migrations/
COPY alembic.ini ./alembic.ini

# Runtime directories.
RUN mkdir -p storage/uploads logs

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
