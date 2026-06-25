# =============================================================================
# Epigraph — Multi-Stage Dockerfile
#
# Stage 1 (builder): Compiles Python wheels including C-extensions for
#   rapidfuzz and other packages with native dependencies.
#
# Stage 2 (runtime): Minimal production image. Copies only compiled
#   site-packages and application code. No build toolchain in production.
#
# Both the FastAPI gateway (uvicorn) and the Celery worker are served from
# this same image. The command is overridden per-service in docker-compose.yml.
# =============================================================================


# =============================================================================
# Stage 1: Dependency Builder
# =============================================================================
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build dependencies required for native Python extensions.
# rapidfuzz compiles C++ extensions; neo4j driver requires libssl.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libssl-dev \
    libffi-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency manifest first to maximise Docker layer cache reuse.
# Reinstalling wheels only triggers when requirements.txt actually changes.
COPY requirements.txt .

# Compile and install all wheels into an isolated user-local directory.
# --user writes to /root/.local which is copied cleanly into the runtime stage.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --user -r requirements.txt


# =============================================================================
# Stage 2: Production Runtime
# =============================================================================
FROM python:3.11-slim AS runtime

# Metadata labels
LABEL org.opencontainers.image.title="Epigraph"
LABEL org.opencontainers.image.description="Semantic knowledge graph infrastructure for wildlife behavioral data"
LABEL org.opencontainers.image.source="https://github.com/your-org/Epigraph"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app

# Install only the minimal runtime system libraries needed at execution time.
# libssl is required by the neo4j Bolt driver for TLS connections.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libssl3 \
    libffi8 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy compiled Python packages from the builder stage.
COPY --from=builder /root/.local /root/.local

# Copy application source. Structured to mirror the repository layout so
# all internal imports resolve without path manipulation.
COPY api/         ./api/
COPY workers/     ./workers/
COPY semantic/    ./semantic/
COPY graph/       ./graph/
COPY ontology/    ./ontology/
COPY shacl/       ./shacl/
COPY integrations/ ./integrations/
COPY parsers/     ./parsers/
COPY export/      ./export/
COPY scripts/     ./scripts/

# Ensure the user-local pip install directory is on PATH.
ENV PATH=/root/.local/bin:$PATH

# Prevent Python from writing .pyc bytecode files into the container image
# and force stdout/stderr to be unbuffered for clean log streaming.
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the Python path so that top-level modules are importable from /app.
ENV PYTHONPATH=/app

# Expose the FastAPI gateway port.
# The Celery worker service does not expose a port — it is overridden
# at the compose level with a worker-specific command.
EXPOSE 8000

# Default command starts the FastAPI gateway.
# Overridden per-service in docker-compose.yml.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# =============================================================================
# Health check — validates the gateway is accepting connections.
# Compose and orchestration platforms (ECS, Kubernetes) use this to determine
# when the container is ready to receive traffic.
# =============================================================================
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
