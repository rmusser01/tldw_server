# Experimental package smoke image for MCP embedded in TLDW Server.
# Build from the repository root. This is not a separate gateway.
ARG BASE_IMAGE=runtime-deps
FROM python:3.12-slim AS runtime-deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates ffmpeg libmagic1 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

FROM ${BASE_IMAGE} AS builder
USER root
WORKDIR /src
# PyAudio needs the PortAudio headers when built from source.
RUN if ! python -c "import pyaudio" 2>/dev/null; then \
        apt-get update && apt-get install -y --no-install-recommends \
            build-essential portaudio19-dev && rm -rf /var/lib/apt/lists/*; \
    fi
RUN python -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:$PATH" PYTHONPATH="" PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml README.md LICENSE ./
COPY LICENSES ./LICENSES
COPY tldw_Server_API ./tldw_Server_API
COPY apps/mcp-unified/src ./apps/mcp-unified/src
COPY packages/tldw_profile_core ./packages/tldw_profile_core
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir .

FROM ${BASE_IMAGE} AS runtime
USER root
RUN useradd -m -u 1000 -s /bin/bash mcp && \
    mkdir -p /srv/mcp /data/databases /data/logs /data/cache /data/media /data/transcripts && \
    chown -R mcp:mcp /srv/mcp /data
COPY --from=builder /opt/venv /opt/venv
# The host resolves default database and log paths relative to its installation.
RUN site=$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))') && \
    install -d -m 0700 -o mcp -g mcp "$site/Databases" "$site/tldw_Server_API/Logs"
WORKDIR /srv/mcp
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MCP_LOG_LEVEL=INFO \
    MCP_LOG_FILE=/data/logs/mcp.log \
    MCP_AUDIT_LOG_FILE=/data/logs/audit.log \
    MCP_DATABASE_URL=sqlite+aiosqlite:////data/databases/mcp_unified.db \
    MCP_CORS_ORIGINS=http://localhost:3000 \
    MCP_METRICS_ENABLED=true \
    MCP_METRICS_PORT=9090 \
    MCP_HEALTH_PATH=/api/v1/mcp/health

COPY --chmod=755 tldw_Server_API/app/core/MCP_unified/docker/entrypoint.sh /entrypoint.sh
USER mcp
RUN python -I -c "import tldw_Server_API.app, mcp_unified, tldw_profile_core"
EXPOSE 8000 9090
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/api/v1/mcp/health', timeout=5).close()"]
ENTRYPOINT ["/entrypoint.sh"]
CMD ["python", "-m", "uvicorn", "tldw_Server_API.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
