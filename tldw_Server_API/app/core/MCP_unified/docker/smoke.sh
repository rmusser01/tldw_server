#!/usr/bin/env bash
# Exercise the image without a checkout, external providers or published ports.
set -euo pipefail

image=${1:-mcp-unified}
export AUTH_MODE=single_user
export SINGLE_USER_API_KEY MCP_API_KEY_SALT MCP_JWT_SECRET
SINGLE_USER_API_KEY=$(openssl rand -hex 32)
MCP_API_KEY_SALT=$(openssl rand -hex 32)
MCP_JWT_SECRET=$(openssl rand -hex 32)
options=(--network none -e AUTH_MODE -e SINGLE_USER_API_KEY -e MCP_API_KEY_SALT -e MCP_JWT_SECRET)

docker run --rm -i "${options[@]}" "$image" python -I - <<'PY'
import os
import sys
from pathlib import Path

import mcp_unified
import tldw_profile_core
import tldw_Server_API.app.main as host

if os.getuid() == 0:
    raise SystemExit("Expected the non-root image user")
for module in (host, mcp_unified, tldw_profile_core):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(sys.prefix):
        raise SystemExit(f"{module.__name__} loaded outside the runtime environment: {path}")
    print(path)
if not callable(host.app):
    raise SystemExit("The installed ASGI target is missing")
PY

container=$(docker run -d "${options[@]}" --health-interval 3s "$image")
trap 'docker rm -f -v "$container" >/dev/null' EXIT
for ((attempt=0; attempt<45; attempt++)); do
    state=$(docker inspect -f '{{.State.Status}} {{.State.Health.Status}}' "$container")
    case "$state" in
        "running healthy") break ;;
        "running starting") sleep 2 ;;
        *) echo "MCP startup failed ($state)" >&2; exit 1 ;;
    esac
done
if [[ $state != "running healthy" ]]; then
    echo "MCP health check timed out" >&2
    exit 1
fi
docker exec "$container" python -c '
from urllib.request import urlopen
with urlopen("http://127.0.0.1:8000/api/v1/mcp/health", timeout=5) as response:
    print("MCP health", response.status)
    if response.status != 200:
        raise SystemExit(1)
'
docker stop --timeout 30 "$container" >/dev/null
code=$(docker inspect -f '{{.State.ExitCode}}' "$container")
case "$code" in
    0|143) echo "MCP stopped on SIGTERM (exit $code)" ;;
    *) echo "Unexpected shutdown status $code" >&2; exit 1 ;;
esac
