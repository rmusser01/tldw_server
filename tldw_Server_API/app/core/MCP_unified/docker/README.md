# Unified MCP Docker Status

This directory is experimental. It is not the supported standalone gateway.

Unified MCP is embedded in TLDW Server today. Use the repository-level TLDW Server Docker or local server launch path for supported MCP usage.

## Check the embedded MCP image

Run these commands at the repository root. The build needs the host manifest,
the server package, `apps/mcp-unified/src` and `packages/tldw_profile_core`.
The default Python 3.12 build installs the host dependencies, including the ML
libraries. Allow space for the build stages and the final image.

```bash
docker build -f tldw_Server_API/app/core/MCP_unified/docker/Dockerfile -t mcp-unified .
bash tldw_Server_API/app/core/MCP_unified/docker/smoke.sh mcp-unified
```

If you already have a trusted local Python 3.12 TLDW Server image built with
`Dockerfiles/Dockerfile.prod`, add `--build-arg BASE_IMAGE=tldw-server:prod`
to the build command to reuse its system packages. The build installs the
current checkout into a virtual environment in either case.

The check needs Docker, Bash and OpenSSL. It generates temporary single-user
settings, uses the image's default non-root user and checks the installed
package paths with Python in isolated mode. It then starts the default command,
waits for the Docker health check, confirms HTTP 200 from
`/api/v1/mcp/health` and stops the server with SIGTERM. It uses the container's
loopback interface with no published ports or provider connections.
