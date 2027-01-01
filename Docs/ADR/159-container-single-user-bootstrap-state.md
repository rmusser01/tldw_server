# ADR-159: Keep the single-user container bootstrap env with its application data

**Status:** Proposed
**Date:** 2026-12-10
**Related task:** TASK-15721.1227
**Related docs:** `Dockerfiles/README.md`, under “Persistence and Backups”.

## Decision

The single-user container entrypoint uses `/app/Databases/.single-user.env` by default. A configured `TLDW_AUTH_MARKER_DIR` moves that default with the rest of the authentication state. An explicit in-container `TLDW_ENV_FILE` selects the operator's writable configuration. The selected env file is authoritative for the launcher and application.

An absent or placeholder process key reuses the file's value. A valid explicit process key rotates it. First use with no usable configured value generates a canonical key. The entrypoint serializes bootstrap updates using a lock on the env directory and publishes private replacements by rename.

## Context

The single-user and legacy Compose profiles pass a placeholder when no operator key is configured. Their application data survives container recreation, while the previous default bootstrap file lived in the container's writable layer. Losing that file or treating the placeholder as a rotation disconnected existing clients.

## Alternatives considered

A separate file for the selected API key would require two copies to agree after rotation. Persisting the entire image configuration directory would preserve unrelated image defaults across upgrades. Keeping the existing bootstrap env in the established auth data volume gives the configuration one owner and uses the existing private file format.

## Consequences

A retained data volume carries the API key and other secrets already managed by the bootstrap env. Backup and restore procedures must protect the volume accordingly. The first new bootstrap can adopt an available legacy image configuration. Operators upgrading an existing container must preserve its former env before discarding the writable layer if it holds their only copy. Explicit in-container env paths require their own persistent writable directory. Multi-user deployments keep their existing configuration source.
