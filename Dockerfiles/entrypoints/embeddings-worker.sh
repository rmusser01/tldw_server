#!/usr/bin/env sh
# Start an embeddings worker with the settings of the API whose /app/Databases it mounts
# (docker-compose.embeddings.yml): the same script resolves the auth mode, databases and keys on both sides.
set -eu

databases="${TLDW_AUTH_MARKER_DIR:-/app/Databases}"
single="$databases/.authnz_initialized_single_user"
multi="$databases/.authnz_initialized_multi_user"

# The API leaves a marker for its mode. Storage that has served both modes has both markers: AUTH_MODE decides then.
if [ -f "$multi" ] && [ ! -f "$single" ]; then
  AUTH_MODE=multi_user
elif [ -f "$single" ] && [ ! -f "$multi" ]; then
  AUTH_MODE=single_user
elif [ ! -f "$single" ]; then
  echo "[embeddings-worker] No initialized API in $databases. Start the API of this stack first." >&2
  exit 1
fi
export AUTH_MODE="${AUTH_MODE:-single_user}"

# Work on a private copy: the API's script rewrites its env file, and one rewritten by this container's root user
# would be unreadable for the API.
TLDW_ENV_FILE="$(mktemp -d)/api.env"
export TLDW_ENV_FILE
if [ "$AUTH_MODE" = "single_user" ]; then
  # The API keeps what it resolved here, a generated key included.
  cp "$databases/.single-user.env" "$TLDW_ENV_FILE"
  unset SINGLE_USER_API_KEY DATABASE_URL JOBS_DB_URL TLDW_DATABASE_URL_OVERRIDE TLDW_JOBS_DB_URL_OVERRIDE
fi

# A blank JOBS_DB_URL selects jobs.db in the shared directory. Keep it set, or the checkout's .env could supply another.
# shellcheck disable=SC2016
exec sh "$(dirname "$0")/tldw-app-first-run.sh" \
  sh -c 'export JOBS_DB_URL="${JOBS_DB_URL-}"; exec "$@"' sh "$@"
