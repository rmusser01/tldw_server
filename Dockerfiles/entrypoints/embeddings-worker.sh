#!/usr/bin/env sh
# Start an embeddings worker with the settings of the API whose /app/Databases it mounts
# (docker-compose.embeddings.yml): the same script resolves the auth mode, databases and keys on both sides.
set -eu

scripts="$(dirname "$0")"
databases="${TLDW_AUTH_MARKER_DIR:-/app/Databases}"
if [ ! -f "$databases/.auth_mode" ]; then
  echo "[embeddings-worker] No API has recorded its auth mode in $databases." >&2
  echo "[embeddings-worker] Start the API of this stack first; rebuild an older API image with 'up -d --build'." >&2
  exit 1
fi

# Run as the user the API runs as, which wrote that file. Whichever process opens a user's vector store first creates a
# private lock file, and root's would lock the API out. Keep only root's write access: the mounted checkout and models/
# belong to the host's user.
if [ "$(id -u)" = 0 ]; then
  owner="$(stat -c '%u:%g' "$databases/.auth_mode")"
  if [ "${owner%:*}" != 0 ]; then
    exec setpriv "--reuid=${owner%:*}" "--regid=${owner#*:}" --clear-groups \
      --inh-caps=-all,+dac_override --ambient-caps=-all,+dac_override sh "$0" "$@"
  fi
fi

AUTH_MODE="$(cat "$databases/.auth_mode")"
export AUTH_MODE

# Work on a private copy: the API's script rewrites its env file.
private="${TMPDIR:-/tmp}/tldw-embeddings-worker"
mkdir -p -m 700 "$private"
export TLDW_ENV_FILE="$private/api.env"
: > "$TLDW_ENV_FILE"

if [ "$AUTH_MODE" = "single_user" ]; then
  # The API keeps what it resolved here, a generated key included. Nothing from an env file may replace that.
  cat "$databases/.single-user.env" > "$TLDW_ENV_FILE"
  unset SINGLE_USER_API_KEY DATABASE_URL TLDW_DATABASE_URL_OVERRIDE TLDW_JOBS_DB_URL_OVERRIDE
  unset JOBS_DB_URL JOBS_DB_PATH USER_DB_BASE_DIR
elif [ -z "${POSTGRES_PASSWORD:-}${TLDW_DATABASE_URL_OVERRIDE:-}" ] && [ -f "$scripts/../Config_Files/.env" ]; then
  # Without TLDW_ENV_FILE the multi-user API uses this file, unparsed. Keep what Compose set for the worker itself.
  while IFS= read -r line || [ -n "$line" ]; do
    name="${line%%=*}"
    case "$name" in "$line" | "" | [0-9]* | *[!A-Za-z0-9_]*) continue ;; esac
    printenv "$name" >/dev/null || export "$name=${line#*=}"
  done < "$scripts/../Config_Files/.env"
fi

# The app loads the checkout's .env for names that are unset. Blank selects the defaults in the shared directory.
# shellcheck disable=SC2016
exec sh "$scripts/tldw-app-first-run.sh" sh -c '
  export JOBS_DB_URL="${JOBS_DB_URL-}" JOBS_DB_PATH="${JOBS_DB_PATH-}" USER_DB_BASE_DIR="${USER_DB_BASE_DIR-}"
  exec "$@"' sh "$@"
