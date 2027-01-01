#!/usr/bin/env bash
set -euo pipefail
umask 077

ENV_FILE="${1:-tldw_Server_API/Config_Files/.env}"
TEMPLATE_FILE="${2:-tldw_Server_API/Config_Files/.env.example}"
env_dir="$(dirname "$ENV_FILE")"
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$env_dir"

# Keep the directory inode locked across the entire read/modify/rename. Closing
# this descriptor releases it even when a bootstrap process exits unexpectedly.
exec 9< "$env_dir"
if command -v flock >/dev/null 2>&1; then
  flock -x 9
elif command -v python3 >/dev/null 2>&1; then
  python3 -S -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)'
else
  # macOS provides Perl and flock(2) without the util-linux flock executable.
  perl -MFcntl=:flock -e 'open(my $dir, "<&=", 9) or die "cannot open env directory\n"; flock($dir, LOCK_EX) or die "cannot lock env directory\n"'
fi

if [[ -f "$ENV_FILE" ]]; then
  source_file="$ENV_FILE"
elif [[ -f "$TEMPLATE_FILE" ]]; then
  source_file="$TEMPLATE_FILE"
else
  source_file=/dev/null
fi

# Split only a managed assignment. Keep the original prefix and suffix so
# replacing a placeholder preserves quoting, spacing and any operator comment.
parse_assignment='
  function parse_assignment(line,    rest, n) {
    if (!match(line, /^[[:space:]]*(export[[:space:]]+)?[A-Za-z_][A-Za-z_0-9]*[[:space:]]*=[[:space:]]*/)) return 0
    prefix = substr(line, 1, RLENGTH)
    rest = substr(line, RLENGTH + 1)
    name = prefix
    sub(/^[[:space:]]*(export[[:space:]]+)?/, "", name)
    sub(/[[:space:]]*=.*/, "", name)
    suffix = ""
    if (match(rest, /^"([^"\\]|\\.)*"|^\047([^\047\\]|\\.)*\047/)) {
      n = RLENGTH
      if (substr(rest, n + 1) ~ /^[[:space:]]*(#.*)?$/) {
        prefix = prefix substr(rest, 1, 1)
        value = substr(rest, 2, n - 2)
        suffix = substr(rest, n)
        return 1
      }
    }
    value = rest
    if (match(rest, /[[:space:]]+#.*$|[[:space:]]+$/)) {
      value = substr(rest, 1, RSTART - 1)
      suffix = substr(rest, RSTART)
    }
    return 1
  }
'

read_var() {
  awk -v key="$1" "$parse_assignment"'
    parse_assignment($0) && name == key { found = value }
    END { print found }
  ' "$source_file"
}

generate_key() {
  if command -v python3 >/dev/null 2>&1; then
    (cd "$repo_dir" && python3 -S -m tldw_Server_API.app.core.AuthNZ.api_key_crypto)
  else
    # Same wire format on hosts with OpenSSL and no Python installation.
    local id secret
    id="$(openssl rand -hex 6)" || return 1
    secret="$(openssl rand -base64 32 | tr '/+' '_-' | tr -d '=\n')" || return 1
    printf 'tldw_%s.%s\n' "$id" "$secret"
  fi
}

is_production() {
  local name value
  for name in tldw_production TLDW_PRODUCTION ENVIRONMENT APP_ENV DEPLOYMENT_ENV FASTAPI_ENV TLDW_ENV ENV; do
    value="${!name-}"
    if [[ -z "$value" ]]; then value="$(read_var "$name")"; fi
    value="$(printf '%s' "$value" | tr '[:upper:]' '[:lower:]')"
    case "$value" in prod|production|live) return 0 ;; esac
    if [[ "$name" == tldw_production || "$name" == TLDW_PRODUCTION ]]; then
      case "$value" in 1|true|yes|y|on) return 0 ;; esac
    fi
  done
  return 1
}

auth_mode="$(read_var AUTH_MODE)"
database_url="$(read_var DATABASE_URL)"
replace_key=""
if [[ "${auth_mode:-single_user}" == single_user ]]; then
  key="$(read_var SINGLE_USER_API_KEY)"
  case "$key" in
    ""|change-me|CHANGE_ME*|changeme|default|test-key|default-secret-key-for-single-user|change-me-in-production|CHANGE-ME-to-a-secure-key-at-least-16-chars)
      replace_key="$(generate_key)" ;;
    *)
      if [[ "${#key}" -lt 16 ]]; then
        echo "[docker-bootstrap] Existing SINGLE_USER_API_KEY is too short; replace it explicitly." >&2
        exit 1
      fi
      if ! [[ "$key" =~ ^tldw_[a-fA-F0-9]{8,32}\..+ ]]; then
        allow_legacy="${TLDW_ALLOW_LEGACY_SINGLE_USER_KEY:-$(read_var TLDW_ALLOW_LEGACY_SINGLE_USER_KEY)}"
        allow_legacy="$(printf '%s' "$allow_legacy" | tr '[:upper:]' '[:lower:]')"
        if is_production; then
          case "$allow_legacy" in
            true|1|yes|y|on) ;;
            *) echo "[docker-bootstrap] Existing legacy SINGLE_USER_API_KEY retained; migrate it or explicitly allow legacy keys for production." >&2; exit 1 ;;
          esac
        fi
        echo "[docker-bootstrap] Retaining existing legacy SINGLE_USER_API_KEY." >&2
      fi
      if [[ "${#key}" -lt 24 || "$key" == test-api-key-12345 ]] && is_production; then
        echo "[docker-bootstrap] Existing SINGLE_USER_API_KEY is too weak for production; replace it explicitly." >&2
        exit 1
      fi ;;
  esac
fi

# Only this private file is modified until publication. Leave the previous
# configuration intact if copying, writing defaults or the final rename fails.
stage="$(mktemp "${ENV_FILE}.tmp.XXXXXX")"
trap 'rm -f "$stage"' EXIT
trap 'exit 1' HUP INT TERM
if [[ -n "$auth_mode" && -n "$database_url" && -z "$replace_key" ]]; then
  cat "$source_file" > "$stage"
else
  # Pass any generated secret over stdin, keeping it out of process arguments.
  printf '%s\n' "$replace_key" | awk -v auth="${auth_mode:+present}" -v db="${database_url:+present}" "$parse_assignment"'
    BEGIN {
      getline generated
      if (!auth) updates["AUTH_MODE"] = "single_user"
      if (!db) updates["DATABASE_URL"] = "sqlite:///./Databases/users.db"
      if (generated != "") updates["SINGLE_USER_API_KEY"] = generated
    }
    {
      if (parse_assignment($0) && name in updates) { print prefix updates[name] suffix; seen[name] = 1 }
      else print
    }
    END { for (key in updates) if (!(key in seen)) print key "=" updates[key] }
  ' /dev/stdin "$source_file" > "$stage"
fi
mv "$stage" "$ENV_FILE"
echo "[docker-bootstrap] Prepared $ENV_FILE."
