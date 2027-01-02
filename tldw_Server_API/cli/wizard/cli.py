from __future__ import annotations

import asyncio
import configparser
import json
import os
import re
import socket

# The wizard starts fixed Python module commands with shell=False.
import subprocess  # nosec B404
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import typer
from loguru import logger

from tldw_Server_API.app.core.testing import is_truthy

from . import profile_verify
from . import profiles as profile_utils
from .utils import detect as detect_utils
from .utils import env as env_utils
from .utils import files as files_utils
from .utils import format as format_utils
from .utils import git as git_utils

app = typer.Typer(add_completion=False, no_args_is_help=True, help="tldw_server setup wizard CLI")
_WIZARD_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
    subprocess.SubprocessError,
)
_ENV_GITIGNORE_ENTRIES = [".env", ".env.*.bak", ".env.local", "wizard.log"]


def _emit(result: dict[str, Any], use_json: bool) -> None:
    if use_json:
        typer.echo(json.dumps(result, indent=2))
    else:
        # Minimal human-friendly print
        status = result.get("status", "ok")
        typer.echo(f"Status: {status}")
        for k in ("paths", "actions", "facts", "notes"):
            if k in result and result[k]:
                typer.echo(f"{k.capitalize()}: {result[k]}")


def _structured_postgres(values: dict[str, str]) -> bool:
    """Docker multi-user files store separate fields instead of a host DSN."""
    return not values.get("DATABASE_URL") and all(
        values.get(key) for key in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB")
    )


def _load_deployment_env(env_path: Path, *, force_raw: bool = False) -> tuple[dict[str, str], bool]:
    """Load an env file preserving Docker Compose raw format for structured-Postgres files."""
    if force_raw:
        return env_utils.load_env(env_path, raw_values=True), True
    try:
        raw_env = env_utils.load_env(env_path, raw_values=True)
    except ValueError:
        return env_utils.load_env(env_path, raw_values=False), False
    if _structured_postgres(raw_env):
        return raw_env, True
    return env_utils.load_env(env_path, raw_values=False), False


def _resolve_database_url(values: dict[str, str]) -> str | None:
    if _structured_postgres(values):
        return profile_utils.build_postgres_database_url(
            user=values["POSTGRES_USER"], password=values["POSTGRES_PASSWORD"], db=values["POSTGRES_DB"]
        )
    value = (values.get("DATABASE_URL") or os.getenv("DATABASE_URL") or "").strip()
    return None if value.lower() in {"", "none", "null", "nil"} else value


def _validate_database_url(db_url: str) -> tuple[bool, str]:
    try:
        parsed = urlsplit(db_url)
    except ValueError:
        return False, "unable to parse DATABASE_URL"
    scheme = (parsed.scheme or "").split("+", 1)[0].lower()
    if scheme in {"postgres", "postgresql"}:
        if not parsed.netloc:
            return False, "missing host or credentials"
        return True, ""
    if scheme in {"sqlite", "file", ""}:
        return False, "sqlite/file URLs are not supported for multi_user"
    return False, f"unsupported scheme '{scheme}'"


def _resolve_sqlite_db_path(db_url: str, root: Path) -> Path | None:
    try:
        from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
    except ImportError:
        return None
    _, _, fs_path = DatabasePool._resolve_sqlite_paths(db_url)
    if not fs_path or fs_path == ":memory:":
        return None
    path = Path(fs_path).expanduser()
    return (root / path).resolve()


def _user_db_base_dir(root: Path, values: dict[str, str]) -> Path:
    raw = (
        values.get("USER_DB_BASE_DIR")
        or values.get("USER_DB_BASE")
        or os.getenv("USER_DB_BASE_DIR")
        or os.getenv("USER_DB_BASE")
    )
    if not raw:
        return root / "Databases" / "user_databases"
    path = Path(raw).expanduser()
    target = (root / path).resolve()
    if not path.is_absolute() and not target.is_relative_to(root):
        raise ValueError("Relative USER_DB_BASE_DIR must stay in the deployment directory.")
    return target


def _prepare_user_databases(base_dir: Path, user_id: int) -> dict[str, Path]:
    """Scope DatabasePaths validation to this synchronous CLI invocation."""
    from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths

    previous = os.environ.get("USER_DB_BASE_DIR")
    os.environ["USER_DB_BASE_DIR"] = str(base_dir)
    try:
        if not DatabasePaths.validate_database_structure(user_id):
            return {}
        return {
            "media": DatabasePaths.get_media_db_path(user_id),
            "chacha": DatabasePaths.get_chacha_db_path(user_id),
            "evaluations": DatabasePaths.get_evaluations_db_path(user_id),
        }
    finally:
        if previous is None:
            os.environ.pop("USER_DB_BASE_DIR", None)
        else:
            os.environ["USER_DB_BASE_DIR"] = previous


async def _check_postgres(db_url: str) -> bool:
    """Check the selected DSN without initializing the process-wide AuthNZ pool."""
    try:
        import asyncpg
    except ImportError:
        return False

    dsn = "postgresql:" + db_url.split(":", 1)[1]
    try:
        connection = await asyncpg.connect(dsn, timeout=5)
        await connection.close(timeout=5)
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, ValueError):
        return False
    return True


def _timestamped_backup(path: Path, content: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    backup = path.with_name(f"{path.name}.{timestamp}.bak")
    counter = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.{timestamp}.{counter}.bak")
        counter += 1
    files_utils.atomic_write(backup, content, newline="")
    return backup


def _replace_ini_value(line: str, start: int, value: str, newline: str = "\n") -> str:
    """Keep the original option spelling, delimiter, spacing, comment and line ending."""
    raw = line[start:]
    comment = re.search(r"(?<!\S)[#;]", raw)
    field = raw[: comment.start()] if comment else raw
    left = len(field) - len(field.lstrip(" \t"))
    if comment and field.strip():
        line_ending = raw[len(raw.rstrip("\r\n")) :]
        sep = line_ending or newline
        comment_text = raw[comment.start() :].rstrip("\r\n")
        indent_prefix = line[: len(line) - len(line.lstrip(" \t"))]
        return f"{indent_prefix}{comment_text}{sep}{line[:start]}{raw[:left]}{value}{line_ending}"
    if comment:
        line_ending = raw[len(raw.rstrip("\r\n")) :]
        return f"{line[:start]}{raw[:left]}{value}{line_ending}"
    right = max(left, len(field.rstrip()))
    suffix = raw[right:]
    return line[:start] + raw[:left] + value + suffix


def _serialize_ini_value(key: str, value: str) -> str:
    if "\r" in value or "\n" in value:
        raise ValueError(f"INI value for '{key}' cannot contain newline characters.")
    return value.replace("%", "%%")


def _update_ini_section(content: str, section: str, updates: dict[str, str]) -> tuple[str, bool, list[str]]:
    """Patch only requested options. ConfigParser matches section names exactly and folds option case."""
    if not updates:
        return content, False, []
    lines = content.splitlines(keepends=True)
    newline = next((line[len(line.rstrip("\r\n")) :] for line in lines if line.endswith(("\r", "\n"))), "\n")
    requested = {key.lower(): (key, _serialize_ini_value(key, value)) for key, value in updates.items()}
    last: dict[str, tuple[int, int]] = {}
    removed_keys: set[str] = set()
    insert_at = None
    active = False
    option_indent = None
    replacing = False
    replacing_key: str | None = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            continue
        # As in ConfigParser, deeper indentation continues the preceding value.
        indent = len(line) - len(line.lstrip())
        if option_indent is not None and indent > option_indent:
            if replacing:
                lines[idx] = ""
                if replacing_key is not None:
                    removed_keys.add(replacing_key)
            continue
        option_indent = None
        replacing = False
        replacing_key = None
        header = configparser.ConfigParser.SECTCRE.match(stripped)
        if header:
            if active:
                insert_at = idx
            active = header["header"] == section
            continue
        delimiter = re.search("[:=]", line)
        if delimiter:
            option_indent = indent
            key = line[: delimiter.start()].strip().lower()
            replacing = active and key in requested
            if replacing:
                replacing_key = key
                if key in last:
                    lines[last[key][0]] = ""
                    removed_keys.add(key)
                last[key] = (idx, delimiter.end())

    if active:
        insert_at = len(lines)
    changed_key_set: set[str] = set(removed_keys)
    for key, (idx, start) in last.items():
        original_line = lines[idx]
        replacement_line = _replace_ini_value(original_line, start, requested[key][1], newline)
        lines[idx] = replacement_line
        if replacement_line != original_line:
            changed_key_set.add(key)
    additions = []
    for key, (name, value) in requested.items():
        if key not in last:
            additions.append(f"{name} = {value}{newline}")
            changed_key_set.add(key)
    if additions:
        if insert_at is None:
            insert_at = len(lines)
            additions.insert(0, f"[{section}]{newline}")
            if lines and lines[-1].strip():
                additions.insert(0, newline)
        prev = next((line for line in reversed(lines[:insert_at]) if line), "")
        if prev and not prev.endswith(("\r", "\n")):
            additions.insert(0, newline)
        lines[insert_at:insert_at] = additions
    updated = "".join(lines)
    changed_keys = [name for key, (name, _value) in requested.items() if key in changed_key_set]
    return updated, updated != content, changed_keys


_PROVIDER_SOURCES = [
    {"name": "openai", "label": "OpenAI", "env_keys": ["OPENAI_API_KEY"], "config_key": "openai_api_key"},
    {"name": "anthropic", "label": "Anthropic", "env_keys": ["ANTHROPIC_API_KEY"], "config_key": "anthropic_api_key"},
    {"name": "cohere", "label": "Cohere", "env_keys": ["COHERE_API_KEY"], "config_key": "cohere_api_key"},
    {"name": "groq", "label": "Groq", "env_keys": ["GROQ_API_KEY"], "config_key": "groq_api_key"},
    {
        "name": "huggingface",
        "label": "HuggingFace",
        "env_keys": ["HUGGINGFACE_API_KEY"],
        "config_key": "huggingface_api_key",
    },
    {
        "name": "openrouter",
        "label": "OpenRouter",
        "env_keys": ["OPENROUTER_API_KEY"],
        "config_key": "openrouter_api_key",
    },
    {"name": "deepseek", "label": "DeepSeek", "env_keys": ["DEEPSEEK_API_KEY"], "config_key": "deepseek_api_key"},
    {"name": "qwen", "label": "Qwen", "env_keys": ["QWEN_API_KEY"], "config_key": "qwen_api_key"},
    {"name": "mistral", "label": "Mistral", "env_keys": ["MISTRAL_API_KEY"], "config_key": "mistral_api_key"},
    {"name": "google", "label": "Google", "env_keys": ["GOOGLE_API_KEY"], "config_key": "google_api_key"},
    {
        "name": "elevenlabs",
        "label": "ElevenLabs",
        "env_keys": ["ELEVENLABS_API_KEY"],
        "config_key": "elevenlabs_api_key",
    },
    {
        "name": "bedrock",
        "label": "Bedrock",
        "env_keys": ["BEDROCK_API_KEY", "AWS_BEARER_TOKEN_BEDROCK"],
        "config_key": "bedrock_api_key",
    },
    {
        "name": "custom_openai",
        "label": "Custom OpenAI",
        "env_keys": ["CUSTOM_OPENAI_API_KEY"],
        "config_key": "custom_openai_api_key",
    },
]

_MCP_CLIENTS = {
    "cursor": {
        "label": "Cursor",
        "darwin": [Path("~/Library/Application Support/Cursor/User/settings.json")],
        "linux": [Path("~/.config/Cursor/User/settings.json")],
        "windows": [Path("Cursor/User/settings.json")],
    },
    "claude": {
        "label": "Claude",
        "darwin": [Path("~/Library/Application Support/Claude/claude_desktop_config.json")],
        "linux": [Path("~/.config/Claude/claude_desktop_config.json")],
        "windows": [Path("Claude/claude_desktop_config.json")],
    },
    "vscode": {
        "label": "VS Code",
        "darwin": [Path("~/Library/Application Support/Code/User/settings.json")],
        "linux": [Path("~/.config/Code/User/settings.json")],
        "windows": [Path("Code/User/settings.json")],
    },
    "zed": {
        "label": "Zed",
        "darwin": [Path("~/Library/Application Support/Zed/settings.json")],
        "linux": [Path("~/.config/zed/settings.json")],
        "windows": [Path("Zed/settings.json")],
    },
}

_DEFAULT_MCP_URL = "ws://127.0.0.1:8000/api/v1/mcp/ws"
_MCP_SERVER_NAME = "tldw_server"


def _platform_key() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _resolve_mcp_candidate_paths(client: str) -> list[Path]:
    data = _MCP_CLIENTS.get(client, {})
    key = _platform_key()
    candidates = data.get(key, [])
    resolved: list[Path] = []
    if key == "windows":
        base = os.getenv("APPDATA") or os.getenv("LOCALAPPDATA")
        base_path = Path(base).expanduser() if base else (Path.home() / "AppData" / "Roaming")
        for path in candidates:
            candidate = path
            if not candidate.is_absolute():
                candidate = base_path / candidate
            resolved.append(candidate.expanduser().resolve())
    else:
        for path in candidates:
            resolved.append(path.expanduser().resolve())
    return resolved


def _load_json_file(path: Path) -> tuple[dict[str, Any], str]:
    if not path.exists():
        return {}, ""
    raw = path.read_bytes().decode("utf-8")
    if not raw.strip():
        return {}, raw
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object at the top level.")
    return data, raw


def _render_json(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def _ensure_writable_file(path: Path) -> bool:
    existed = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a"):
        pass
    return not existed


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _probe_endpoint(base_url: str, path: str, *, timeout: float = 2.0) -> dict[str, Any]:
    import httpx

    url = f"{base_url}{path}"
    try:
        resp = httpx.get(url, timeout=timeout)
        return {"url": url, "status_code": resp.status_code, "ok": resp.status_code < 400}
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        return {"url": url, "ok": False, "error": str(exc)}


def _check_endpoints(base_url: str) -> dict[str, dict[str, Any]]:
    return {
        "api_health": _probe_endpoint(base_url, "/api/v1/health"),
        "healthz": _probe_endpoint(base_url, "/api/v1/healthz"),
        "mcp_status": _probe_endpoint(base_url, "/api/v1/mcp/status"),
    }


def _mcp_tools_url(server_url: str) -> str:
    """Return the HTTP tools endpoint corresponding to an MCP server URL."""
    raw_url = server_url.strip()
    parsed = urlsplit(raw_url)
    known_schemes = {"http", "https", "ws", "wss"}
    if not parsed.netloc and (not parsed.scheme or parsed.scheme not in known_schemes):
        parsed = urlsplit(f"http://{raw_url}")
    scheme = "https" if parsed.scheme in {"wss", "https"} else "http"
    base_path = parsed.path.split("/api/v1/mcp", 1)[0]
    return f"{scheme}://{parsed.netloc}{base_path}/api/v1/mcp/tools"


def _verify_mcp_client_readiness(server_url: str, api_key: str | None) -> dict[str, str]:
    """Verify that the configured MCP URL and credential can list tools."""
    tools_url = _mcp_tools_url(server_url)
    if not api_key or api_key == "YOUR_API_KEY" or api_key.startswith("${"):
        return {
            "status": "missing_credentials",
            "message": "missing or invalid credential",
            "url": tools_url,
            "next_action": "Set SINGLE_USER_API_KEY or rerun with --api-key/--api-key-env.",
        }

    import httpx

    try:
        response = httpx.get(tools_url, headers={"X-API-KEY": api_key}, timeout=2.0)
    except (httpx.HTTPError, OSError, TimeoutError, ValueError):
        return {
            "status": "server_unreachable",
            "message": "server unreachable",
            "url": tools_url,
            "next_action": "Start TLDW Server and rerun --verify.",
        }

    if response.status_code in {401, 403}:
        return {
            "status": "invalid_credentials",
            "message": "missing or invalid credential",
            "url": tools_url,
            "next_action": "Set SINGLE_USER_API_KEY or rerun with --api-key.",
        }
    if response.status_code >= 400:
        return {
            "status": "verification_failed",
            "message": f"MCP tools endpoint returned HTTP {response.status_code}.",
            "url": tools_url,
            "next_action": "Check server logs and rerun --verify.",
        }
    return {
        "status": "verified_usable",
        "message": "verified usable",
        "url": tools_url,
    }


def _start_ephemeral_server(port: int, env: dict[str, str]) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "tldw_Server_API.app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # nosec B603


def _stop_process(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()


_DEPLOYMENT_ENV_SCRUB_KEYS = (
    "AUTH_MODE",
    "DATABASE_URL",
    "JOBS_DB_URL",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "SINGLE_USER_API_KEY",
    "API_KEY",
    "SINGLE_USER_FIXED_ID",
    "USER_DB_BASE_DIR",
    "USER_DB_BASE",
    "JWT_SECRET_KEY",
    "SESSION_ENCRYPTION_KEY",
    "API_KEY_PEPPER",
    "MCP_JWT_SECRET",
    "MCP_API_KEY_SALT",
    "BYOK_ENCRYPTION_KEY",
    "ADMIN_USERNAME",
    "ADMIN_PASSWORD",
    "ADMIN_EMAIL",
    "TLDW_SERVER_PORT",
    "TLDW_ENV_FILE",
    "TLDW_ENV_FILE_EXCLUSIVE",
)


def _deployment_env(env_path: Path) -> dict[str, str]:
    """Pin child processes to the selected deployment, including generated key writes."""
    env = os.environ.copy()
    if env_path.is_file():
        for key in _DEPLOYMENT_ENV_SCRUB_KEYS:
            env.pop(key, None)
        loaded_env, _ = _load_deployment_env(env_path)
        env.update(loaded_env)
        env["TLDW_ENV_FILE_EXCLUSIVE"] = "1"
    else:
        env["TLDW_ENV_FILE_EXCLUSIVE"] = "0"
    env["TLDW_ENV_FILE"] = str(env_path)
    return env


def _initialize_authnz(
    env_path: Path, *, docker: bool, dry_run: bool, yes: bool, non_interactive: bool, json_out: bool
) -> dict[str, Any]:
    """Report the actual outcome separately from skipped and deferred work."""
    cmd = [sys.executable, "-m", "tldw_Server_API.app.core.AuthNZ.initialize"]
    action = {"command": " ".join(cmd)}
    if docker:
        return {
            **action,
            "status": "deferred_to_docker",
            "reason": "Docker profiles initialize AuthNZ inside the container.",
        }
    if not yes and (non_interactive or not sys.stdin.isatty()):
        return {**action, "status": "skipped_non_interactive"}
    if dry_run:
        return {**action, "status": "would_run" if yes else "would_prompt"}
    if not yes and not typer.confirm("Run AuthNZ initializer now?", default=False):
        return {**action, "status": "skipped"}
    # Machine output must contain a single wizard document and no child credentials.
    quiet = yes or json_out
    if quiet:
        cmd.append("--non-interactive")
        action["command"] = " ".join(cmd)
    stream = subprocess.DEVNULL if quiet else None
    try:
        proc = subprocess.run(  # nosec B603
            cmd, check=False, env=_deployment_env(env_path), stdout=stream, stderr=stream
        )
    except OSError:
        return {**action, "status": "failed", "reason": "Could not start the AuthNZ initializer."}
    return {**action, "status": "failed" if proc.returncode else "completed", "returncode": proc.returncode}


def _report_setup(result: dict[str, Any], initializer: dict[str, Any] | None, json_out: bool) -> None:
    """A failed initializer leaves the selected configuration available for retry."""
    if initializer:
        result["actions"].append({"authnz_initializer": initializer})
        if initializer["status"] == "failed":
            result["status"] = "error"
            result.setdefault("notes", []).append("AuthNZ initialization failed. Check the saved settings and retry.")
    _emit(result, json_out)
    if result["status"] == "error":
        raise typer.Exit(1)


@app.command()
def init(
    default: bool = typer.Option(False, "--default", help="Apply safe defaults without prompting"),
    install_dir: Path | None = typer.Option(None, "--install-dir", help="Installation directory (default: CWD)"),
    profile: str | None = typer.Option(None, "--profile", help="Public setup profile"),
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit env file path"),
    admin_username: str | None = typer.Option(None, "--admin-username", help="Initial multi-user admin username"),
    admin_password: str | None = typer.Option(None, "--admin-password", help="Initial multi-user admin password"),
    admin_email: str | None = typer.Option(None, "--admin-email", help="Initial multi-user admin email"),
    non_interactive: bool = typer.Option(False, "--non-interactive", help="Run without prompts using env vars"),
    debug: bool = typer.Option(False, "--debug", help="Verbose logging"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    yes: bool = typer.Option(False, "--yes", "--no-input", help="Assume 'yes' for prompts (non-interactive)"),
    no_format: bool = typer.Option(False, "--no-format", help="Skip formatting changed files"),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colored output"),
    quiet: bool = typer.Option(False, "--quiet", help="Minimal output"),
):
    """Full guided setup (scaffold)."""
    if debug:
        logger.remove()
        logger.add(lambda m: typer.echo(m, nl=False), level="DEBUG")

    base = (install_dir or Path.cwd()).resolve()
    facts = {
        "cwd": str(Path.cwd()),
        "install_dir": str(base),
        "git": git_utils.is_git_repo(base),
        "ffmpeg": detect_utils.has_ffmpeg(),
        "cuda": detect_utils.has_cuda(),
    }

    # Plan actions (skeleton)
    try:
        setup_profile = profile_utils.normalize_profile(profile) if profile else None
    except ValueError as exc:
        result = {
            "command": "init",
            "status": "error",
            "facts": facts,
            "actions": [{"profile": {"valid": False, "reason": str(exc)}}],
            "notes": [str(exc)],
        }
        _emit(result, json_out)
        raise typer.Exit(2) from exc

    if install_dir is not None and setup_profile is None and env_file is None:
        env_path = base / ".env"
    else:
        env_path = profile_utils.resolve_env_path(profile=setup_profile, start_dir=base, explicit_env_file=env_file)
    actions = []
    if not env_path.exists():
        actions.append({"create": str(env_path)})
    actions.append({"ensure_gitignore": _ENV_GITIGNORE_ENTRIES})

    profile_raw = bool(setup_profile and profile_utils.profile_uses_structured_postgres(setup_profile))
    existing_env, uses_structured_postgres = _load_deployment_env(env_path, force_raw=profile_raw)
    if setup_profile is not None:
        uses_structured_postgres = profile_raw
    updates: dict[str, str] = {}
    if setup_profile:
        requested_admin_username = admin_username or os.getenv("ADMIN_USERNAME")
        try:
            updates.update(
                profile_utils.build_profile_env(
                    profile=setup_profile,
                    existing_env=existing_env,
                    admin_username=requested_admin_username,
                    admin_password=admin_password or os.getenv("ADMIN_PASSWORD"),
                    admin_email=admin_email or os.getenv("ADMIN_EMAIL"),
                )
            )
        except ValueError as exc:
            result = {
                "command": "init",
                "status": "error",
                "facts": facts,
                "actions": [{"admin_username": {"valid": False, "reason": str(exc)}}],
                "notes": [str(exc)],
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2) from exc
        auth_mode = updates["AUTH_MODE"]
    else:
        auth_mode = existing_env.get("AUTH_MODE") or os.getenv("AUTH_MODE") or ("single_user" if default or yes else "")
        uses_structured_postgres = auth_mode == "multi_user" and _structured_postgres(existing_env)
    initializer_action: dict[str, Any] | None = None
    validation_action: dict[str, Any] | None = None
    if auth_mode:
        updates["AUTH_MODE"] = auth_mode
    if auth_mode == "single_user":
        existing_key = (
            updates.get("SINGLE_USER_API_KEY")
            or existing_env.get("SINGLE_USER_API_KEY")
            or os.getenv("SINGLE_USER_API_KEY")
            or os.getenv("API_KEY")
        )
        if not existing_key:
            existing_key = env_utils.generate_single_user_api_key()
        updates["SINGLE_USER_API_KEY"] = existing_key
    if auth_mode == "multi_user":
        db_url = _resolve_database_url(updates if setup_profile else existing_env)
        if not db_url:
            result = {
                "command": "init",
                "status": "error",
                "facts": facts,
                "actions": [{"validate_database_url": {"present": False, "valid": False, "reason": "missing"}}],
                "notes": ["DATABASE_URL is required for multi_user mode."],
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2)
        valid, reason = _validate_database_url(db_url)
        if not valid:
            result = {
                "command": "init",
                "status": "error",
                "facts": facts,
                "actions": [{"validate_database_url": {"present": True, "valid": False, "reason": reason}}],
                "notes": [f"DATABASE_URL invalid for multi_user: {reason}"],
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2)
        validation_action = {"validate_database_url": {"present": True, "valid": True, "reason": None}}
        if not uses_structured_postgres:
            updates["DATABASE_URL"] = db_url
    if not dry_run:
        env_result = env_utils.ensure_env(
            env_path,
            updates=updates,
            remove_keys={"DATABASE_URL", "JOBS_DB_URL"} if uses_structured_postgres else None,
            raw_values=uses_structured_postgres,
        )
        if env_result.backup_path:
            actions.append({"backup": str(env_result.backup_path)})
        gitignore_root = (
            base
            if (install_dir is not None and setup_profile is None and env_file is None)
            else (profile_utils.resolve_repo_root(base) or base)
        )
        files_utils.ensure_gitignore(gitignore_root / ".gitignore", entries=_ENV_GITIGNORE_ENTRIES)

    if auth_mode == "multi_user":
        initializer_action = _initialize_authnz(
            env_path,
            docker=uses_structured_postgres,
            dry_run=dry_run,
            yes=yes,
            non_interactive=non_interactive,
            json_out=json_out,
        )
    if updates:
        actions.append({"set_env": env_utils.mask_env_values(updates)})
    if validation_action:
        actions.append(validation_action)

    result = {
        "command": "init",
        "status": "ok",
        "facts": facts,
        "actions": actions,
        "paths": {"env": str(env_path)},
    }
    if dry_run:
        result["notes"] = ["dry-run only; no changes made"]
    _report_setup(result, initializer_action, json_out)


@app.command()
def auth(
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit deployment env file path"),
    mode: str = typer.Option(
        "single_user",
        "--mode",
        help="Authentication mode",
        case_sensitive=False,
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    yes: bool = typer.Option(False, "--yes", "--no-input", help="Assume 'yes' for prompts (non-interactive)"),
):
    """Configure Auth mode (scaffold)."""
    mode = mode.lower().strip()
    if mode not in {"single_user", "multi_user"}:
        typer.echo("Invalid mode. Use single_user or multi_user.")
        raise typer.Exit(2)
    env_path = profile_utils.resolve_env_path(explicit_env_file=env_file)
    existing_env, uses_structured_postgres = _load_deployment_env(env_path)
    updates: dict[str, str | None] = {"AUTH_MODE": mode}
    notes = []
    actions = []
    validation: dict[str, Any] = {}
    initializer_action: dict[str, Any] | None = None
    if mode == "single_user":
        existing_key = (
            existing_env.get("SINGLE_USER_API_KEY") or os.getenv("SINGLE_USER_API_KEY") or os.getenv("API_KEY")
        )
        if not existing_key:
            if dry_run:
                notes.append("would_generate_single_user_api_key")
            else:
                existing_key = env_utils.generate_single_user_api_key()
        if existing_key:
            updates["SINGLE_USER_API_KEY"] = existing_key
    if mode == "multi_user":
        db_url = _resolve_database_url(existing_env)
        if not db_url:
            validation = {"database_url": {"present": False, "valid": False, "reason": "missing"}}
            notes.append("DATABASE_URL is required for multi_user mode.")
            result = {
                "command": "auth",
                "status": "error",
                "mode": mode,
                "actions": [{"validate_database_url": validation}],
                "dry_run": dry_run,
                "notes": notes,
                "paths": {"env": str(env_path)},
            }
            _emit(result, json_out)
            raise typer.Exit(2)
        valid, reason = _validate_database_url(db_url)
        validation = {"database_url": {"present": True, "valid": valid, "reason": reason or None}}
        if not valid:
            notes.append(f"DATABASE_URL invalid for multi_user: {reason}")
            result = {
                "command": "auth",
                "status": "error",
                "mode": mode,
                "actions": [{"validate_database_url": validation}],
                "dry_run": dry_run,
                "notes": notes,
                "paths": {"env": str(env_path)},
            }
            _emit(result, json_out)
            raise typer.Exit(2)
        if not uses_structured_postgres:
            updates["DATABASE_URL"] = db_url
    env_result = (
        None if dry_run else env_utils.ensure_env(env_path, updates=updates, raw_values=uses_structured_postgres)
    )
    if mode == "multi_user":
        initializer_action = _initialize_authnz(
            env_path,
            docker=uses_structured_postgres,
            dry_run=dry_run,
            yes=yes,
            non_interactive=False,
            json_out=json_out,
        )
    masked = env_utils.mask_env_values({k: v for k, v in updates.items() if v is not None})
    actions.append({"set_env": masked})
    if env_result and env_result.backup_path:
        actions.append({"backup": str(env_result.backup_path)})
    if validation:
        actions.append({"validate_database_url": validation})
    result = {
        "command": "auth",
        "status": "ok",
        "mode": mode,
        "actions": actions,
        "dry_run": dry_run,
        "notes": notes,
        "paths": {"env": str(env_path)},
    }
    _report_setup(result, initializer_action, json_out)


@app.command()
def verify(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    check_provider: bool = typer.Option(
        False, "--check-provider", help="Attempt provider checks (offline/mock in scaffold)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    profile: str | None = typer.Option(None, "--profile", help="Public setup profile"),
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit env file path"),
    base_url: str | None = typer.Option(None, "--base-url", help="API base URL for --profile verification"),
    webui_url: str | None = typer.Option(None, "--webui-url", help="WebUI base URL for --profile verification"),
    first_value: bool = typer.Option(False, "--first-value", help="Run first ingest/search checks"),
):
    """Run verification checks (Stage 4)."""
    facts: dict[str, Any] = {
        "ffmpeg": detect_utils.has_ffmpeg(),
        "cuda": detect_utils.has_cuda(),
    }
    notes: list[str] = []
    actions: list[dict[str, Any]] = []

    if profile:
        try:
            setup_profile = profile_utils.normalize_profile(profile)
        except ValueError as exc:
            result = {
                "command": "verify",
                "status": "error",
                "facts": facts,
                "actions": [{"profile": {"valid": False, "reason": str(exc)}}],
                "notes": [str(exc)],
                "check_provider": bool(check_provider),
                "dry_run": dry_run,
            }
            _emit(result, json_out)
            raise typer.Exit(2) from exc

        env_path = profile_utils.resolve_env_path(
            profile=setup_profile,
            start_dir=Path.cwd(),
            explicit_env_file=env_file,
        )
        resolved_base_url = base_url or setup_profile.default_base_url
        resolved_webui_url = webui_url if webui_url is not None else setup_profile.default_webui_url
        facts.update(
            {
                "profile": setup_profile.name,
                "base_url": profile_verify._sanitize_url_userinfo(resolved_base_url),
                "webui_url": profile_verify._sanitize_url_userinfo(resolved_webui_url),
            }
        )
        if dry_run:
            result = {
                "command": "verify",
                "status": "ok",
                "facts": facts,
                "actions": [{"server": {"mode": "dry_run", "profile": setup_profile.name}}],
                "notes": ["dry-run only; skipping profile probes."],
                "check_provider": bool(check_provider),
                "dry_run": True,
                "paths": {"env": str(env_path)},
            }
            _emit(result, json_out)
            raise typer.Exit(0)

        if env_file is not None and not env_path.is_file():
            result = {
                "command": "verify",
                "status": "error",
                "facts": facts,
                "actions": [{"env": {"path": str(env_path), "status": "missing"}}],
                "notes": [f"Specified env file does not exist: {env_path}"],
                "check_provider": bool(check_provider),
                "dry_run": False,
                "paths": {"env": str(env_path)},
            }
            _emit(result, json_out)
            raise typer.Exit(2)

        check_result = profile_verify.run_profile_checks(
            profile=setup_profile,
            base_url=resolved_base_url,
            webui_url=resolved_webui_url,
            env_path=env_path,
            first_value=first_value,
            check_provider=bool(check_provider),
            timeout=5.0,
        )
        result = {
            "command": "verify",
            "status": check_result.get("status", "error"),
            "facts": facts,
            "actions": check_result.get("actions", []),
            "notes": check_result.get("notes", []),
            "check_provider": bool(check_provider),
            "dry_run": False,
            "paths": {"env": str(env_path)},
        }
        _emit(result, json_out)
        if result["status"] != "ok":
            raise typer.Exit(2)
        raise typer.Exit(0)

    env_path = profile_utils.resolve_env_path(explicit_env_file=env_file)
    if env_file is not None and not env_path.is_file():
        result = {
            "command": "verify",
            "status": "error",
            "facts": facts,
            "actions": [{"env": {"path": str(env_path), "status": "missing"}}],
            "notes": [f"Specified env file does not exist: {env_path}"],
            "check_provider": bool(check_provider),
            "dry_run": dry_run,
            "paths": {"env": str(env_path)},
        }
        _emit(result, json_out)
        raise typer.Exit(2)
    env = _deployment_env(env_path)
    env_port = env.get("TLDW_SERVER_PORT")
    preferred_port = int(env_port) if env_port and env_port.isdigit() else 8000
    base_url = f"http://127.0.0.1:{preferred_port}"

    if dry_run:
        actions.append({"server": {"mode": "dry_run", "port": preferred_port}})
        actions.append(
            {
                "endpoints": {
                    "api_health": {"url": f"{base_url}/api/v1/health", "status": "skipped_dry_run"},
                    "healthz": {"url": f"{base_url}/api/v1/healthz", "status": "skipped_dry_run"},
                    "mcp_status": {"url": f"{base_url}/api/v1/mcp/status", "status": "skipped_dry_run"},
                }
            }
        )
        notes.append("dry-run only; skipping endpoint probes and server spawn.")
        result = {
            "command": "verify",
            "status": "ok",
            "facts": facts,
            "actions": actions,
            "notes": notes,
            "check_provider": bool(check_provider),
            "dry_run": True,
        }
        result["paths"] = {"env": str(env_path)}
        _emit(result, json_out)
        raise typer.Exit(0)
    probe = _probe_endpoint(base_url, "/api/v1/healthz")
    server_running = "status_code" in probe
    server_mode = "existing" if server_running else "spawned"
    server_port = preferred_port
    proc: subprocess.Popen | None = None

    if not server_running:
        if env_port:
            if not _port_available(preferred_port):
                facts.update({"server_mode": "unavailable", "server_port": preferred_port})
                result = {
                    "command": "verify",
                    "status": "error",
                    "facts": facts,
                    "actions": [{"server": {"port": preferred_port, "error": "port_in_use"}}],
                    "notes": ["TLDW_SERVER_PORT is in use; cannot start ephemeral server."],
                    "check_provider": bool(check_provider),
                    "dry_run": dry_run,
                }
                result["paths"] = {"env": str(env_path)}
                _emit(result, json_out)
                raise typer.Exit(2)
            server_port = preferred_port
        else:
            server_port = _pick_free_port()

        base_url = f"http://127.0.0.1:{server_port}"
        env.setdefault("DEFER_HEAVY_STARTUP", "true")
        proc = _start_ephemeral_server(server_port, env)

        ready = False
        for _ in range(20):
            time.sleep(0.5)
            ready_probe = _probe_endpoint(base_url, "/api/v1/healthz")
            if "status_code" in ready_probe:
                ready = True
                break
        if not ready:
            if proc:
                _stop_process(proc)
            facts.update({"server_mode": "unavailable", "server_port": server_port})
            result = {
                "command": "verify",
                "status": "error",
                "facts": facts,
                "actions": [{"server": {"port": server_port, "error": "startup_timeout"}}],
                "notes": ["Ephemeral server failed to start within timeout."],
                "check_provider": bool(check_provider),
                "dry_run": dry_run,
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2)

    facts.update({"server_mode": server_mode, "server_port": server_port})
    if proc:
        actions.append({"server": {"mode": "spawned", "port": server_port}})
    else:
        actions.append({"server": {"mode": "existing", "port": server_port}})

    endpoint_results = _check_endpoints(base_url)
    actions.append({"endpoints": endpoint_results})

    if proc:
        _stop_process(proc)

    status = "ok" if all(result.get("ok") for result in endpoint_results.values()) else "error"
    if status != "ok":
        notes.append("One or more endpoints failed checks.")
    result = {
        "command": "verify",
        "status": status,
        "facts": facts,
        "actions": actions,
        "notes": notes,
        "check_provider": bool(check_provider),
        "dry_run": dry_run,
    }
    result["paths"] = {"env": str(env_path)}
    _emit(result, json_out)
    if status != "ok":
        raise typer.Exit(2)


@app.command()
def providers(
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit deployment env file path"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    check_provider: bool = typer.Option(
        False, "--check-provider", help="Attempt provider checks (offline/mock in scaffold)"
    ),
    write_config: bool = typer.Option(
        False,
        "--write-config",
        help="Write provider keys to config.txt when set. Preview option names without printing configuration contents.",
    ),
):
    """Collect/store provider keys."""
    env_path = profile_utils.resolve_env_path(explicit_env_file=env_file)
    existing_env, uses_structured_postgres = _load_deployment_env(env_path)
    actions: list[dict[str, Any]] = []
    notes: list[str] = []
    env_updates: dict[str, str] = {}
    config_updates: dict[str, str] = {}
    provider_status: list[dict[str, Any]] = []

    for provider in _PROVIDER_SOURCES:
        value = None
        source = None
        used_key = None
        for env_key in provider["env_keys"]:
            env_value = os.getenv(env_key)
            if env_value:
                value = env_value
                source = "env"
                used_key = env_key
                break
        if value is None:
            for env_key in provider["env_keys"]:
                env_value = existing_env.get(env_key)
                if env_value:
                    value = env_value
                    source = "env_file"
                    used_key = env_key
                    break

        if value:
            provider_status.append(
                {
                    "provider": provider["name"],
                    "label": provider["label"],
                    "env_key": used_key,
                    "source": source,
                    "status": "found",
                }
            )
            if source == "env":
                env_updates[used_key] = value
            if write_config:
                config_updates[provider["config_key"]] = value
        else:
            provider_status.append(
                {
                    "provider": provider["name"],
                    "label": provider["label"],
                    "env_key": provider["env_keys"][0],
                    "status": "missing",
                }
            )

    actions.append({"providers": provider_status})

    if env_updates:
        try:
            env_result = env_utils.ensure_env(
                env_path, updates=env_updates, dry_run=dry_run, raw_values=uses_structured_postgres
            )
        except ValueError as exc:
            _emit(
                {
                    "command": "providers",
                    "status": "error",
                    "error": str(exc),
                    "actions": actions,
                    "dry_run": dry_run,
                    "notes": notes,
                    "paths": {"env": str(env_path)},
                },
                json_out,
            )
            raise typer.Exit(2) from exc
        actions.append({"set_env": env_utils.mask_env_values(env_updates)})
        if env_result.backup_path:
            actions.append({"backup": str(env_result.backup_path)})
    else:
        notes.append("No provider keys found in environment variables.")

    if write_config:
        from tldw_Server_API.app.core.config_paths import resolve_config_file

        config_path = resolve_config_file()
        config_content = config_path.read_bytes().decode("utf-8") if config_path.exists() else ""
        created = False
        if not config_path.exists():
            minimal = "[API]\n"
            if not dry_run:
                files_utils.atomic_write(config_path, minimal)
            config_content = minimal
            created = True

        masked_updates = {key: env_utils.mask_value(value) for key, value in config_updates.items()}
        try:
            updated_content, changed, changed_keys = _update_ini_section(config_content, "API", config_updates)
        except ValueError as exc:
            _emit(
                {
                    "command": "providers",
                    "status": "error",
                    "error": str(exc),
                    "actions": actions,
                    "dry_run": dry_run,
                    "notes": notes,
                    "paths": {"env": str(env_path), "config_txt": str(config_path)},
                },
                json_out,
            )
            raise typer.Exit(2) from exc
        config_action: dict[str, Any] = {
            "path": str(config_path),
            "created": created,
            "updated_keys": list(changed_keys),
        }
        if changed:
            if dry_run:
                config_action["status"] = "would_update"
                config_action["diff"] = "\n".join(f"Update [API] {key}" for key in changed_keys)
            else:
                backup_path = None
                if config_path.exists() and config_content:
                    backup_path = _timestamped_backup(config_path, config_content)
                files_utils.atomic_write(config_path, updated_content, newline="")
                config_action["status"] = "updated"
                if backup_path:
                    config_action["backup"] = str(backup_path)
        else:
            config_action["status"] = "unchanged"
        config_action["masked_values"] = masked_updates
        actions.append({"config_txt": config_action})

    should_check = check_provider or is_truthy(os.getenv("TLDW_CHECK_PROVIDER"))
    if should_check:
        checks = []
        for entry in provider_status:
            if entry.get("source"):
                checks.append({"provider": entry["provider"], "status": "skipped_offline"})
        actions.append({"provider_checks": checks})

    result = {
        "command": "providers",
        "status": "ok",
        "actions": actions,
        "dry_run": dry_run,
        "check_provider": bool(should_check),
        "notes": notes,
        "paths": {"env": str(env_path)},
    }
    _emit(result, json_out)


@app.command()
def db(
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit deployment env file path"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
):
    """Initialize/validate databases (Stage 3)."""
    env_path = profile_utils.resolve_env_path(explicit_env_file=env_file)
    notes: list[str] = []
    actions: list[dict[str, Any]] = []

    existing_env, uses_structured_postgres = _load_deployment_env(env_path)
    root = profile_utils.resolve_repo_root() or Path.cwd()
    auth_mode = existing_env.get("AUTH_MODE") or os.getenv("AUTH_MODE") or "single_user"
    db_url = _resolve_database_url(existing_env)

    if auth_mode == "multi_user":
        if not db_url:
            result = {
                "command": "db",
                "status": "error",
                "actions": [{"validate_database_url": {"present": False, "valid": False, "reason": "missing"}}],
                "notes": ["DATABASE_URL is required for multi_user mode."],
                "dry_run": dry_run,
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2)
        valid, reason = _validate_database_url(db_url)
        if not valid:
            result = {
                "command": "db",
                "status": "error",
                "actions": [{"validate_database_url": {"present": True, "valid": False, "reason": reason}}],
                "notes": [f"DATABASE_URL invalid for multi_user: {reason}"],
                "dry_run": dry_run,
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2)

    if not db_url:
        db_url = "sqlite:///./Databases/users.db"
        notes.append("DATABASE_URL not set; using default sqlite path for AuthNZ.")

    scheme = (urlsplit(db_url).scheme or "").split("+", 1)[0].lower()
    if scheme and scheme not in {"sqlite", "file", "postgres", "postgresql"}:
        result = {
            "command": "db",
            "status": "error",
            "actions": [
                {"validate_database_url": {"present": True, "valid": False, "reason": f"unsupported scheme '{scheme}'"}}
            ],
            "notes": [f"Unsupported DATABASE_URL scheme: {scheme}"],
            "dry_run": dry_run,
        }
        result["paths"] = {"env": str(env_path)}
        _emit(result, json_out)
        raise typer.Exit(2)

    if auth_mode == "multi_user" and uses_structured_postgres:
        actions.append({"postgres_check": {"status": "deferred_to_docker"}})
        _emit(
            {"command": "db", "status": "ok", "paths": {"env": str(env_path)}, "actions": actions, "dry_run": dry_run},
            json_out,
        )
        return

    try:
        fixed_id = existing_env.get("SINGLE_USER_FIXED_ID") or os.getenv("SINGLE_USER_FIXED_ID", "1")
        user_id = int(fixed_id)
        if user_id < 1:
            raise ValueError("SINGLE_USER_FIXED_ID must be a positive integer.")
        base_dir = _user_db_base_dir(root, existing_env)
    except (OSError, RuntimeError, ValueError) as exc:
        _emit(
            {
                "command": "db",
                "status": "error",
                "paths": {"env": str(env_path)},
                "dry_run": dry_run,
                "actions": [{"sqlite_structure": {"status": "error"}}],
                "notes": ["Check SINGLE_USER_FIXED_ID and USER_DB_BASE_DIR for this deployment."],
            },
            json_out,
        )
        raise typer.Exit(2) from exc
    if scheme in {"postgres", "postgresql"}:
        if dry_run:
            actions.append({"postgres_check": {"status": "skipped_dry_run"}})
        else:
            ok = asyncio.run(_check_postgres(db_url))
            actions.append({"postgres_check": {"status": "ok" if ok else "error"}})
            if not ok:
                _emit(
                    {
                        "command": "db",
                        "status": "error",
                        "paths": {"env": str(env_path)},
                        "actions": actions,
                        "notes": ["Postgres connection failed. Check the selected database settings."],
                        "dry_run": False,
                    },
                    json_out,
                )
                raise typer.Exit(2)
    else:
        auth_db_path = _resolve_sqlite_db_path(db_url, root)
        if auth_db_path is None:
            notes.append("AuthNZ sqlite path not resolved (maybe :memory:); skipping file creation.")
        elif dry_run:
            actions.append({"authnz_db": {"path": str(auth_db_path), "status": "would_create"}})
        else:
            try:
                created = _ensure_writable_file(auth_db_path)
                actions.append({"authnz_db": {"path": str(auth_db_path), "created": created}})
            except OSError as exc:
                result = {
                    "command": "db",
                    "status": "error",
                    "actions": [{"authnz_db": {"path": str(auth_db_path), "error": str(exc)}}],
                    "dry_run": dry_run,
                    "paths": {"env": str(env_path)},
                }
                _emit(result, json_out)
                raise typer.Exit(2) from exc

    sqlite_files: list[dict[str, Any]] = []
    if dry_run:
        user_dir = base_dir / str(user_id)
        db_paths = {
            "media": user_dir / "Media_DB_v2.db",
            "chacha": user_dir / "ChaChaNotes.db",
            "evaluations": user_dir / "evaluations" / "evaluations.db",
        }
    else:
        db_paths = _prepare_user_databases(base_dir, user_id)
        if not db_paths:
            _emit(
                {
                    "command": "db",
                    "status": "error",
                    "paths": {"env": str(env_path)},
                    "dry_run": False,
                    "actions": [{"sqlite_structure": {"status": "error", "user_id": str(user_id)}}],
                },
                json_out,
            )
            raise typer.Exit(2)
    db_paths["evaluations_shared"] = root / "Databases" / "evaluations.db"
    for name, path in db_paths.items():
        if dry_run:
            sqlite_files.append({"name": name, "path": str(path), "status": "would_create"})
            continue
        try:
            created = _ensure_writable_file(path)
            sqlite_files.append({"name": name, "path": str(path), "created": created})
        except OSError as exc:
            result = {
                "command": "db",
                "status": "error",
                "actions": [{"sqlite_db": {"name": name, "path": str(path), "error": str(exc)}}],
                "dry_run": dry_run,
            }
            result["paths"] = {"env": str(env_path)}
            _emit(result, json_out)
            raise typer.Exit(2) from exc

    actions.append({"sqlite_files": sqlite_files})
    result = {"command": "db", "status": "ok", "actions": actions, "notes": notes, "dry_run": dry_run}
    result["paths"] = {"env": str(env_path)}
    _emit(result, json_out)


@app.command()
def mcp(
    action: str = typer.Argument("add", metavar="[add|remove]", help="Add or remove MCP client configs"),
    clients: list[str] = typer.Option(None, "--client", "-c", help="Client(s) to configure"),
    config_path: Path | None = typer.Option(None, "--config-path", help="Override config path (single client)"),
    server_url: str | None = typer.Option(None, "--server-url", help="MCP server URL"),
    api_key: str | None = typer.Option(None, "--api-key", help="Write this API key into the MCP client config"),
    api_key_env: str | None = typer.Option(
        None, "--api-key-env", help="Write an environment-variable reference as the API key"
    ),
    verify: bool = typer.Option(False, "--verify", help="Verify MCP URL and credentials after writing config"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    yes: bool = typer.Option(False, "--yes", "--no-input", help="Assume 'yes' for prompts (non-interactive)"),
):
    """Install/remove MCP client config."""
    action = action.lower().strip()
    if action not in {"add", "remove"}:
        typer.echo("Invalid action. Use add or remove.")
        raise typer.Exit(2)

    requested = clients or list(_MCP_CLIENTS.keys())
    normalized: list[str] = []
    for client in requested:
        key = client.lower().strip()
        if key not in _MCP_CLIENTS:
            typer.echo(f"Unknown client '{client}'. Supported: {', '.join(sorted(_MCP_CLIENTS.keys()))}")
            raise typer.Exit(2)
        normalized.append(key)

    if config_path and len(normalized) != 1:
        typer.echo("--config-path requires a single --client selection.")
        raise typer.Exit(2)

    api_key = api_key.strip() if isinstance(api_key, str) else None
    api_key_env = api_key_env.strip() if isinstance(api_key_env, str) else None
    if api_key and api_key_env:
        typer.echo("Use either --api-key or --api-key-env, not both.")
        raise typer.Exit(2)
    if api_key_env and not api_key_env.replace("_", "").isalnum():
        typer.echo("--api-key-env must be an environment variable name.")
        raise typer.Exit(2)

    server_url = server_url or os.getenv("TLDW_MCP_URL") or _DEFAULT_MCP_URL
    transport = "websocket" if server_url.startswith("ws") else "http"
    header_api_key = "YOUR_API_KEY"
    verify_api_key: str | None = None
    credential_source = "placeholder"
    if api_key:
        header_api_key = api_key
        verify_api_key = api_key
        credential_source = "api_key"
    elif api_key_env:
        header_api_key = f"${{{api_key_env}}}"
        verify_api_key = os.getenv(api_key_env)
        credential_source = "api_key_env"

    entry = {
        "url": server_url,
        "transport": transport,
        "headers": {"X-API-KEY": header_api_key},
    }

    if action == "remove" and not yes:
        if sys.stdin.isatty():
            if not typer.confirm("Remove MCP config from selected clients?", default=False):
                actions = []
                for client in normalized:
                    actions.append(
                        {
                            "mcp_client": {
                                "client": client,
                                "label": _MCP_CLIENTS[client]["label"],
                                "status": "skipped",
                                "reason": "cancelled",
                            }
                        }
                    )
                result = {"command": "mcp", "status": "ok", "actions": actions, "dry_run": dry_run}
                _emit(result, json_out)
                return
        else:
            actions = []
            for client in normalized:
                actions.append(
                    {
                        "mcp_client": {
                            "client": client,
                            "label": _MCP_CLIENTS[client]["label"],
                            "status": "skipped_non_interactive",
                        }
                    }
                )
            result = {"command": "mcp", "status": "ok", "actions": actions, "dry_run": dry_run}
            _emit(result, json_out)
            return

    actions: list[dict[str, Any]] = []
    for client in normalized:
        label = _MCP_CLIENTS[client]["label"]
        if config_path:
            candidate_path = config_path.expanduser().resolve()
            detected = True
        else:
            candidates = _resolve_mcp_candidate_paths(client)
            candidate_path = candidates[0] if candidates else Path.cwd() / f"{client}_settings.json"
            detected = any(path.exists() or path.parent.exists() for path in candidates)

        if not detected and not config_path:
            actions.append(
                {
                    "mcp_client": {
                        "client": client,
                        "label": label,
                        "path": str(candidate_path),
                        "status": "not_found",
                    }
                }
            )
            continue

        if action == "remove" and not candidate_path.exists():
            actions.append(
                {
                    "mcp_client": {
                        "client": client,
                        "label": label,
                        "path": str(candidate_path),
                        "status": "missing",
                    }
                }
            )
            continue

        try:
            data, raw = _load_json_file(candidate_path)
        except _WIZARD_NONCRITICAL_EXCEPTIONS as exc:
            actions.append(
                {
                    "mcp_client": {
                        "client": client,
                        "label": label,
                        "path": str(candidate_path),
                        "status": "error",
                        "error": str(exc),
                    }
                }
            )
            continue

        mcp_servers = data.get("mcpServers")
        if mcp_servers is None:
            mcp_servers = {}
        if not isinstance(mcp_servers, dict):
            actions.append(
                {
                    "mcp_client": {
                        "client": client,
                        "label": label,
                        "path": str(candidate_path),
                        "status": "error",
                        "error": "mcpServers must be a JSON object",
                    }
                }
            )
            continue

        changed = False
        status = "unchanged"

        if action == "add":
            existing = mcp_servers.get(_MCP_SERVER_NAME)
            if existing != entry:
                mcp_servers[_MCP_SERVER_NAME] = entry
                data["mcpServers"] = mcp_servers
                changed = True
                status = "updated" if candidate_path.exists() else "created"
        else:
            if _MCP_SERVER_NAME in mcp_servers:
                mcp_servers.pop(_MCP_SERVER_NAME, None)
                if mcp_servers:
                    data["mcpServers"] = mcp_servers
                else:
                    data.pop("mcpServers", None)
                changed = True
                status = "updated"

        new_content = _render_json(data)
        client_action: dict[str, Any] = {
            "client": client,
            "label": label,
            "path": str(candidate_path),
            "status": status,
        }
        if action == "add":
            client_action["credential_source"] = credential_source
            if credential_source == "placeholder":
                client_action["readiness"] = "configured_but_not_ready"
                client_action["message"] = (
                    f"{label} configured but not ready: add an API key in {candidate_path} "
                    "or rerun with --api-key/--api-key-env."
                )
                client_action["next_action"] = "Provide SINGLE_USER_API_KEY or another valid MCP API key."
            else:
                client_action["readiness"] = "configured_pending_check"
                client_action["message"] = "Configured; run --verify to check server and credential readiness."
        if changed:
            if dry_run:
                # Describe only the requested change, never old client data or endpoint URLs.
                if action == "remove":
                    client_action["diff"] = f"Remove {_MCP_SERVER_NAME}"
                else:
                    reference = "<provided-api-key>" if api_key else header_api_key
                    client_action["diff"] = f"Set {_MCP_SERVER_NAME} ({transport}) with {reference}"
            else:
                backup_path = None
                if candidate_path.exists() and raw:
                    backup_path = _timestamped_backup(candidate_path, raw)
                candidate_path.parent.mkdir(parents=True, exist_ok=True)
                files_utils.atomic_write(candidate_path, new_content)
                if backup_path:
                    client_action["backup"] = str(backup_path)
        if action == "add" and verify:
            verification = _verify_mcp_client_readiness(server_url, verify_api_key)
            client_action["verification"] = verification
            client_action["readiness"] = verification.get("status", "verification_failed")
            if verification.get("message"):
                client_action["message"] = verification["message"]
            if verification.get("next_action"):
                client_action["next_action"] = verification["next_action"]
        actions.append({"mcp_client": client_action})

    result = {"command": "mcp", "status": "ok", "actions": actions, "dry_run": dry_run}
    _emit(result, json_out)


@app.command()
def format(
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
):
    """Run available Black and Ruff tools on changed Python files from the Git root.

    Checked files passed all available tools. Formatted files changed on disk.
    A dry run lists eligible files without running the tools.
    """
    base = Path.cwd()
    summary = format_utils.FormatResult()
    notes = []
    if git_utils.is_git_repo(base):
        try:
            summary = format_utils.maybe_format(git_utils.changed_or_untracked_files(base), dry_run=dry_run)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
            summary.error = f"git status exited {exc.returncode}: {detail}".rstrip(": ")
        except OSError as exc:
            summary.error = str(exc)
    else:
        notes.append("Formatting skipped outside a Git root.")
    failed = bool(summary.error or summary.failed)
    result = {
        "command": "format",
        "status": "error" if failed else "ok",
        "actions": asdict(summary),
        "dry_run": dry_run,
        "notes": notes,
    }
    _emit(result, json_out)
    if failed:
        raise typer.Exit(1)


@app.command()
def doctor(
    env_file: Path | None = typer.Option(None, "--env-file", help="Explicit deployment env file path"),
    json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview actions without writing"),
    yes: bool = typer.Option(False, "--yes", "--no-input", help="Assume 'yes' for prompts (non-interactive)"),
):
    """Detect issues and propose/apply fixes (scaffold)."""
    facts = {
        "ffmpeg": detect_utils.has_ffmpeg(),
        "git": git_utils.is_git_repo(Path.cwd()),
    }
    actions: list[dict[str, Any]] = []
    notes: list[str] = []
    had_error = False

    apply_fixes = False
    if dry_run:
        apply_fixes = False
    elif yes:
        apply_fixes = True
    elif sys.stdin.isatty():
        apply_fixes = typer.confirm("Apply recommended fixes?", default=False)
    else:
        notes.append("Non-interactive session; use --yes to apply fixes.")

    env_path = profile_utils.resolve_env_path(explicit_env_file=env_file)
    existing_env, uses_structured_postgres = _load_deployment_env(env_path)
    env_exists = env_path.exists()
    updates: dict[str, str] = {}
    env_action: dict[str, Any] = {"path": str(env_path), "status": "ok"}
    missing_keys: list[str] = []

    auth_mode = existing_env.get("AUTH_MODE") or os.getenv("AUTH_MODE")
    if not auth_mode:
        auth_mode = "single_user"
        missing_keys.append("AUTH_MODE")
        updates["AUTH_MODE"] = auth_mode
    else:
        if "AUTH_MODE" not in existing_env and os.getenv("AUTH_MODE"):
            updates["AUTH_MODE"] = auth_mode

    if auth_mode == "single_user":
        existing_key = (
            existing_env.get("SINGLE_USER_API_KEY")
            or existing_env.get("API_KEY")
            or os.getenv("SINGLE_USER_API_KEY")
            or os.getenv("API_KEY")
        )
        if not existing_key:
            missing_keys.append("SINGLE_USER_API_KEY")
            updates["SINGLE_USER_API_KEY"] = env_utils.generate_single_user_api_key()
        else:
            if "SINGLE_USER_API_KEY" not in existing_env and os.getenv("SINGLE_USER_API_KEY"):
                updates["SINGLE_USER_API_KEY"] = existing_key
    elif auth_mode == "multi_user":
        db_url = _resolve_database_url(existing_env)
        if not db_url:
            actions.append({"validate_database_url": {"present": False, "valid": False, "reason": "missing"}})
        else:
            valid, reason = _validate_database_url(db_url)
            actions.append({"validate_database_url": {"present": True, "valid": valid, "reason": reason or None}})
            if valid and "DATABASE_URL" not in existing_env and not uses_structured_postgres:
                updates["DATABASE_URL"] = db_url

    if not env_exists:
        env_action["status"] = "missing"
    if missing_keys:
        env_action["missing_keys"] = missing_keys

    port_raw = existing_env.get("TLDW_SERVER_PORT") or os.getenv("TLDW_SERVER_PORT")
    port = int(port_raw) if port_raw and port_raw.isdigit() else 8000
    if not _port_available(port):
        suggested = _pick_free_port()
        actions.append({"port": {"status": "in_use", "port": port, "suggested_port": suggested}})
        updates["TLDW_SERVER_PORT"] = str(suggested)

    if updates:
        masked = env_utils.mask_env_values(updates)
        if apply_fixes:
            try:
                env_result = env_utils.ensure_env(
                    env_path, updates=updates, dry_run=False, raw_values=uses_structured_postgres
                )
                env_action["status"] = "created" if env_result.created else "updated"
                actions.append({"set_env": masked})
                if env_result.backup_path:
                    actions.append({"backup": str(env_result.backup_path)})
            except _WIZARD_NONCRITICAL_EXCEPTIONS as exc:
                env_action["status"] = "error"
                env_action["error"] = str(exc)
                had_error = True
        else:
            env_action["status"] = "would_update" if dry_run else "recommended"
            actions.append({"set_env": masked})

    if env_action.get("status") != "ok":
        actions.append({"env": env_action})

    gitignore_path = (profile_utils.resolve_repo_root() or Path.cwd()) / ".gitignore"
    desired_entries = _ENV_GITIGNORE_ENTRIES
    existing_lines = gitignore_path.read_text(encoding="utf-8").splitlines() if gitignore_path.exists() else []
    existing_set = {line.strip() for line in existing_lines if line.strip()}
    missing_entries = [entry for entry in desired_entries if entry not in existing_set]
    if missing_entries:
        git_action = {"path": str(gitignore_path), "missing": missing_entries}
        if apply_fixes:
            try:
                files_utils.ensure_gitignore(gitignore_path, entries=desired_entries)
                git_action["status"] = "updated"
            except _WIZARD_NONCRITICAL_EXCEPTIONS as exc:
                git_action["status"] = "error"
                git_action["error"] = str(exc)
                had_error = True
        else:
            git_action["status"] = "would_update" if dry_run else "recommended"
        actions.append({"gitignore": git_action})

    if not facts["ffmpeg"]:
        actions.append(
            {
                "ffmpeg": {
                    "status": "missing",
                    "hint": "Install via brew/apt/choco or set PATH to ffmpeg.",
                }
            }
        )

    status = "error" if had_error else "ok"
    result = {
        "command": "doctor",
        "status": status,
        "facts": facts,
        "actions": actions,
        "dry_run": dry_run,
        "notes": notes,
    }
    result["paths"] = {"env": str(env_path)}
    _emit(result, json_out)
    if had_error:
        raise typer.Exit(2)


def main() -> None:
    """Console script entry point for tldw-setup."""
    app()


if __name__ == "__main__":  # pragma: no cover - script mode
    main()
