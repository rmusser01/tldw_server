"""Explicit hosted-only UAT390/391 driver; imports application code only in children.

The two original Playwright journeys run unchanged. PostgreSQL provisioning is
owned by the official pytest plugin, including its restricted-role teardown.
Only the final content-free capsule is suitable for artifact publication.
"""

from __future__ import annotations

import base64
import configparser
import hashlib
import http.client
import importlib.metadata
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlsplit

SOURCE_SHA = "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
QUALIFICATION_BRANCH = "codex/uat390-391-controlled-qualification-20261203"
MODEL = "gpt-4.1-mini"
API_KEY = "THIS-IS-A-SECURE-KEY-123-UAT"
PROVIDER_KEY = "sk-uat-mock-openai"
CASES = {
    "ingest-search-chat.spec.ts": (
        "Ingest -> Search -> Chat journey",
        "retains the exact owned Rowan source through cited QA, Chat and reload",
        360_000,
    ),
    "notes-flashcards.spec.ts": (
        "Notes -> Flashcards journey",
        "save five sourced generated cards and persist five Easy reviews",
        300_000,
    ),
}
STATE: dict = {"qualified": False, "phases": []}
OTEL_CONSTRAINT = b"opentelemetry-api>=1.44.0,<1.46.0\n"
OTEL_CONSTRAINT_SHA256 = hashlib.sha256(OTEL_CONSTRAINT).hexdigest()
RELEASE_VERSION = r"(?:0|[1-9][0-9]{0,3})(?:\.(?:0|[1-9][0-9]{0,3})){2}"
CHAT_STREAM_MODES = {
    "chat/ci-rowan-facts.json": True,
    "chat/ci-rowan-price-rewrite.json": False,
    "chat/ci-rowan-price.json": True,
    "chat/ci-biology-cards.json": False,
    "chat/ci-biology-supported.json": False,
}
CHAT_RESPONSES = set(CHAT_STREAM_MODES)
DIAGNOSTIC_PHASES = {
    "source-admission",
    "official-provision",
    "profile",
    "provider-readiness",
    "auth-initialize",
    "backend-readiness",
    "backend-engine",
    "frontend-readiness",
    "browser-run",
    "browser-report",
    "journey-evidence",
    "provider-validation",
    "engine-probe",
    "cleanup",
    "source-final",
    "cleanup-validation",
}
COMMAND_FAILURE_GUARDS = {
    "Shared PostgreSQL content backend missing": "shared-content-backend-missing",
    "A journey store silently used another engine": "journey-store-engine-mismatch",
    "Ingested media was not present in the declared engine": "media-readback-missing",
    "Source Note was not present in the declared engine": "note-readback-missing",
    "Conversation was not present in the declared engine": "conversation-readback-missing",
    "Saved card was not present in the declared engine": "card-readback-missing",
    "Completed review session was not present in the declared engine": "review-session-readback-missing",
    "Jobs used an unintended engine": "jobs-engine-mismatch",
    "AuthNZ used an unintended engine": "authnz-engine-mismatch",
}
COMMAND_EXCEPTION_CLASSES = {
    "AssertionError",
    "ConnectionError",
    "FileNotFoundError",
    "ImportError",
    "KeyError",
    "ModuleNotFoundError",
    "OSError",
    "PermissionError",
    "RuntimeError",
    "TimeoutError",
    "TypeError",
    "ValueError",
    "asyncpg.exceptions.DeadlockDetectedError",
    "psycopg.errors.DeadlockDetected",
    "psycopg.OperationalError",
    "sqlite3.OperationalError",
}


def mark_phase(phase: str) -> None:
    """Retain only a closed execution label, including before a validator can fail."""
    if phase not in DIAGNOSTIC_PHASES:
        raise ValueError("Unknown diagnostic phase")
    STATE["diagnosticPhase"] = phase
    STATE.setdefault("diagnosticPhases", []).append(phase)


def record_backend_engine(value) -> None:
    """Retain the observed engine label without copying an arbitrary health response."""
    STATE["backendEngine"] = value if value in ("sqlite", "postgresql") else "unknown"


def require_run_context(event: str, ref: str, attempt: str) -> None:
    """Refuse unowned events/refs and reruns before provisioning any runtime."""
    if (event, ref, attempt) != ("push", f"refs/heads/{QUALIFICATION_BRANCH}", "1"):
        raise ValueError("Only the original dedicated-branch push is admitted")


def validate_source_state(head: str, dirty: str) -> None:
    """Reject a different commit or tracked source changes."""
    if head.strip() != SOURCE_SHA or dirty.strip():
        raise ValueError("Frozen application source is not clean at the approved commit")


def validate_report(report: dict, frontend: Path) -> list[dict]:
    """Require exactly the two original positive, first-attempt journeys."""
    if report.get("errors") or report.get("stats") is None:
        raise ValueError("Missing report statistics or global browser errors")
    stats = report["stats"]
    if [stats.get(k) for k in ("expected", "skipped", "unexpected", "flaky")] != [2, 0, 0, 0]:
        raise ValueError("Browser statistics do not describe two positive cases")
    root = Path(report.get("config", {}).get("rootDir", "")).resolve()
    rows = []

    def visit(suite: dict, parents: tuple = ()) -> None:
        titles = (*parents, suite.get("title", ""))
        for spec in suite.get("specs", []):
            file = (root / spec.get("file", "")).resolve()
            contract = CASES.get(file.name)
            if not contract or file != (frontend / "e2e/workflows/journeys" / file.name).resolve():
                raise ValueError("Unexpected journey file")
            describe, title, budget = contract
            if describe not in titles or spec.get("title") != title or spec.get("ok") is not True:
                raise ValueError("Unexpected or nonpositive journey identity")
            for case in spec.get("tests", []):
                results = case.get("results", [])
                if (
                    case.get("projectName") != "journeys"
                    or case.get("expectedStatus") != "passed"
                    or case.get("status") != "expected"
                    or len(results) != 1
                    or any(a.get("type") in {"skip", "fixme", "fail"} for a in case.get("annotations", []))
                ):
                    raise ValueError("Skipped, expected-failing, retried or wrong-project journey")
                result = results[0]
                if (
                    result.get("status") != "passed"
                    or result.get("retry") != 0
                    or result.get("errors")
                    or not 0 <= result.get("duration", -1) <= budget
                ):
                    raise ValueError("Incomplete, failed or over-budget journey")
                rows.append({"file": file.name, "title": title, "result": result})
        for child in suite.get("suites", []):
            visit(child, titles)

    for suite in report.get("suites", []):
        visit(suite)
    if Counter(row["file"] for row in rows) != Counter(CASES.keys()):
        raise ValueError("Missing or duplicated original journey")
    return rows


def provider_histogram(events: list[dict]) -> dict:
    """Publish closed counters, never request/model text or an unknown response path."""
    chat, embeddings, chat_streams = Counter(), Counter(), {}
    unknown = errors = foreign_models = 0
    for event in events:
        endpoint, response = event.get("endpoint"), event.get("response")
        errors += bool(event.get("error"))
        if endpoint == "chat_completions":
            label = response if isinstance(response, str) and response in CHAT_RESPONSES else "unowned"
            chat[label] += 1
            foreign_models += event.get("model") != MODEL
            stream = event.get("stream")
            mode = "streaming" if stream is True else "nonStreaming" if stream is False else "invalid"
            chat_streams.setdefault(label, Counter())[mode] += 1
        elif endpoint == "embeddings":
            embeddings["configuredDefault" if response == "embeddings/default.json" else "unowned"] += 1
        else:
            unknown += 1
    return {
        "chat": dict(chat),
        "embeddings": dict(embeddings),
        "factsStreams": dict(chat_streams.get("chat/ci-rowan-facts.json", {})),
        "chatStreams": {label: dict(modes) for label, modes in chat_streams.items()},
        "unknown": unknown,
        "errors": errors,
        "foreignChatModels": foreign_models,
    }


def validate_provider_events(events: list[dict]) -> dict:
    """Keep exact owned chat operations separate from configured embedding calls."""
    if any(
        event.get("error")
        or event.get("endpoint") not in {"chat_completions", "embeddings"}
        or (event["endpoint"] == "embeddings" and event.get("response") != "embeddings/default.json")
        for event in events
    ):
        raise ValueError("Provider used an unknown endpoint or failed operation")
    chat = [event for event in events if event["endpoint"] == "chat_completions"]
    if any(e.get("model") != MODEL or e.get("response") not in CHAT_RESPONSES for e in chat):
        raise ValueError("Provider used a default, foreign model or failed operation")
    counts = Counter(e["response"] for e in chat)
    expected = {
        "chat/ci-rowan-facts.json": 2,
        "chat/ci-rowan-price-rewrite.json": 1,
        "chat/ci-rowan-price.json": 1,
        "chat/ci-biology-cards.json": 1,
    }
    if any(counts[name] != count for name, count in expected.items()):
        raise ValueError("Missing or duplicated owned provider operations")
    for event in chat:
        if event.get("stream") is not CHAT_STREAM_MODES[event["response"]]:
            if event["response"] == "chat/ci-rowan-facts.json":
                raise ValueError("Missing actual streaming QA or Chat provider dispatch")
            raise ValueError("Unexpected fixture chat stream mode")
    return dict(counts)


def audit_provider_events(events: list[dict]) -> None:
    """Keep bounded counts even when strict validation rejects the observed calls."""
    STATE.pop("providerOperations", None)
    STATE["providerHistogram"] = provider_histogram(events)
    STATE["providerOperations"] = validate_provider_events(events)


def child_env(parent: dict, home: Path) -> dict[str, str]:
    """Pass no inherited provider, database, pytest or cloud credentials."""
    env = {k: parent[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if k in parent}
    env.update(
        HOME=str(home),
        TMPDIR=str(home),
        PYTHONDONTWRITEBYTECODE="1",
        AUTO_DOWNLOAD_MODELS="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(home / "hf"),
        TORCH_HOME=str(home / "torch"),
        XDG_CACHE_HOME=str(home / "cache"),
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def postgres_cell_env(cfg) -> dict[str, str]:
    """Give runtime children only the official fixture's restricted PostgreSQL role."""
    dsn = (
        f"postgresql://{quote(cfg.pg_user, safe='')}:{quote(cfg.pg_password, safe='')}"
        f"@{cfg.pg_host}:{cfg.pg_port}/{quote(cfg.pg_database, safe='')}"
    )
    return {
        "DATABASE_URL": dsn,
        "TLDW_USER_DB_BACKEND": "postgresql",
        "TLDW_CONTENT_DB_BACKEND": "postgresql",
        "CONTENT_DB_MODE": "postgres",
        "TLDW_CONTENT_PG_DSN": dsn,
        "JOBS_DB_URL": dsn,
    }


def validate_cleanup(records: list[dict]) -> None:
    """A forced kill, unreaped child or live process group invalidates evidence."""
    if not records or any(
        r.get("returncode") not in (0, -signal.SIGTERM)
        or r.get("escalated") is not False
        or r.get("groupGone") is not True
        or r.get("unexpectedExit") is True
        for r in records
    ):
        raise ValueError("Owned runtime cleanup did not complete gracefully")


def is_qualified(state: dict, exitstatus: int) -> bool:
    """Keep fixture teardown and runtime cleanup in the final acceptance boundary."""
    if "commandFailure" in state:
        return False
    compatibility = state.get("runtimeCompatibility")
    runtime = state.get("runtime", {})
    if (
        not runtime_compatible(compatibility)
        or not isinstance(runtime, dict)
        or runtime.get("opentelemetry-api") != compatibility["api"]
        or runtime.get("opentelemetry-sdk") != compatibility["sdk"]
    ):
        return False
    try:
        validate_cleanup(state.get("cleanup", []))
    except ValueError:
        return False
    if state.get("cell") == "pg-single" and state.get("pgFixture") != {
        "adminFailures": 0,
        "dropCalls": 1,
        "dropReturned": 1,
    }:
        return False
    phases = state.get("phases", [])
    return (
        exitstatus == 0
        and len(phases) == 3
        and {row.get("phase") for row in phases} == {"setup", "call", "teardown"}
        and all(row.get("outcome") == "passed" and row.get("xfail") is False for row in phases)
        and all(state.get(key) is True for key in ("browserQualified", "sourceCleanBefore", "sourceCleanAfter"))
    )


def runtime_compatible(receipt) -> bool:
    """Require proved initial constraints and matching stable API/SDK releases."""
    if not isinstance(receipt, dict) or set(receipt) != {
        "api",
        "sdk",
        "constraintSha256",
        "constraintApplied",
        "compatible",
    }:
        return False
    api = receipt["api"]
    return (
        isinstance(api, str)
        and re.fullmatch(RELEASE_VERSION, api) is not None
        and (1, 44, 0) <= tuple(map(int, api.split("."))) < (1, 46, 0)
        and receipt["sdk"] == api
        and receipt["constraintSha256"] == OTEL_CONSTRAINT_SHA256
        and receipt["constraintApplied"] is True
        and receipt["compatible"] is True
    )


def record_runtime_compatibility(constraint_path: Path) -> None:
    """Read bounded metadata only, before any official fixture/runtime provision."""
    receipt = {
        "api": "missing",
        "sdk": "missing",
        "constraintSha256": "missing",
        "constraintApplied": False,
        "compatible": False,
    }
    STATE["runtimeCompatibility"] = receipt
    runtime = STATE.setdefault("runtime", {})
    for key, distribution in (("api", "opentelemetry-api"), ("sdk", "opentelemetry-sdk")):
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = "missing"
        closed = version if isinstance(version, str) and re.fullmatch(RELEASE_VERSION, version) else "invalid"
        receipt[key] = "missing" if version == "missing" else closed
        runtime[distribution] = receipt[key]
    try:
        with constraint_path.open("rb") as stream:
            content = stream.read(len(OTEL_CONSTRAINT) + 1)
        receipt["constraintSha256"] = hashlib.sha256(content).hexdigest() if content == OTEL_CONSTRAINT else "invalid"
    except OSError:
        receipt["constraintSha256"] = "unreadable"
    receipt["constraintApplied"] = all(
        os.environ.get(name) == str(constraint_path.resolve()) for name in ("UV_CONSTRAINT", "PIP_CONSTRAINT")
    )
    receipt["compatible"] = runtime_compatible({**receipt, "compatible": True})
    if not receipt["compatible"]:
        raise ValueError("Incompatible FastAPI OpenTelemetry runtime")


def observe_pg_cleanup(request, module) -> None:
    """Observe swallowed fixture errors without changing provisioning or SQL."""
    original_connect, original_drop = module._connect_admin, module._drop_database
    counters = {"adminFailures": 0, "dropCalls": 0, "dropReturned": 0}
    STATE["pgFixture"] = counters

    def connect(*args, **kwargs):
        returned = False
        try:
            result = original_connect(*args, **kwargs)
            returned = True
            return result
        finally:
            if not returned:
                counters["adminFailures"] += 1

    def drop(*args, **kwargs):
        counters["dropCalls"] += 1
        result = original_drop(*args, **kwargs)
        counters["dropReturned"] += 1
        return result

    def restore():
        module._connect_admin, module._drop_database = original_connect, original_drop

    module._connect_admin, module._drop_database = connect, drop
    # Register before resolving PG fixtures: their finalizers run before restore.
    request.addfinalizer(restore)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2), encoding="utf-8")
    path.chmod(0o600)


def classify_command_failure(stderr: bytes) -> dict[str, str]:
    """Map only the final exception in a bounded stderr tail to closed labels."""
    lines = [line for line in stderr[-4096:].decode("utf-8", errors="replace").splitlines() if line]
    exception, separator, message = (lines[-1] if lines else "").partition(": ")
    return {
        "guard": (
            COMMAND_FAILURE_GUARDS.get(message, "unclassified")
            if exception == "ValueError" and separator
            else "unclassified"
        ),
        "exceptionClass": (exception.rsplit(".", 1)[-1] if exception in COMMAND_EXCEPTION_CLASSES else "unclassified"),
    }


def command(args: list[str], *, cwd: Path, env: dict, timeout: int = 120) -> str:
    """Run bounded setup without retaining child output in public evidence."""
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        STATE["commandFailure"] = classify_command_failure(result.stderr)
        raise ValueError("Owned setup/probe command failed")
    return result.stdout.decode("utf-8")


def check_source(source: Path) -> None:
    env = {"PATH": os.environ["PATH"]}
    head = command(["git", "rev-parse", "HEAD"], cwd=source, env=env)
    status = command(["git", "status", "--porcelain", "--untracked-files=all"], cwd=source, env=env)
    dirty = "\n".join(line for line in status.splitlines() if not line[3:].startswith(".uat390-391-diagnostic/"))
    validate_source_state(head, dirty)


def readiness_target(url: str) -> tuple[str, int, str]:
    """Readiness is an explicit loopback HTTP operation, without redirects."""
    target = urlsplit(url)
    if (
        target.scheme != "http"
        or target.hostname not in {"127.0.0.1", "localhost"}
        or target.username is not None
        or target.password is not None
        or target.fragment
    ):
        raise ValueError("Readiness must address an owned loopback HTTP server")
    return target.hostname, target.port or 80, target.path or "/"


def wait_ready(url: str, process: subprocess.Popen, key: str) -> dict:
    """Only wait for a newly owned process; never reuse an unrelated listener."""
    deadline = time.monotonic() + 180
    host, port, path = readiness_target(url)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise ValueError("Owned server exited before readiness")
        try:
            connection = http.client.HTTPConnection(host, port, timeout=2)
            try:
                connection.request("GET", path, headers={"X-API-KEY": key, "Authorization": f"Bearer {key}"})
                response = connection.getresponse()
                body = response.read(1024 * 1024)
                if not 200 <= response.status < 300:
                    raise ValueError("Owned server is not ready")
            finally:
                connection.close()
            try:
                return json.loads(body)
            except json.JSONDecodeError:
                return {}
        except (OSError, ValueError, http.client.HTTPException):
            time.sleep(0.25)
    raise ValueError("Owned server readiness timed out")


def stop_owned(process: subprocess.Popen, *, expected_running: bool = True) -> dict:
    """Reap the exact owned process group and make escalation visible."""
    escalated = False
    running = process.poll() is None
    unexpected_exit = expected_running and not running
    if running:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        escalated = True
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)
    try:
        os.killpg(process.pid, 0)
        gone = False
    except ProcessLookupError:
        gone = True
    if not gone:
        escalated = True
        os.killpg(process.pid, signal.SIGKILL)
    return {
        "returncode": process.returncode,
        "escalated": escalated,
        "groupGone": gone,
        "unexpectedExit": unexpected_exit,
    }


def attachment(row: dict, name: str, output: Path) -> dict:
    matches = [a for a in row["result"].get("attachments", []) if a.get("name") == name]
    if len(matches) != 1:
        raise ValueError("Required journey evidence is missing or duplicated")
    item = matches[0]
    if "body" in item:
        data = base64.b64decode(item["body"], validate=True)
    else:
        path = Path(item["path"]).resolve()
        if not path.is_relative_to(output.resolve()):
            raise ValueError("Evidence attachment escaped its owned output directory")
        data = path.read_bytes()
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("Journey evidence exceeded the bounded size")
    return json.loads(data)


def provider_main() -> None:
    """Observe the unchanged mock matcher; never replace its request or result."""
    from mock_openai.config import ResponseConfig
    from mock_openai.server import get_config_instance, main

    original = ResponseConfig.find_matching_response
    counter = Path(os.environ["UAT_PROVIDER_COUNTER"])

    def observed(self, request_data):
        endpoints = [name for name, configured in get_config_instance().responses.items() if configured is self]
        endpoint = (
            endpoints[0] if len(endpoints) == 1 and endpoints[0] in {"chat_completions", "embeddings"} else "unknown"
        )
        event = {
            "endpoint": endpoint,
            "model": request_data.get("model"),
            "stream": bool(request_data.get("stream")),
            "response": None,
        }
        try:
            result = original(self, request_data)
            event["response"] = result
            return result
        except Exception:
            event["error"] = True
            raise
        finally:
            with counter.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")

    ResponseConfig.find_matching_response = observed
    sys.argv = [
        sys.argv[0],
        "--config",
        os.environ["UAT_PROVIDER_CONFIG"],
        "--host",
        "127.0.0.1",
        "--port",
        os.environ["UAT_PROVIDER_PORT"],
    ]
    main()


def probe_main(evidence_path: Path, result_path: Path) -> None:
    """Read actual journey IDs through public DB abstractions; no operator SQL."""
    import asyncio

    from tldw_Server_API.app.core.AuthNZ.database import get_db_pool
    from tldw_Server_API.app.core.Character_Chat.chacha_db_provider import (
        create_and_prepare_chacha_db,
        tenant_client_id,
    )
    from tldw_Server_API.app.core.DB_Management import DB_Manager
    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.media_db.api import get_full_media_details
    from tldw_Server_API.app.core.DB_Management.media_db.runtime.factory import assert_postgres_role_cannot_bypass_rls
    from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
    from tldw_Server_API.app.core.Jobs.manager import JobManager

    with scoped_context(user_id=1, is_admin=False):
        evidence = json.loads(evidence_path.read_text())
        pg = os.environ["TLDW_CONTENT_DB_BACKEND"] == "postgresql"
        expected = BackendType.POSTGRESQL if pg else BackendType.SQLITE
        DB_Manager.validate_postgres_content_backend()
        shared = DB_Manager.get_content_backend_instance()
        if pg:
            if shared is None or shared.backend_type != expected:
                raise ValueError("Shared PostgreSQL content backend missing")
            assert_postgres_role_cannot_bypass_rls(shared)
        media = DB_Manager.create_media_database("1")
        chacha = create_and_prepare_chacha_db(1, tenant_client_id(1, None))
        try:
            if media.backend_type != expected or chacha.backend_type != expected:
                raise ValueError("A journey store silently used another engine")
            rowan, study = evidence["rowan"], evidence["study"]
            for fixture in ("F-SOURCE", "F-DISTRACTOR"):
                if not get_full_media_details(db=media, media_id=int(rowan[fixture]["id"])):
                    raise ValueError("Ingested media was not present in the declared engine")
            if not chacha.get_note_by_id(study["noteId"]):
                raise ValueError("Source Note was not present in the declared engine")
            for conversation in (rowan["qaConversationId"], rowan["chatConversationId"]):
                if not chacha.get_conversation_by_id(conversation):
                    raise ValueError("Conversation was not present in the declared engine")
            for card in study["savedCards"]:
                if not chacha.flashcard_store.get_flashcard(card["uuid"]):
                    raise ValueError("Saved card was not present in the declared engine")
            if not chacha.flashcard_store.list_flashcard_review_sessions(
                deck_id=study["deck"]["id"], status="completed"
            ):
                raise ValueError("Completed review session was not present in the declared engine")
            jobs = JobManager()
            if jobs.backend != ("postgres" if pg else "sqlite"):
                raise ValueError("Jobs used an unintended engine")

            async def auth_engine():
                pool = await get_db_pool()
                try:
                    return pool.backend_type
                finally:
                    await pool.close()

            auth = asyncio.run(auth_engine())
            if auth not in ({"postgres", "postgresql"} if pg else {"sqlite"}):
                raise ValueError("AuthNZ used an unintended engine")
            write_json(
                result_path,
                {
                    "auth": auth,
                    "media": expected.value,
                    "notesChatFlashcards": expected.value,
                    "jobs": jobs.backend,
                    "prompts": "isolated-sqlite-only",
                    "chatWorkflows": "sqlite-only-unexercised",
                    "scheduler": "isolated-sqlite-infrastructure",
                    "positiveIdReadback": True,
                },
            )
        finally:
            media.close_connection()
            chacha.close_all_connections()
            DB_Manager.shutdown_content_backend()


def test_controlled_journeys(request, tmp_path) -> None:
    """Explicit integration entrypoint, outside ordinary native test collection."""
    require_run_context(
        os.environ.get("GITHUB_EVENT_NAME", ""),
        os.environ.get("GITHUB_REF", ""),
        os.environ.get("GITHUB_RUN_ATTEMPT", ""),
    )
    source = Path(os.environ["UAT_SOURCE_ROOT"]).resolve()
    frontend = source / "apps/tldw-frontend"
    diagnostic = Path(__file__).resolve().parents[2]
    cell = os.environ["UAT_CELL"]
    if cell not in {"sqlite-single", "pg-single"} or sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise ValueError("This driver requires its declared hosted Linux cell")
    mark_phase("source-admission")
    check_source(source)
    diag_sha = command(["git", "rev-parse", "HEAD"], cwd=diagnostic, env={"PATH": os.environ["PATH"]}).strip()
    if diag_sha != os.environ["UAT_DIAGNOSTIC_SHA"]:
        raise ValueError("Diagnostic checkout is not the workflow head")
    if command(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=diagnostic, env={"PATH": os.environ["PATH"]}
    ).strip():
        raise ValueError("Diagnostic tracked bytes changed after checkout")
    STATE.update(
        cell=cell,
        sourceHead=SOURCE_SHA,
        diagnosticHead=diag_sha,
        sourceCleanBefore=True,
        helperSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime={
            "platform": platform.platform(),
            "python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in ("fastapi", "starlette", "pydantic", "pytest")},
        },
        github={key: os.environ[key] for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_WORKFLOW_REF")},
    )
    record_runtime_compatibility(Path(__file__).with_name("uat390_391_constraints.txt"))
    # The official fixture, not this driver, creates/drops the database and role.
    restricted = None
    if cell == "pg-single":
        from tldw_Server_API.tests._plugins import postgres

        mark_phase("official-provision")
        observe_pg_cleanup(request, postgres)
        restricted = request.getfixturevalue("pg_restricted_backend")
    mark_phase("profile")
    env = child_env(os.environ, tmp_path)
    env["PYTHONPATH"] = os.pathsep.join((str(source), str(source / "mock_openai_server")))
    # Match the production build's fixed API origin on an isolated hosted VM.
    backend_port, web_port, provider_port = 8000, 8080, 8101
    for port in (backend_port, web_port, provider_port):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", port))
    profile_script = (
        "import {createRuntimeProfile} from "
        + json.dumps((frontend / "scripts/onboarding-uat/profile.mjs").as_uri())
        + ";"
        "console.log(JSON.stringify(createRuntimeProfile(JSON.parse(process.env.UAT_PROFILE_OPTIONS))))"
    )
    env["UAT_PROFILE_OPTIONS"] = json.dumps(
        {
            "repoRoot": str(source),
            "frontendRoot": str(frontend),
            "runId": cell,
            "mockPort": provider_port,
            "baseTmpDir": str(tmp_path),
        }
    )
    profile = json.loads(command(["node", "--input-type=module", "-e", profile_script], cwd=source, env=env))
    runtime = Path(profile["root"])
    env.update(
        TLDW_CONFIG_FILE=profile["configPath"],
        TLDW_ENV_FILE=profile["envPath"],
        TLDW_ENV_FILE_EXCLUSIVE="1",
        AUTH_MODE="single_user",
        SINGLE_USER_API_KEY=API_KEY,
        SINGLE_USER_FIXED_ID="1",
        USER_DB_BASE_DIR=profile["userDatabasesDir"],
        USER_DB_BASE_DIR_ALLOWED_ROOTS=profile["databaseDir"],
        TLDW_USER_DB_BASE_DIR_ALLOWED_ROOTS=profile["databaseDir"],
        DATABASE_URL=f"sqlite:///{profile['usersDbPath']}",
        TLDW_CONTENT_DB_BACKEND="sqlite",
        CONTENT_DB_MODE="sqlite",
        TLDW_CONTENT_SQLITE_PATH=str(Path(profile["userDatabasesDir"]) / "1/Media_DB_v2.db"),
        JOBS_DB_PATH=str(runtime / "Databases/jobs.db"),
        SCHEDULER_BASE_PATH=str(runtime / "scheduler"),
        SCHEDULER_DATABASE_URL=f"sqlite:///{runtime / 'Databases/scheduler.db'}",
        DEFAULT_LLM_PROVIDER="openai",
        OPENAI_API_KEY=PROVIDER_KEY,
        OPENAI_API_BASE_URL=f"http://127.0.0.1:{provider_port}/v1",
        TLDW_PROVIDER_URL=f"http://127.0.0.1:{provider_port}/v1",
        UAT_PROVIDER_CONFIG=str(frontend / "e2e/onboarding-uat/mock-openai/configs/ci-journeys.json"),
        UAT_PROVIDER_PORT=str(provider_port),
        UAT_PROVIDER_COUNTER=str(runtime / "provider-events.jsonl"),
    )
    env["PLAYWRIGHT_BROWSERS_PATH"] = os.environ["UAT_BROWSER_PATH"]
    if restricted is not None:
        env.update(postgres_cell_env(restricted.config))
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    parser.read(profile["configPath"])
    parser.set("Setup", "enable_first_time_setup", "false")
    parser.set("Setup", "setup_completed", "true")
    parser.set("Database", "type", env["TLDW_CONTENT_DB_BACKEND"])
    with Path(profile["configPath"]).open("w") as stream:
        parser.write(stream)
    processes = []
    handles = []

    def start(name, args, child, *, cwd=runtime, expected_running=True):
        stream = (runtime / f"{name}.private.log").open("wb")
        handles.append(stream)
        process = subprocess.Popen(args, cwd=cwd, env=child, stdout=stream, stderr=stream, start_new_session=True)
        processes.append((process, expected_running))
        return process

    try:
        mark_phase("provider-readiness")
        provider_env = child_env(os.environ, tmp_path)
        provider_env.update(
            {
                key: env[key]
                for key in ("PYTHONPATH", "UAT_PROVIDER_CONFIG", "UAT_PROVIDER_PORT", "UAT_PROVIDER_COUNTER")
            }
        )
        provider = start("provider", [sys.executable, str(Path(__file__).resolve()), "provider"], provider_env)
        wait_ready(f"http://127.0.0.1:{provider_port}/v1/models", provider, PROVIDER_KEY)
        mark_phase("auth-initialize")
        command(
            [sys.executable, "-m", "tldw_Server_API.app.core.AuthNZ.initialize", "--non-interactive"],
            cwd=runtime,
            env=env,
            timeout=180,
        )
        mark_phase("backend-readiness")
        backend = start(
            "backend",
            [
                sys.executable,
                "-m",
                "uvicorn",
                "tldw_Server_API.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(backend_port),
            ],
            env,
        )
        health = wait_ready(f"http://127.0.0.1:{backend_port}/api/v1/health", backend, API_KEY)
        mark_phase("backend-engine")
        record_backend_engine(health.get("checks", {}).get("database", {}).get("type"))
        expected_auth = "postgresql" if restricted else "sqlite"
        if health.get("checks", {}).get("database", {}).get("type") != expected_auth:
            raise ValueError("Live backend AuthNZ engine does not match the cell")
        mark_phase("frontend-readiness")
        web_env = dict(
            child_env(os.environ, tmp_path),
            PORT=str(web_port),
            HOSTNAME="127.0.0.1",
            NEXT_PUBLIC_API_URL=f"http://127.0.0.1:{backend_port}",
        )
        web = start("frontend", ["node", str(frontend / ".next/standalone/apps/tldw-frontend/server.js")], web_env)
        wait_ready(f"http://127.0.0.1:{web_port}", web, API_KEY)
        mark_phase("browser-run")
        browser_env = dict(
            child_env(os.environ, tmp_path),
            PLAYWRIGHT_BROWSERS_PATH=env["PLAYWRIGHT_BROWSERS_PATH"],
            TLDW_LIVE_TIER_UAT="1",
            TLDW_E2E_ALLOW_OFFLINE="0",
            TLDW_WEB_AUTOSTART="false",
            TLDW_SERVER_URL=f"http://127.0.0.1:{backend_port}",
            TLDW_WEB_URL=f"http://localhost:{web_port}",
            TLDW_API_KEY=API_KEY,
            TLDW_UAT390_MODE="deterministic",
            TLDW_UAT390_PROVIDER="openai",
            TLDW_UAT390_MODEL=MODEL,
            UAT_STUDY_PROVIDER="openai",
            UAT_STUDY_MODEL=MODEL,
            PLAYWRIGHT_JSON_OUTPUT_NAME=str(runtime / "playwright.json"),
        )
        output = runtime / "browser-output"
        executable = Path(
            command(
                ["node", "-p", "require('playwright').chromium.executablePath()"], cwd=frontend, env=browser_env
            ).strip()
        )
        if not executable.is_relative_to(Path(env["PLAYWRIGHT_BROWSERS_PATH"])):
            raise ValueError("Chromium executable escaped its owned installation")
        STATE["runtime"]["chromium"] = command([str(executable), "--version"], cwd=runtime, env=browser_env).strip()
        args = [
            "node",
            str(frontend / "node_modules/@playwright/test/cli.js"),
            "test",
            *[f"e2e/workflows/journeys/{name}" for name in CASES],
            "--project=journeys",
            "--workers=1",
            "--retries=0",
            "--reporter=json",
            "--trace=off",
            f"--output={output}",
        ]
        browser = start("browser", args, browser_env, cwd=frontend, expected_running=False)
        if browser.wait(timeout=700) != 0:
            raise ValueError("Original browser journeys did not exit naturally with zero")
        mark_phase("browser-report")
        report = json.loads((runtime / "playwright.json").read_text())
        STATE["browserReportSha256"] = hashlib.sha256((runtime / "playwright.json").read_bytes()).hexdigest()
        rows = validate_report(report, frontend)
        mark_phase("journey-evidence")
        by_file = {row["file"]: row for row in rows}
        evidence = {
            "rowan": attachment(by_file["ingest-search-chat.spec.ts"], "uat390-linked-evidence.json", output),
            "study": attachment(by_file["notes-flashcards.spec.ts"], "notes-study-lineage.json", output),
        }
        evidence_path = runtime / "private-evidence.json"
        write_json(evidence_path, evidence)
        STATE["journeyEvidenceSha256"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
        STATE["identities"] = {
            "media": [evidence["rowan"][name]["id"] for name in ("F-SOURCE", "F-DISTRACTOR")],
            "qa": evidence["rowan"]["qaConversationId"],
            "chat": evidence["rowan"]["chatConversationId"],
            "note": evidence["study"]["noteId"],
            "deck": evidence["study"]["deck"]["id"],
            "cards": [card["uuid"] for card in evidence["study"]["savedCards"]],
            "sessions": [item["id"] for item in evidence["study"]["sessions"]],
        }
        mark_phase("provider-validation")
        provider_events = [json.loads(line) for line in Path(env["UAT_PROVIDER_COUNTER"]).read_text().splitlines()]
        audit_provider_events(provider_events)
        mark_phase("engine-probe")
        probe_path = runtime / "engine-probe.json"
        command(
            [sys.executable, str(Path(__file__).resolve()), "probe", str(evidence_path), str(probe_path)],
            cwd=runtime,
            env=env,
        )
        STATE.update(
            engines=json.loads(probe_path.read_text()),
            browserQualified=True,
            cases=[
                {"file": row["file"], "title": row["title"], "durationMs": row["result"]["duration"]} for row in rows
            ],
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        STATE["failureType"] = type(exc).__name__
        STATE["failurePhase"] = STATE["diagnosticPhase"]
        raise ValueError("Hosted qualification failed; private output was not published") from None
    finally:
        mark_phase("cleanup")
        cleanup = []
        for process, expected_running in reversed(processes):
            try:
                cleanup.append(stop_owned(process, expected_running=expected_running))
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                cleanup.append({"errorType": type(exc).__name__})
        for stream in handles:
            stream.close()
        STATE["cleanup"] = cleanup
        mark_phase("source-final")
        check_source(source)
        STATE["sourceCleanAfter"] = True
        mark_phase("cleanup-validation")
        validate_cleanup(cleanup)


def pytest_runtest_logreport(report) -> None:
    if report.nodeid.endswith("::test_controlled_journeys"):
        STATE["phases"].append({"phase": report.when, "outcome": report.outcome, "xfail": hasattr(report, "wasxfail")})


def pytest_sessionfinish(session, exitstatus) -> None:
    """Official fixture teardown must also pass before the capsule qualifies."""
    STATE["qualified"] = is_qualified(STATE, exitstatus)
    STATE["pytestExit"] = int(exitstatus)
    write_json(Path(os.environ["UAT_REPORT_DIR"]) / "capsule.json", STATE)


if __name__ == "__main__":
    if sys.argv[1:] == ["provider"]:
        provider_main()
    elif len(sys.argv) == 4 and sys.argv[1] == "probe":
        probe_main(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        raise SystemExit("Use the explicitly selected hosted pytest entrypoint")
