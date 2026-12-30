from __future__ import annotations

import configparser
import os
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from urllib.parse import SplitResult, urlsplit
from uuid import uuid4

import httpx

from .profiles import SetupProfile
from .utils import env as env_utils

_BODY_PREVIEW_CHARS = 300
_PROVIDER_ENV_EXAMPLES = [
    "OPENAI_API_KEY=sk-...",
    "ANTHROPIC_API_KEY=sk-ant-...",
    "OPENROUTER_API_KEY=sk-or-...",
]
_FIRST_VALUE_TITLE = "tldw onboarding verification"


def _url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _sanitize_url_userinfo(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value
    if not parsed.netloc or "@" not in parsed.netloc:
        return value
    _, hostinfo = parsed.netloc.rsplit("@", 1)
    return SplitResult(parsed.scheme, hostinfo, parsed.path, parsed.query, parsed.fragment).geturl()


def _response_body(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        text = response.text
        if len(text) > _BODY_PREVIEW_CHARS:
            return f"{text[:_BODY_PREVIEW_CHARS]}..."
        return text


def _verification_client(*, timeout: float, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Inspect each endpoint directly, including its own redirect response."""
    if transport is not None:
        return httpx.Client(timeout=timeout, follow_redirects=False, transport=transport)
    return httpx.Client(timeout=timeout, follow_redirects=False)


def _resolve_quickstart_target(env_values: dict[str, str]) -> str:
    env_target = env_values.get("QUICKSTART_URL", "").strip()
    if env_target:
        return env_target
    try:
        from tldw_Server_API.app.core.config import load_comprehensive_config

        cfg = load_comprehensive_config()
    except (ImportError, OSError, ValueError, RuntimeError, configparser.Error):
        cfg = None
    if cfg is not None:
        try:
            if cfg.has_section("UI") and cfg.has_option("UI", "quickstart_url"):
                candidate = str(cfg.get("UI", "quickstart_url", fallback="") or "").strip()
                return candidate or "/docs"
            if cfg.has_section("Docs") and cfg.has_option("Docs", "quickstart_url"):
                candidate = str(cfg.get("Docs", "quickstart_url", fallback="") or "").strip()
                return candidate or "/docs"
        except (configparser.Error, ValueError, TypeError):
            pass
    return "/docs"


def _valid_response(path: str, response: httpx.Response, body: Any, quickstart: str) -> bool:
    """Check the actual control-plane contracts before reporting a successful probe."""
    if path == "/api/v1/config/quickstart" and response.status_code == 307:
        target = quickstart if quickstart.startswith(("/", "http://", "https://")) else "/" + quickstart
        location: str | None = response.headers.get("location")
        return location == target
    if not response.is_success:
        return False
    if path in ("/health", "/ready"):
        return isinstance(body, dict) and body.get("status") == ("ready" if path == "/ready" else "ok")
    if path == "/api/v1/auth/me":
        return (
            isinstance(body, dict)
            and type(body.get("id")) is int
            and isinstance(body.get("username"), str)
            and bool(body["username"].strip())
            and body.get("is_active") is True
        )
    if path == "/docs":
        return "swagger-ui" in response.text.lower()
    if path == "/api/v1/config/quickstart":
        content_type = response.headers.get("content-type", "").lower()
        return "text/html" in content_type and "<title>quickstart</title>" in response.text.lower()
    if path == "/api/v1/llm/providers":
        if not isinstance(body, dict):
            return False
        providers = body.get("providers")
        total = body.get("total_configured")
        return isinstance(providers, (list, dict)) or (type(total) is int and total >= 0)
    if path == "/":
        content_type = response.headers.get("content-type", "").lower()
        lowered = response.text.lower()
        return "text/html" in content_type and ("<html" in lowered or "<!doctype html" in lowered)
    return True


def _request(
    method: str,
    base_url: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    data: dict[str, Any] | None = None,
    files: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    timeout: float = 5.0,
    quickstart: str = "/docs",
) -> dict[str, Any]:
    url = _url(base_url, path)
    try:
        with _verification_client(timeout=timeout) as client:
            response = client.request(
                method,
                url,
                headers=headers,
                data=data,
                files=files,
                json=json_body,
            )
        body = _response_body(response)
        return {
            "url": url,
            "status_code": response.status_code,
            "ok": _valid_response(path, response, body, quickstart),
            "body": body,
        }
    except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
        return {"url": url, "ok": False, "error": str(exc)}


def _response_summary(response: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "url": _sanitize_url_userinfo(response.get("url")),
        "status_code": response.get("status_code"),
        "ok": bool(response.get("ok")),
    }
    if "error" in response:
        summary["error"] = "request_failed"
    return summary


def _auth_action_summary(action: dict[str, Any]) -> dict[str, Any]:
    summary = _response_summary(action)
    if "status" in action:
        summary["status"] = action["status"]
    return summary


def _ingested_id(body: Any) -> int | None:
    """Accept only a persisted item from this single-file upload."""
    if not isinstance(body, dict):
        return None
    items = body.get("results", [body])
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        return None
    item = items[0]
    if item.get("error") or str(item.get("status", "success")).lower() not in {"success", "warning"}:
        return None
    value = item.get("db_id", item.get("media_id", item.get("id")))
    return value if type(value) is int and value > 0 else None


def _contains_marker(item: dict[str, Any], marker: str) -> bool:
    """Only document content counts, never a title or echoed search query."""
    content = item.get("content")
    if isinstance(content, dict):
        content = content.get("text")
    return isinstance(content, str) and marker in content


def _poll_sample(
    base_url: str,
    headers: dict[str, str],
    timeout: float,
    media_id: int,
    marker: str,
) -> dict[str, Any]:
    """Poll search and the selected item's content within one shared time budget."""
    deadline = monotonic() + timeout
    checks: dict[str, Any] = {"search": {"ok": False, "matched": False}}
    while (remaining := deadline - monotonic()) > 0:
        search = _request(
            "POST",
            base_url,
            "/api/v1/media/search",
            headers=headers,
            json_body={"query": marker, "fields": ["title", "content"]},
            timeout=remaining,
        )
        summary = _response_summary(search)
        summary["matched"] = False
        checks["search"] = summary
        body = search.get("body")
        if monotonic() > deadline or not search.get("ok") or not isinstance(body, dict):
            break
        items = body.get("items", body.get("results"))
        if not isinstance(items, list):
            break
        for item in items:
            if not isinstance(item, dict):
                continue
            key = item.get("id", item.get("media_id"))
            if key is not None and str(key) != str(media_id):
                continue
            if _contains_marker(item, marker):
                summary["matched"] = True
                return checks
            remaining = deadline - monotonic()
            if key is None or remaining <= 0:
                continue
            detail = _request("GET", base_url, f"/api/v1/media/{media_id}", headers=headers, timeout=remaining)
            checks["detail"] = _response_summary(detail)
            record = detail.get("body")
            if (
                monotonic() <= deadline
                and detail.get("ok")
                and isinstance(record, dict)
                and record.get("media_id", record.get("id", media_id)) == media_id
                and _contains_marker(record, marker)
            ):
                summary["matched"] = True
                return checks
            break
        sleep(min(0.25, max(0.0, deadline - monotonic())))
    return checks


def _headers_for_profile(profile: SetupProfile, env_values: dict[str, str]) -> dict[str, str]:
    if profile.auth_mode != "single_user":
        return {}
    key = (env_values.get("SINGLE_USER_API_KEY") or env_values.get("API_KEY") or "").strip()
    if not key:
        return {}
    return {"X-API-KEY": key}


def _env_values_for_profile(env_path: Path, *, raw_values: bool = False) -> dict[str, str]:
    if raw_values:
        try:
            env_values = env_utils.load_env(env_path, raw_values=True)
        except ValueError:
            env_values = env_utils.load_env(env_path)
    else:
        env_values = env_utils.load_env(env_path)
    env_values.update(os.environ)
    return env_values


def _login_multi_user(
    base_url: str,
    env_values: dict[str, str],
    timeout: float,
) -> tuple[dict[str, Any], dict[str, str]]:
    username = (env_values.get("ADMIN_USERNAME") or "").strip()
    password = env_values.get("ADMIN_PASSWORD") or ""
    if not username or not password:
        return {
            "status": "missing_credentials",
            "ok": False,
            "detail": "ADMIN_USERNAME and ADMIN_PASSWORD are required for multi-user profile verification.",
        }, {}

    response = _request(
        "POST",
        base_url,
        "/api/v1/auth/login",
        data={"username": username, "password": password},
        timeout=timeout,
    )
    body = response.get("body")
    token = body.get("access_token") if isinstance(body, dict) else None
    if not response.get("ok") or not isinstance(token, str) or not token.strip():
        token = None
    summary = _response_summary(response)
    action = {
        "status": "ok" if response.get("ok") and token else "error",
        "ok": bool(response.get("ok") and token),
        "url": summary.get("url"),
        "status_code": summary.get("status_code"),
    }
    if not response.get("ok"):
        action["error"] = summary.get("error", "login_failed")
    if not token and response.get("ok"):
        action["error"] = "login response did not include an access token"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return action, headers


def _configured_provider_count(body: Any) -> int:
    if not isinstance(body, dict):
        return 0
    providers = body.get("providers")
    provider_entries: list[Any] = []
    if isinstance(providers, list):
        provider_entries = providers
    elif isinstance(providers, dict):
        provider_entries = list(providers.values())

    has_config_status = any(isinstance(provider, dict) and "is_configured" in provider for provider in provider_entries)
    if has_config_status:
        return sum(
            1 for provider in provider_entries if isinstance(provider, dict) and bool(provider.get("is_configured"))
        )

    total = body.get("total_configured")
    if type(total) is int and total >= 0:
        return total
    if provider_entries:
        return len(provider_entries)
    return 0


def _provider_check(base_url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    response = _request("GET", base_url, "/api/v1/llm/providers", headers=headers, timeout=timeout)
    result: dict[str, Any] = {
        "url": _sanitize_url_userinfo(response.get("url")),
        "status_code": response.get("status_code"),
    }
    if not response.get("ok"):
        result.update({"status": "endpoint_failed", "ok": False, "error": "request_failed"})
        return result

    configured = _configured_provider_count(response.get("body"))
    result["configured"] = configured
    if configured <= 0:
        result.update(
            {
                "status": "provider_missing",
                "ok": True,
                "env_examples": list(_PROVIDER_ENV_EXAMPLES),
            }
        )
        return result
    result.update({"status": "provider_configured", "ok": True})
    return result


def _first_run_state_check(base_url: str, timeout: float) -> dict[str, Any]:
    response = _request("GET", base_url, "/api/v1/setup/first-run/state", timeout=timeout)
    result: dict[str, Any] = {
        "url": _sanitize_url_userinfo(response.get("url")),
        "status_code": response.get("status_code"),
        "ok": True,
    }
    if not response.get("ok"):
        result.update({"status": "unavailable", "error": "request_failed"})
        return result

    body = response.get("body")
    if not isinstance(body, dict):
        result.update({"status": "unavailable", "error": "unexpected_response"})
        return result

    setup_status = str(body.get("status") or "unknown")
    first_chat = body.get("first_chat")
    first_chat_completed = isinstance(first_chat, dict) and first_chat.get("completed") is True
    result["setup_status"] = setup_status
    result["first_chat_completed"] = first_chat_completed
    if setup_status == "completed" or first_chat_completed:
        result["status"] = "first_chat_complete"
    else:
        result["status"] = "first_chat_not_complete"
    return result


def _first_value_check(base_url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    marker = f"tldwverify{uuid4().hex}"
    sample = f"# {_FIRST_VALUE_TITLE}\n\nThis sample verifies ingest and search with {marker}.\n".encode()
    ingest = _request(
        "POST",
        base_url,
        "/api/v1/media/add",
        headers=headers,
        data={
            "media_type": "document",
            "title": f"{_FIRST_VALUE_TITLE} {marker}",
            "keywords": "onboarding,verification",
            "perform_analysis": "false",
            "perform_chunking": "true",
        },
        files={"files": (f"{marker}.md", sample, "text/markdown")},
        timeout=timeout,
    )
    media_id = _ingested_id(ingest.get("body")) if ingest.get("ok") else None
    details = {"ingest": _response_summary(ingest)}
    details["ingest"]["ok"] = media_id is not None
    if media_id is None:
        return {"ok": False, "ingest": "error", "search": "skipped", "details": details}
    details.update(_poll_sample(base_url, headers, timeout, media_id, marker))
    matched = details["search"]["matched"]
    return {
        "ingest": "ok",
        "search": "ok" if matched else "error",
        "ok": matched,
        "details": details,
    }


def run_profile_checks(
    *,
    profile: SetupProfile,
    base_url: str,
    webui_url: str | None,
    env_path: Path,
    first_value: bool,
    check_provider: bool,
    timeout: float = 5.0,
) -> dict[str, Any]:
    from tldw_Server_API.cli.wizard.profiles import profile_uses_structured_postgres

    env_values = _env_values_for_profile(
        env_path,
        raw_values=profile_uses_structured_postgres(profile),
    )
    actions: list[dict[str, Any]] = [
        {"server": {"mode": "existing", "profile": profile.name}},
    ]
    notes: list[str] = []

    headers = _headers_for_profile(profile, env_values)
    auth_checks: dict[str, Any] = {}
    if profile.auth_mode == "multi_user":
        login_action, login_headers = _login_multi_user(base_url, env_values, timeout)
        auth_checks["login"] = login_action
        headers = login_headers

    endpoint_results = {
        "health": _request("GET", base_url, "/health", timeout=timeout),
        "ready": _request("GET", base_url, "/ready", headers=headers, timeout=timeout),
        "docs": _request("GET", base_url, "/docs", timeout=timeout),
        "quickstart": _request(
            "GET",
            base_url,
            "/api/v1/config/quickstart",
            timeout=timeout,
            quickstart=_resolve_quickstart_target(env_values),
        ),
    }
    actions.append({"endpoints": {key: _response_summary(value) for key, value in endpoint_results.items()}})

    auth_checks["me"] = _request("GET", base_url, "/api/v1/auth/me", headers=headers, timeout=timeout)
    actions.append({"auth": {key: _auth_action_summary(value) for key, value in auth_checks.items()}})

    provider_ok = True
    if check_provider:
        provider = _provider_check(base_url, headers, timeout)
        provider_ok = bool(provider.get("ok"))
        actions.append({"chat": provider})
        if provider.get("status") == "provider_missing":
            notes.append("No provider key configured; chat verification skipped.")
        elif provider.get("status") == "endpoint_failed":
            notes.append("Provider endpoint failed during verification.")
    else:
        notes.append("Provider verification skipped; pass --check-provider to check chat provider configuration.")

    first_value_ok = True
    if first_value:
        first_value_result = _first_value_check(base_url, headers, timeout)
        first_value_ok = bool(first_value_result.get("ok"))
        actions.append({"first_value": first_value_result})

    webui_ok = True
    if profile.includes_webui and webui_url:
        webui_result = _request("GET", webui_url, "/", timeout=timeout)
        webui_ok = bool(webui_result.get("ok"))
        actions.append({"webui": _response_summary(webui_result)})

    first_run = _first_run_state_check(base_url, timeout)
    actions.append({"first_run": first_run})
    if first_run.get("status") == "first_chat_not_complete":
        notes.append("First chat is not complete yet; open the WebUI to complete first-time setup.")
    elif first_run.get("status") == "unavailable":
        notes.append("First-run setup state was not available; open the WebUI if setup is still pending.")

    endpoints_ok = all(result.get("ok") for result in endpoint_results.values())
    auth_ok = all(result.get("ok") for result in auth_checks.values())
    status = "ok" if endpoints_ok and auth_ok and provider_ok and first_value_ok and webui_ok else "error"
    if not endpoints_ok:
        notes.append("One or more API endpoints failed checks.")
    if not auth_ok:
        notes.append("Authentication verification failed.")
    if first_value and not first_value_ok:
        notes.append("First-value ingest/search verification failed.")
    if not webui_ok:
        notes.append("WebUI verification failed.")

    return {"status": status, "actions": actions, "notes": notes}
