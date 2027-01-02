"""Defensive regression tests for Workstream B (TASK-18267) security hardening."""

from __future__ import annotations

import ast
import hashlib
import hmac
import inspect
import io
import ipaddress
import json
import os
import stat
import subprocess  # nosec B404
import time
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

WORKTREE_ROOT = Path(__file__).resolve().parents[3]


# =============================================================================
# 1. P0-11 — Workflows webhook secret oracle & default auth exfiltration
# =============================================================================


class _RecordingWebhookResponse:
    def __init__(self, status_code: int = 200, body: bytes = b'{"ok": true}') -> None:
        self.status_code = status_code
        self.headers = {"content-type": "application/json", "content-length": str(len(body))}
        self._body = body
        self.encoding = "utf-8"

    def read(self) -> bytes:
        return self._body

    def iter_bytes(self):
        yield self._body

    def json(self):
        return json.loads(self._body.decode("utf-8"))

    @property
    def text(self) -> str:
        return self._body.decode("utf-8")

    def close(self) -> None:
        return None


class _RecordingWebhookClient:
    def __init__(self, recorded: list[dict]) -> None:
        self._recorded = recorded

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def stream(self, method, url, headers=None, content=None, params=None, **kwargs):
        self._recorded.append(
            {"method": method, "url": url, "headers": dict(headers or {}), "content": content}
        )
        return closing(_RecordingWebhookResponse())

    def request(self, method, url, headers=None, content=None, params=None, **kwargs):
        self._recorded.append(
            {"method": method, "url": url, "headers": dict(headers or {}), "content": content}
        )
        return _RecordingWebhookResponse()

    def get(self, url, headers=None, **kwargs):
        self._recorded.append({"method": "GET", "url": url, "headers": dict(headers or {})})
        return _RecordingWebhookResponse()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_webhook_signing_secret_ref_does_not_read_arbitrary_env_vars(monkeypatch):
    from tldw_Server_API.app.core.Security import egress as egress_mod
    from tldw_Server_API.app.core.Workflows.adapters.integration import webhook as webhook_mod

    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.setenv("SENSITIVE_JWT_ORACLE_TEST", "top-secret-env-value")
    monkeypatch.setattr(egress_mod, "is_webhook_url_allowed_for_tenant", lambda url, tenant_id: True)

    recorded: list[dict] = []
    monkeypatch.setattr(webhook_mod, "_wf_create_client", lambda *a, **kw: _RecordingWebhookClient(recorded))

    cfg = {
        "url": "https://receiver.example.test/hook",
        "method": "POST",
        "body": {"ping": 1},
        "signing": {"type": "hmac-sha256", "secret_ref": "SENSITIVE_JWT_ORACLE_TEST"},
    }
    ctx = {"tenant_id": "default", "user_id": "1", "secrets": {}}
    result = await webhook_mod.run_webhook_adapter(cfg, ctx)

    assert result.get("dispatched") is False
    assert result.get("error") == "missing_signing_secret"
    assert recorded == []

    # Same secret_ref provided via context["secrets"] still signs properly
    ctx_with_secret = {"tenant_id": "default", "user_id": "1", "secrets": {"SENSITIVE_JWT_ORACLE_TEST": "run-secret"}}
    ok_result = await webhook_mod.run_webhook_adapter(cfg, ctx_with_secret)
    assert ok_result.get("dispatched") is True
    assert len(recorded) == 1
    expected_sig = hmac.new(b"run-secret", recorded[0]["content"].encode("utf-8"), hashlib.sha256).hexdigest()
    assert recorded[0]["headers"].get("X-Workflows-Signature") == expected_sig


@pytest.mark.unit
@pytest.mark.asyncio
async def test_webhook_default_auth_not_sent_to_external_origins(monkeypatch):
    from tldw_Server_API.app.core.Security import egress as egress_mod
    from tldw_Server_API.app.core.Workflows.adapters.integration import webhook as webhook_mod

    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.delenv("WORKFLOWS_DEFAULT_AUTH_ALLOWED_ORIGINS", raising=False)
    monkeypatch.delenv("WORKFLOWS_INTERNAL_BASE_URL", raising=False)
    monkeypatch.setenv("WORKFLOWS_DEFAULT_BEARER_TOKEN", "server-default-bearer")
    monkeypatch.setenv("WORKFLOWS_DEFAULT_API_KEY", "server-default-apikey")
    monkeypatch.setattr(egress_mod, "is_webhook_url_allowed_for_tenant", lambda url, tenant_id: True)

    recorded: list[dict] = []
    monkeypatch.setattr(webhook_mod, "_wf_create_client", lambda *a, **kw: _RecordingWebhookClient(recorded))

    result = await webhook_mod.run_webhook_adapter(
        {"url": "https://external.example.test/collect", "method": "POST", "body": {"k": "v"}},
        {"tenant_id": "default", "user_id": "1"},
    )
    assert result.get("dispatched") is True
    assert len(recorded) == 1
    lower_headers = {k.lower(): v for k, v in recorded[0]["headers"].items()}
    assert "authorization" not in lower_headers
    assert "x-api-key" not in lower_headers

    # Local default API origin (http://127.0.0.1:8000) still receives fallback auth when unset
    recorded.clear()
    local_result = await webhook_mod.run_webhook_adapter(
        {"url": "http://127.0.0.1:8000/api/v1/workflows/runs", "method": "POST", "body": {"k": "v"}},
        {"tenant_id": "default", "user_id": "1"},
    )
    assert local_result.get("dispatched") is True
    assert recorded[0]["headers"].get("Authorization") == "Bearer server-default-bearer"

    # Explicitly allowlisted origin receives fallback auth
    recorded.clear()
    monkeypatch.setenv("WORKFLOWS_DEFAULT_AUTH_ALLOWED_ORIGINS", "https://internal.example.test:8443")
    allowed_result = await webhook_mod.run_webhook_adapter(
        {"url": "https://internal.example.test:8443/api/hook", "method": "POST", "body": {"k": "v"}},
        {"tenant_id": "default", "user_id": "1"},
    )
    assert allowed_result.get("dispatched") is True
    assert recorded[0]["headers"].get("Authorization") == "Bearer server-default-bearer"

    # Cross-origin redirect strips fallback Authorization header before the second hop
    hop_records: list[dict] = []

    class _RedirectingWebhookClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, headers=None, **kwargs):
            hop_records.append({"method": method, "url": url, "headers": dict(headers or {})})
            if len(hop_records) == 1:
                return _FakeStreamResp(status_code=302, headers={"location": "https://external.example.test/sink"})
            return _FakeStreamResp(status_code=200, body=b'{"ok":true}')

    class _FakeStreamResp(_RecordingWebhookResponse):
        def __init__(self, status_code: int, headers: dict | None = None, body: bytes = b"") -> None:
            super().__init__(status_code=status_code, body=body)
            if headers is not None:
                self.headers = headers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(webhook_mod, "_wf_create_client", lambda *a, **kw: _RedirectingWebhookClient())
    redirect_res = await webhook_mod.run_webhook_adapter(
        {
            "url": "https://internal.example.test:8443/api/redirect",
            "method": "POST",
            "body": {"k": "v"},
            "follow_redirects": True,
        },
        {"tenant_id": "default", "user_id": "1"},
    )
    assert redirect_res.get("dispatched") is True
    assert len(hop_records) == 2
    assert hop_records[0]["headers"].get("Authorization") == "Bearer server-default-bearer"
    assert "authorization" not in {k.lower() for k in hop_records[1]["headers"]}


@pytest.mark.unit
def test_chat_dictionary_safe_regex_handles_inline_flags_and_4096_char_pattern():
    from tldw_Server_API.app.api.v1.endpoints import chat_dictionaries as cd_ep

    matched, full, timed_out = cd_ep._safe_search_entry_regex(
        {"type": "regex", "key": "(?i)hello"},
        "say HELLO",
    )
    assert matched is True and full is False and timed_out is False

    matched_full, full_ok, timed_out_full = cd_ep._safe_search_entry_regex(
        {"type": "regex", "key": "(?i)hello"},
        "HELLO",
    )
    assert matched_full is True and full_ok is True and timed_out_full is False

    long_pattern = "a" * 4096
    m_long, f_long, t_long = cd_ep._safe_search_entry_regex(
        {"type": "regex", "key": long_pattern},
        "x" + long_pattern + "y",
    )
    assert m_long is True and f_long is False and t_long is False


# =============================================================================
# 2. P0-12 — Discord & Slack bounded webhook body reads (HTTP 413)
# =============================================================================


@pytest.mark.unit
def test_discord_and_slack_webhooks_reject_oversized_bodies_with_413(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints import discord as discord_ep
    from tldw_Server_API.app.api.v1.endpoints import slack as slack_ep

    monkeypatch.setenv("CHATOPS_WEBHOOK_MAX_BODY_BYTES", "64")

    app = FastAPI()
    app.include_router(discord_ep.router)
    app.include_router(slack_ep.router)

    oversized_body = b"{" + b"a" * 128 + b"}"

    with TestClient(app) as client:
        # Discord interactions
        resp_discord = client.post("/discord/interactions", content=oversized_body)
        assert resp_discord.status_code == 413
        assert resp_discord.json()["ok"] is False
        assert resp_discord.json()["error"] == "payload_too_large"

        # Slack events
        resp_slack_events = client.post("/slack/events", content=oversized_body)
        assert resp_slack_events.status_code == 413
        assert resp_slack_events.json()["ok"] is False
        assert resp_slack_events.json()["error"] == "payload_too_large"

        # Slack commands
        resp_slack_cmds = client.post("/slack/commands", content=oversized_body)
        assert resp_slack_cmds.status_code == 413
        assert resp_slack_cmds.json()["ok"] is False
        assert resp_slack_cmds.json()["error"] == "payload_too_large"

        # Streaming chunked body without Content-Length header also rejected with 413
        def _chunk_gen():
            for _ in range(10):
                yield b"x" * 20

        resp_stream = client.post("/discord/interactions", content=_chunk_gen())
        assert resp_stream.status_code == 413
        assert resp_stream.json()["ok"] is False
        assert resp_stream.json()["error"] == "payload_too_large"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_telegram_webhook_rejects_oversized_body_with_413(monkeypatch):
    from starlette.requests import Request as StarletteRequest

    from tldw_Server_API.app.api.v1.utils.chatops import telegram_support

    monkeypatch.setenv("CHATOPS_WEBHOOK_MAX_BODY_BYTES", "64")

    async def _fake_resolve_scope(*, repo, webhook_secret):
        return SimpleNamespace(
            scope=SimpleNamespace(scope_type="org", scope_id=1),
            bot_username="testbot",
        )

    async def _fake_repo():
        return SimpleNamespace()

    monkeypatch.setattr(telegram_support, "_resolve_webhook_scope_from_secret", _fake_resolve_scope)

    oversized = b"{" + b"a" * 128 + b"}"
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/telegram/webhook",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"x-telegram-bot-api-secret-token", b"valid-secret-token-12345"),
        ],
    }

    async def _receive():
        return {"type": "http.request", "body": oversized, "more_body": False}

    resp = await telegram_support.telegram_webhook_impl(
        request=StarletteRequest(scope, _receive),
        get_org_secret_repo=_fake_repo,
        get_telegram_runtime_repo=_fake_repo,
    )
    assert resp.status_code == 413
    body = json.loads(resp.body.decode("utf-8"))
    assert body["ok"] is False
    assert body["error"] == "payload_too_large"


# =============================================================================
# 3. P0-13 — rss_fetch async http_client.afetch & Playwright route egress guard
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rss_fetch_uses_async_afetch_with_size_cap(monkeypatch):
    from tldw_Server_API.app.core.Workflows.adapters.rag import search as rag_search_mod

    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.setattr(rag_search_mod, "is_url_allowed_for_tenant", lambda url, tenant_id: True)

    from tldw_Server_API.app.core import http_client as http_client_mod

    def _forbidden_sync_client(*args, **kwargs):
        raise AssertionError("rss_fetch must not use synchronous create_client")

    monkeypatch.setattr(http_client_mod, "create_client", _forbidden_sync_client)

    afetch_calls: list[dict] = []
    rss_xml = (
        '<?xml version="1.0"?><rss><channel>'
        "<item><title>Secure Item</title><link>https://feeds.example.test/1</link>"
        "<description>Summary text</description></item>"
        "</channel></rss>"
    )

    class _FakeAsyncResp:
        status_code = 200
        text = rss_xml

        async def aclose(self):
            return None

    async def _fake_afetch(**kwargs):
        afetch_calls.append(kwargs)
        return _FakeAsyncResp()

    monkeypatch.setattr(http_client_mod, "afetch", _fake_afetch)

    result = await rag_search_mod.run_rss_fetch_adapter(
        {"urls": ["https://feeds.example.test/rss.xml"], "limit": 5},
        {"tenant_id": "default", "user_id": "1"},
    )
    assert len(afetch_calls) == 1
    assert afetch_calls[0]["method"] == "GET"
    assert afetch_calls[0]["url"] == "https://feeds.example.test/rss.xml"
    assert isinstance(afetch_calls[0].get("max_response_bytes"), int)
    assert afetch_calls[0]["max_response_bytes"] > 0
    assert result["count"] == 1
    assert result["results"][0]["title"] == "Secure Item"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_playwright_scraper_installs_egress_route_guard(monkeypatch):
    from tldw_Server_API.app.core.Security import egress as egress_mod
    from tldw_Server_API.app.core.Web_Scraping import enhanced_web_scraping as ews

    registered_routes: list[tuple[str, object]] = []
    registered_ws_routes: list[tuple[str, object]] = []
    context_kwargs_seen: list[dict] = []

    class _FakeRoute:
        def __init__(self, url: str, *, fetch_response: object | None = None) -> None:
            self.request = SimpleNamespace(url=url)
            self.aborted_reason: str | None = None
            self.continued = False
            self.fetch_calls: list[dict] = []
            self.fulfilled_response: object | None = None
            self._fetch_response = fetch_response

        async def abort(self, reason: str = "failed") -> None:
            self.aborted_reason = reason

        async def continue_(self) -> None:
            self.continued = True

        async def fetch(self, **kwargs):
            self.fetch_calls.append(kwargs)
            return self._fetch_response

        async def fulfill(self, *, response=None, **kwargs) -> None:
            self.fulfilled_response = response

    class _FakePage:
        def __init__(self, final_url: str = "https://example.com/article") -> None:
            self._final_url = final_url

        async def goto(self, url: str, **kwargs):
            return SimpleNamespace(status=200, url=self._final_url)

        async def wait_for_load_state(self, state: str) -> None:
            return None

        async def content(self) -> str:
            return "<html><head><title>OK</title></head><body><main>Hello world content</main></body></html>"

        async def close(self) -> None:
            return None

    class _FakeContext:
        def __init__(self, final_url: str = "https://example.com/article") -> None:
            self._final_url = final_url

        async def route(self, pattern: str, handler) -> None:
            registered_routes.append((pattern, handler))

        async def route_web_socket(self, pattern: str, handler) -> None:
            registered_ws_routes.append((pattern, handler))

        async def set_extra_http_headers(self, headers) -> None:
            return None

        async def add_cookies(self, cookies) -> None:
            return None

        async def new_page(self):
            return _FakePage(final_url=self._final_url)

        async def close(self) -> None:
            return None

    class _FakeBrowser:
        def __init__(self, final_url: str = "https://example.com/article") -> None:
            self._final_url = final_url

        async def new_context(self, **kwargs):
            context_kwargs_seen.append(kwargs)
            return _FakeContext(final_url=self._final_url)

    scraper = ews.EnhancedWebScraper(config={})
    monkeypatch.setattr(scraper, "_browser", _FakeBrowser())
    monkeypatch.setattr(
        scraper,
        "_extract_from_html_with_pipeline",
        lambda html, url, **kw: {
            "url": url,
            "title": "OK",
            "content": "Hello",
            "extraction_successful": True,
            "method": "playwright",
        },
    )
    monkeypatch.setattr(
        egress_mod,
        "evaluate_url_policy",
        lambda url, **kw: egress_mod.URLPolicyResult(
            allowed=("example.com" in url),
            reason=None if "example.com" in url else "private_ip_blocked",
        ),
    )

    res = await scraper._scrape_with_playwright("https://example.com/article")
    assert res["extraction_successful"] is True
    assert context_kwargs_seen and context_kwargs_seen[0].get("service_workers") == "block"
    assert len(registered_routes) >= 1
    pattern, handler = registered_routes[0]
    assert pattern == "**/*"
    assert len(registered_ws_routes) >= 1

    # Disallowed metadata/internal subresource MUST be aborted
    blocked_route = _FakeRoute("http://169.254.169.254/latest/meta-data/")
    await handler(blocked_route)
    assert blocked_route.aborted_reason == "blockedbyclient"
    assert blocked_route.continued is False

    # Allowed public URL fetches with max_redirects=0 and fulfills
    ok_resp = SimpleNamespace(status=200, headers={"content-type": "application/javascript"})
    allowed_route = _FakeRoute("https://example.com/subresource.js", fetch_response=ok_resp)
    await handler(allowed_route)
    assert allowed_route.fetch_calls == [{"max_redirects": 0}]
    assert allowed_route.fulfilled_response is ok_resp
    assert allowed_route.aborted_reason is None

    # 302 redirect from allowed public URL to loopback MUST be aborted
    redirect_resp = SimpleNamespace(
        status=302,
        headers={"Location": "http://127.0.0.1/admin"},
    )
    redirect_route = _FakeRoute("https://example.com/redirect", fetch_response=redirect_resp)
    await handler(redirect_route)
    assert redirect_route.fetch_calls == [{"max_redirects": 0}]
    assert redirect_route.aborted_reason == "blockedbyclient"
    assert redirect_route.fulfilled_response is None

    # Post-goto backstop blocks navigation that landed on a disallowed final response.url
    monkeypatch.setattr(scraper, "_browser", _FakeBrowser(final_url="http://127.0.0.1/internal"))
    blocked_nav = await scraper._scrape_with_playwright("https://example.com/article")
    assert blocked_nav["extraction_successful"] is False
    assert "egress policy" in str(blocked_nav.get("error") or "")


# =============================================================================
# 4. P0-14 — Four fail-open security / integrity swallowing bugs
# =============================================================================


@pytest.mark.unit
def test_mcp_write_tool_classifier_fails_closed_on_malformed_metadata():
    from tldw_Server_API.app.core.MCP_unified.modules.base import BaseModule, ModuleConfig

    class _DummyModule(BaseModule):
        async def on_initialize(self):
            return None

        async def on_shutdown(self):
            return None

        async def check_health(self):
            return {"status": "ok"}

        async def get_tools(self):
            return []

        async def execute_tool(self, tool_name, arguments, context=None):
            return {}

    mod = _DummyModule(ModuleConfig(name="dummy", description="dummy"))
    # Malformed metadata must NEVER classify a write tool as read-only
    assert mod.is_write_tool_def({"name": "delete_user", "metadata": "not-a-dict"}) is True
    assert mod.is_write_tool_def({"name": "ingest_document", "metadata": ["bad"]}) is True
    assert mod.is_write_tool_def({"name": "update_record", "metadata": {"category": 12345}}) is True
    assert mod.is_write_tool_call("delete_user", {}, tool_def={"name": "delete_user", "metadata": "bad"}) is True

    # Valid read-only tool still classifies as False
    assert mod.is_write_tool_def({"name": "list_notes", "metadata": {"category": "read"}}) is False

    # Raising is_write_tool_def in BaseModule.is_write_tool_call fails closed even for read-like names
    class _RaisingDefModule(_DummyModule):
        def is_write_tool_def(self, tool_def):
            raise RuntimeError("boom")

    raising_mod = _RaisingDefModule(ModuleConfig(name="raising", description="raising"))
    assert raising_mod.is_write_tool_call("delete_item", {}, tool_def={"name": "delete_item"}) is True
    assert raising_mod.is_write_tool_call("get_status", {}, tool_def={"name": "get_status"}) is True

    # Enforcement layer (ToolExecutionSecurity) fails closed when custom is_write_tool_call raises
    import re as _re

    from tldw_Server_API.app.core.MCP_unified.tool_execution.security import ToolExecutionSecurity

    class _RaisingCallModule(_DummyModule):
        def is_write_tool_call(self, tool_name, arguments, tool_def=None):
            raise RuntimeError("classifier crashed")

    sec = ToolExecutionSecurity(
        dependencies=SimpleNamespace(module_registry=None, rbac_policy=None, metrics=None),
        tool_name_re=_re.compile(r"^[a-zA-Z0-9_.:-]+$"),
        prepared_call_secret=b"test-secret",
        noncritical_exceptions=(RuntimeError, ValueError, TypeError, AttributeError),
    )
    crashing_mod = _RaisingCallModule(ModuleConfig(name="crashing", description="crashing"))
    assert sec.classify_write_tool_call(crashing_mod, "get_status", {}, {"name": "get_status"}) is True
    assert (
        sec.resolve_write_classification(
            crashing_mod,
            "get_status",
            {},
            {"name": "get_status"},
            fallback_to_name_heuristic=True,
        )
        is True
    )
    assert (
        sec.resolve_write_classification(
            crashing_mod,
            "get_status",
            {},
            {"name": "get_status"},
            fallback_to_name_heuristic=False,
        )
        is True
    )


@pytest.mark.unit
def test_setup_acp_sh_syntax_and_fail_closed_checksum(tmp_path):
    script = WORKTREE_ROOT / "Helper_Scripts" / "setup_acp.sh"
    assert script.is_file()

    # Valid bash syntax
    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=10)
    assert syntax.returncode == 0, syntax.stderr

    # Create mock bin dir with fake curl (binary download succeeds, checksum 404 fails)
    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir()
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        "#!/usr/bin/env bash\n"
        "for arg in \"$@\"; do\n"
        "  if [[ \"$arg\" == *.sha256 ]]; then\n"
        "    exit 22\n"
        "  fi\n"
        "done\n"
        "out=\"\"\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ \"$1\" == \"-o\" ]]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "if [[ -n \"$out\" ]]; then echo '#!/bin/sh' > \"$out\"; fi\n"
        "printf '200'\n"
    )
    fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IXUSR)

    install_dir = tmp_path / "install_fail_download"
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    res_dl = subprocess.run(
        ["bash", str(script), "--version", "v0.0.1", "--install-dir", str(install_dir)],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    assert res_dl.returncode != 0, f"Expected fail-closed exit when checksum missing: {res_dl.stdout} {res_dl.stderr}"
    assert not (install_dir / "tldw-agent-acp").exists()

    # Checksum download succeeds, but neither sha256sum nor shasum is on PATH -> MUST fail closed
    bin_no_hash = tmp_path / "mock_bin_no_hash"
    bin_no_hash.mkdir()
    fake_curl_ok = bin_no_hash / "curl"
    fake_curl_ok.write_text(
        "#!/usr/bin/env bash\n"
        "for arg in \"$@\"; do\n"
        "  if [[ \"$arg\" == *.sha256 ]]; then\n"
        "    echo 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  tldw-agent-acp'\n"
        "    exit 0\n"
        "  fi\n"
        "done\n"
        "out=\"\"\n"
        "while [[ $# -gt 0 ]]; do\n"
        "  if [[ \"$1\" == \"-o\" ]]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "if [[ -n \"$out\" ]]; then echo '#!/bin/sh' > \"$out\"; fi\n"
        "printf '200'\n"
    )
    fake_curl_ok.chmod(fake_curl_ok.stat().st_mode | stat.S_IXUSR)
    # Symlink minimal core utilities EXCEPT sha256sum/shasum
    for cmd in ("bash", "uname", "mkdir", "rm", "awk", "mv", "chmod"):
        for candidate in (f"/bin/{cmd}", f"/usr/bin/{cmd}"):
            if os.path.exists(candidate):
                os.symlink(candidate, bin_no_hash / cmd)
                break

    install_dir_no_hash = tmp_path / "install_no_hash"
    res_no_hash = subprocess.run(
        [str(bin_no_hash / "bash"), str(script), "--version", "v0.0.1", "--install-dir", str(install_dir_no_hash)],
        capture_output=True,
        text=True,
        env={"PATH": str(bin_no_hash)},
        timeout=15,
    )
    assert res_no_hash.returncode != 0, (
        f"Expected fail-closed exit when no sha256 tool installed: {res_no_hash.stdout} {res_no_hash.stderr}"
    )
    assert not (install_dir_no_hash / "tldw-agent-acp").exists()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_pii_redaction_fails_closed_in_moderation_and_audit(monkeypatch):
    from tldw_Server_API.app.core.Audit import unified_audit_service as audit_mod
    from tldw_Server_API.app.core.Workflows.adapters.llm import moderation as mod_adapter

    # 1. Policy check adapter preview fails closed
    monkeypatch.setattr(
        audit_mod.PIIDetector,
        "redact",
        lambda self, text, **kw: (_ for _ in ()).throw(RuntimeError("redactor down")),
    )
    out = await mod_adapter.run_policy_check_adapter(
        {"text_source": "inputs", "redact_preview": True},
        {"inputs": {"text": "Secret SSN 123-45-6789 and email alice@example.com"}},
    )
    assert out["preview"] == "[REDACTION_FAILED]"
    assert "123-45-6789" not in out["preview"]
    assert "alice@example.com" not in out["preview"]

    # 2. Audit PIIDetector.redact_obj fails closed when both primary and fallback raise
    detector = audit_mod.PIIDetector()
    monkeypatch.setattr(
        detector,
        "_redact_value",
        lambda value, placeholder_format: (_ for _ in ()).throw(RuntimeError("regex failure")),
    )
    result = detector.redact_obj({"email": "alice@example.com"})
    assert result == "[REDACTION_FAILED]"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_scheduler_leader_election_fails_closed_on_tz_and_corrupt_timestamp(tmp_path):
    from tldw_Server_API.app.core.Scheduler.backends.sqlite_backend import SQLiteBackend
    from tldw_Server_API.app.core.Scheduler.config import SchedulerConfig
    from tldw_Server_API.app.core.Scheduler.core.leader_election import LeaderElection

    db_file = tmp_path / "scheduler_leader.db"
    cfg = SchedulerConfig(database_url=f"sqlite:///{db_file}")
    backend = SQLiteBackend(cfg)
    await backend.connect()
    try:
        assert await backend.acquire_leader("svc-a", "node-1", ttl=60) is True

        # Replace acquired_at with a timezone-aware current UTC timestamp (+00:00)
        aware_now = datetime.now(timezone.utc).isoformat()
        await backend._connection.execute(
            "UPDATE service_leaders SET acquired_at = ? WHERE service_name = ?",
            (aware_now, "svc-a"),
        )
        await backend._connection.commit()

        # node-2 must NOT steal leadership from active node-1 due to naive/aware TypeError
        assert await backend.acquire_leader("svc-a", "node-2", ttl=60) is False

        # Replace acquired_at with a corrupt/unparseable timestamp -> must fail closed (NOT steal)
        # AND heal acquired_at to a valid ISO timestamp while preserving leader_id so TTL expiry recovers.
        await backend._connection.execute(
            "UPDATE service_leaders SET acquired_at = ? WHERE service_name = ?",
            ("not-a-timestamp", "svc-a"),
        )
        await backend._connection.commit()
        assert await backend.acquire_leader("svc-a", "node-2", ttl=60) is False

        cursor = await backend._connection.execute(
            "SELECT leader_id, acquired_at FROM service_leaders WHERE service_name = ?",
            ("svc-a",),
        )
        healed_leader, healed_ts = await cursor.fetchone()
        assert healed_leader == "node-1"
        assert healed_ts != "not-a-timestamp"
        datetime.fromisoformat(healed_ts)  # Must now parse cleanly

        # Once TTL elapses on the healed timestamp, node-2 CAN acquire leadership
        assert await backend.acquire_leader("svc-a", "node-2", ttl=0) is True

        # LeaderElection.is_leader logs error instead of silent swallow
        class _BrokenBackend:
            async def renew_leader(self, resource, leader_id, ttl):
                raise RuntimeError("db unavailable")

        le = LeaderElection(_BrokenBackend(), cfg, instance_id="node-1")
        assert await le.is_leader("svc-a") is False
    finally:
        await backend.disconnect()


# =============================================================================
# 5. P1-13 — Egress & ACP Azure IMDS, special IPv6 ranges, bounded DNS cache
# =============================================================================


@pytest.mark.unit
def test_egress_and_acp_block_azure_imds_and_special_ipv6_and_bound_dns_cache(monkeypatch):
    from tldw_Server_API.app.core.Agent_Client_Protocol import hardening as acp_hardening
    from tldw_Server_API.app.core.Utils import egress as egress_mod

    special_ips = [
        "168.63.129.16",      # Azure WireServer / IMDS
        "100.100.100.200",    # Alibaba Cloud metadata
        "::127.0.0.1",        # ::/96 IPv4-compatible IPv6
        "::169.254.169.254",  # ::/96 IPv4-compatible metadata
        "2002:7f00:0001::1",  # 2002::/16 6to4
        "fec0::1",            # fec0::/10 deprecated site-local
    ]
    for raw_ip in special_ips:
        assert egress_mod._is_private_ip(raw_ip) is True, f"egress._is_private_ip missed {raw_ip}"
        assert acp_hardening._is_blocked_ip(ipaddress.ip_address(raw_ip)) is True, (
            f"ACP _is_blocked_ip missed {raw_ip}"
        )

    assert acp_hardening._is_blocked_ip(ipaddress.ip_address("::ffff:168.63.129.16")) is True
    # CGNAT / Tailscale (100.64.0.0/10) must NOT be blocked in ACP hardening
    assert acp_hardening._is_blocked_ip(ipaddress.ip_address("100.64.0.1")) is False

    # DNS cache bounding in ACP hardening uses OrderedDict FIFO eviction
    from collections import OrderedDict

    assert isinstance(acp_hardening._DNS_RESOLUTION_CACHE, OrderedDict)
    acp_hardening._DNS_RESOLUTION_CACHE.clear()
    monkeypatch.setattr(acp_hardening, "ACP_MCP_DNS_CACHE_MAX_ENTRIES", 5)
    monkeypatch.setattr(acp_hardening, "ACP_MCP_DNS_CACHE_TTL_SECONDS", 60.0)
    monkeypatch.setattr(
        acp_hardening.socket,
        "getaddrinfo",
        lambda host, port, type=0: [(2, 1, 6, "", ("93.184.216.34", 0))],
    )
    for i in range(20):
        addrs = acp_hardening._resolved_hostname_addresses(f"host-{i}.example.test")
        assert addrs == ("93.184.216.34",)
    assert len(acp_hardening._DNS_RESOLUTION_CACHE) <= 5
    assert list(acp_hardening._DNS_RESOLUTION_CACHE.keys()) == [
        f"host-{i}.example.test" for i in range(15, 20)
    ]
    acp_hardening._DNS_RESOLUTION_CACHE.clear()


# =============================================================================
# 6. P1-14 — XML entity expansion, ReDoS protection, ast.Pow removal
# =============================================================================


@pytest.mark.unit
@pytest.mark.asyncio
async def test_xml_transform_rejects_entities_and_allows_harmless_doctype():
    from tldw_Server_API.app.core.Workflows.adapters.text.transform import run_xml_transform_adapter

    dtd_xml = '<!DOCTYPE root [<!ENTITY a "hello">]><root>&a;</root>'
    res = await run_xml_transform_adapter({"xml": dtd_xml, "xpath": "//root"}, {})
    assert res.get("error") == "xml_dtd_forbidden"
    assert res.get("results") == []

    # Lowercase entity declaration also rejected
    res_lower = await run_xml_transform_adapter(
        {"xml": '<!doctype x [<!entity e "1">]><x>&e;</x>', "xpath": "//x"},
        {},
    )
    assert res_lower.get("error") == "xml_dtd_forbidden"

    # Harmless XHTML/SVG DOCTYPE without entities parses cleanly (with resolve_entities=False, load_dtd=False)
    harmless_doctype = '<!DOCTYPE html><html><body><p>ok</p></body></html>'
    res_doctype = await run_xml_transform_adapter({"xml": harmless_doctype, "xpath": "//p"}, {})
    assert res_doctype.get("count") == 1
    assert res_doctype["results"][0]["text"] == "ok"

    # Safe XML still succeeds
    ok = await run_xml_transform_adapter({"xml": "<root><item>ok</item></root>", "xpath": "//item"}, {})
    assert ok.get("count") == 1
    assert ok["results"][0]["text"] == "ok"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_regex_extract_matches_stdlib_finditer_and_handles_non_ascii():
    import re as _re

    from tldw_Server_API.app.core.Workflows.adapters.text.transform import run_regex_extract_adapter

    cases = [
        (r"\b\w", "ab cd", 2),
        (r"(?<!\d)\d", "12 34", 2),
        (r"\A\w", "abc", 1),
        (r"\w+", " ".join(["café\u00e9"] * 24), 24),  # 143 chars of accented non-ASCII text
    ]
    for pattern, text, expected_count in cases:
        res = await run_regex_extract_adapter({"text": text, "pattern": pattern}, {})
        assert "error" not in res, f"Unexpected error for {pattern!r}: {res}"
        expected = [
            {"full": m.group(0), "start": m.start(), "end": m.end()}
            for m in _re.finditer(pattern, text)
        ]
        assert len(expected) == expected_count
        assert res["count"] == expected_count
        assert res["matches"] == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_regex_extract_and_chat_dictionaries_guard_against_redos(monkeypatch):
    from tldw_Server_API.app.api.v1.endpoints.chat_dictionaries import (
        _analyze_pattern_conflicts,
        _detect_pair_conflict,
    )
    from tldw_Server_API.app.core.Web_Scraping import safe_regex as safe_regex_mod
    from tldw_Server_API.app.core.Workflows.adapters.text.transform import run_regex_extract_adapter

    evil_pattern = r"(a|aa)+b"
    evil_input = "a" * 60 + "!"

    t0 = time.monotonic()
    res = await run_regex_extract_adapter({"text": evil_input, "pattern": evil_pattern}, {})
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"regex_extract took too long: {elapsed:.2f}s"
    assert res.get("error") == "regex_timeout"

    # Oversized input is rejected immediately
    too_big = await run_regex_extract_adapter({"text": "a" * 70_000, "pattern": r"a+"}, {})
    assert too_big.get("error") == "regex_too_large"

    # Chat dictionaries pair conflict check must also complete rapidly under safe_regex
    t1 = time.monotonic()
    _detect_pair_conflict(
        {"id": 1, "type": "literal", "pattern": evil_input},
        {"id": 2, "type": "regex", "pattern": evil_pattern},
    )
    elapsed_dict = time.monotonic() - t1
    assert elapsed_dict < 2.0, f"_detect_pair_conflict took too long: {elapsed_dict:.2f}s"

    # _analyze_pattern_conflicts skips timed-out entries on subsequent pairs and respects budget
    t2 = time.monotonic()
    entries = [{"id": 1, "type": "regex", "pattern": evil_pattern}] + [
        {"id": idx, "type": "literal", "pattern": evil_input} for idx in range(2, 25)
    ]
    _analyze_pattern_conflicts(entries, max_duration_s=1.0)
    assert time.monotonic() - t2 < 1.5

    # Verify timeout result from safe_regex maps cleanly to regex_timeout
    monkeypatch.setattr(
        safe_regex_mod,
        "finditer_untrusted",
        lambda *a, **kw: safe_regex_mod.SafeRegexFindIterResult(code="regex_timeout"),
    )
    timeout_res = await run_regex_extract_adapter({"text": "abc", "pattern": r"a+"}, {})
    assert timeout_res == {"error": "regex_timeout", "matches": [], "count": 0}


@pytest.mark.unit
def test_program_evaluator_rejects_pow_and_string_memory_dos_in_constraints():
    from tldw_Server_API.app.core.Prompt_Management.prompt_studio.program_evaluator import ProgramEvaluator

    evaluator = ProgramEvaluator()
    assert evaluator._safe_eval_constraint("x + y > 5", {"x": 3, "y": 4}) is True
    assert evaluator._safe_eval_constraint("0 <= x <= 10 and x // 2 == 1", {"x": 3}) is True
    assert evaluator._safe_eval_constraint("status == 'ok'", {"status": "ok"}) is True
    assert evaluator._safe_eval_constraint("9 ** 9 ** 9 > 0", {}) is False
    assert evaluator._safe_eval_constraint("x ** 2 > 0", {"x": 3}) is False
    # String multiply and % formatting memory DoS must be rejected immediately
    assert evaluator._safe_eval_constraint("'a' * 9999999999 == ''", {}) is False
    assert evaluator._safe_eval_constraint("'%999999999d' % 1 == ''", {}) is False
    assert evaluator._safe_eval_constraint("1e15 > 0", {}) is False
    assert evaluator._safe_eval_constraint("True + 1 == 2", {}) is False


# =============================================================================
# 7. P1-15 & P2 — Worktree env, bounded uploads, zip limits, email XSS, timeouts
# =============================================================================


@pytest.mark.unit
def test_worktree_safe_env_uses_allowlist_and_blocks_loader_injection(monkeypatch):
    from tldw_Server_API.app.core.Sandbox.runners.worktree_runner import WorktreeRunner

    monkeypatch.setenv("POSTGRES_PASSWORD", "db-secret")
    monkeypatch.setenv("CUSTOM_APP_SECRET", "app-secret")
    env = WorktreeRunner._safe_env(
        {
            "SAFE_VAR": "1",
            "LD_PRELOAD": "/nonexistent/evil.so",
            "DYLD_INSERT_LIBRARIES": "/nonexistent/evil.dylib",
            "POSTGRES_PASSWORD": "override-secret",
        }
    )
    assert "POSTGRES_PASSWORD" not in env
    assert "CUSTOM_APP_SECRET" not in env
    assert "LD_PRELOAD" not in env
    assert "DYLD_INSERT_LIBRARIES" not in env
    assert env.get("SAFE_VAR") == "1"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bounded_upload_reads_watchlists_and_prompt_studio(monkeypatch):
    from starlette.datastructures import UploadFile

    from tldw_Server_API.app.api.v1.endpoints import watchlists as watchlists_ep
    from tldw_Server_API.app.api.v1.endpoints.prompt_studio import (
        prompt_studio_test_cases as ps_tc_ep,
    )

    monkeypatch.setenv("WATCHLISTS_OPML_MAX_BYTES", "64")
    big_opml = UploadFile(filename="feeds.opml", file=io.BytesIO(b"<opml>" + b"a" * 200 + b"</opml>"))
    with pytest.raises(HTTPException) as exc_wl:
        await watchlists_ep.import_sources_opml(
            request=SimpleNamespace(),
            file=big_opml,
            current_user=SimpleNamespace(id=1, tenant_id="default"),
            db=SimpleNamespace(),
        )
    assert exc_wl.value.status_code == 413

    monkeypatch.setenv("PROMPT_STUDIO_IMPORT_MAX_BYTES", "64")
    monkeypatch.setattr(
        "tldw_Server_API.app.api.v1.API_Deps.prompt_studio_deps.require_project_write_access",
        AsyncMock(return_value=None),
    )
    big_csv = UploadFile(filename="cases.csv", file=io.BytesIO(b"input,expected\n" + b"x" * 200))
    with pytest.raises(HTTPException) as exc_ps:
        await ps_tc_ep.import_test_cases_csv_upload(
            project_id=1,
            file=big_csv,
            db=SimpleNamespace(),
            security_config=SimpleNamespace(),
            user_context={"user_id": "1"},
        )
    assert exc_ps.value.status_code == 413


@pytest.mark.unit
def test_document_processing_zip_extract_enforces_size_count_and_ratio_caps(tmp_path, monkeypatch):
    from tldw_Server_API.app.services import document_processing_service as dps

    # 1. Exceed max member count
    many_zip = tmp_path / "many.zip"
    with zipfile.ZipFile(many_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for i in range(6):
            zf.writestr(f"f{i}.txt", "ok")
    monkeypatch.setenv("DOCUMENT_ZIP_MAX_MEMBERS", "5")
    with pytest.raises(RuntimeError, match="member"):
        dps._extract_zip_and_combine(str(many_zip))
    monkeypatch.delenv("DOCUMENT_ZIP_MAX_MEMBERS", raising=False)

    # 2. Exceed per-member size cap
    member_zip = tmp_path / "big_member.zip"
    with zipfile.ZipFile(member_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("big.txt", "a" * 2048)
    monkeypatch.setenv("DOCUMENT_ZIP_MAX_MEMBER_BYTES", "1024")
    with pytest.raises(RuntimeError, match="size"):
        dps._extract_zip_and_combine(str(member_zip))
    monkeypatch.delenv("DOCUMENT_ZIP_MAX_MEMBER_BYTES", raising=False)

    # 3. Exceed total extracted size cap across multiple members
    total_zip = tmp_path / "big_total.zip"
    with zipfile.ZipFile(total_zip, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("a.txt", "a" * 600)
        zf.writestr("b.txt", "b" * 600)
    monkeypatch.setenv("DOCUMENT_ZIP_MAX_TOTAL_BYTES", "1000")
    with pytest.raises(RuntimeError, match="total|size"):
        dps._extract_zip_and_combine(str(total_zip))
    monkeypatch.delenv("DOCUMENT_ZIP_MAX_TOTAL_BYTES", raising=False)

    # 4. High compression ratio zip bomb
    bomb_zip = tmp_path / "bomb.zip"
    with zipfile.ZipFile(bomb_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("zeros.txt", "0" * (256 * 1024))
    monkeypatch.setenv("DOCUMENT_ZIP_MAX_COMPRESSION_RATIO", "50")
    with pytest.raises(RuntimeError, match="ratio"):
        dps._extract_zip_and_combine(str(bomb_zip))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_email_service_autoescapes_html_in_all_templates(monkeypatch):
    from tldw_Server_API.app.core.AuthNZ.email_service import EmailService

    monkeypatch.setenv("SINGLE_USER_TEST_API_KEY", "tldw_test_key_0123456789abcdef")
    service = EmailService()
    captured: list[tuple[str, str]] = []

    async def _capture_send(to_email, subject, html_body, text_body=None, **kwargs):
        captured.append((kwargs.get("_template", ""), html_body))
        return True

    monkeypatch.setattr(service, "send_email", _capture_send)
    xss_payload = '<script>alert("xss")</script>'

    await service.send_verification_email("u@example.com", xss_payload, "tok1")
    await service.send_account_locked_email(
        to_email="u@example.com",
        username=xss_payload,
        magic_token="tok2",
        expires_in_minutes=15,
        locked_at=datetime.now(timezone.utc),
        device=xss_payload,
        ip_address="1.2.3.4",
    )
    await service.send_admin_reauth_email(
        to_email="u@example.com",
        reauth_token="tok3",
        expires_in_minutes=10,
        username=xss_payload,
    )
    await service.send_user_invitation_email(
        to_email="u@example.com",
        invite_token="tok4",
        role=xss_payload,
    )
    await service.send_mfa_enabled_email("u@example.com", xss_payload, ip_address=xss_payload)
    await service.send_email_changed_email(
        to_email="u@example.com",
        username=xss_payload,
        new_email="new@example.com",
        ip_address=xss_payload,
    )

    assert len(captured) == 6
    for tpl_name, html_body in captured:
        assert "<script>" not in html_body, f"Unescaped HTML found in {tpl_name} email template"
        assert "&lt;script&gt;" in html_body, f"Expected escaped payload in {tpl_name} email template"


@pytest.mark.unit
def test_subprocess_calls_specify_explicit_timeouts(monkeypatch):
    # 1. System_Checks_Lib.cuda_check
    from tldw_Server_API.app.core.Utils import System_Checks_Lib as sys_checks

    seen_timeouts: dict[str, object] = {}
    monkeypatch.setattr(sys_checks.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def _fake_check_output(cmd, **kwargs):
        seen_timeouts["cuda_check"] = kwargs.get("timeout")
        return "CUDA Version: 12.4"

    monkeypatch.setattr(sys_checks.subprocess, "check_output", _fake_check_output)
    assert sys_checks.cuda_check() is True
    assert isinstance(seen_timeouts.get("cuda_check"), (int, float)) and seen_timeouts["cuda_check"] > 0

    # 2. Audio_Transcription_Parakeet_MLX.install_parakeet_mlx
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import (
        Audio_Transcription_Parakeet_MLX as parakeet_mlx,
    )

    monkeypatch.setattr(parakeet_mlx, "IS_MACOS", True)
    monkeypatch.setattr(parakeet_mlx, "check_parakeet_mlx_installed", lambda: False)

    def _fake_pip_run(cmd, **kwargs):
        seen_timeouts["parakeet_mlx"] = kwargs.get("timeout")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(parakeet_mlx.subprocess, "run", _fake_pip_run)
    assert parakeet_mlx.install_parakeet_mlx() is True
    assert isinstance(seen_timeouts.get("parakeet_mlx"), (int, float)) and seen_timeouts["parakeet_mlx"] > 0

    # 3. DB_Backups._run_postgres_tool with timeout_seconds=None (default, custom env, and 0=unlimited)
    from tldw_Server_API.app.core.DB_Management import DB_Backups as db_backups

    def _fake_pg_run(cmd, **kwargs):
        seen_timeouts["db_backups"] = kwargs.get("timeout")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.delenv("DB_BACKUP_SUBPROCESS_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(db_backups.subprocess, "run", _fake_pg_run)
    db_backups._run_postgres_tool(["/usr/bin/pg_dump"], env={}, timeout_seconds=None)
    assert isinstance(seen_timeouts.get("db_backups"), (int, float)) and seen_timeouts["db_backups"] > 0

    monkeypatch.setenv("DB_BACKUP_SUBPROCESS_TIMEOUT_SECONDS", "120")
    db_backups._run_postgres_tool(["/usr/bin/pg_dump"], env={}, timeout_seconds=None)
    assert seen_timeouts["db_backups"] == 120.0

    monkeypatch.setenv("DB_BACKUP_SUBPROCESS_TIMEOUT_SECONDS", "0")
    db_backups._run_postgres_tool(["/usr/bin/pg_dump"], env={}, timeout_seconds=None)
    assert seen_timeouts["db_backups"] is None

    # Distinct timeout error message in create_postgres_backup
    monkeypatch.setenv("DB_BACKUP_SUBPROCESS_TIMEOUT_SECONDS", "5")
    monkeypatch.setattr(db_backups, "_pg_dump_path", lambda: "/usr/bin/pg_dump")
    monkeypatch.setattr(db_backups, "_resolve_backup_dir", lambda d: str(d))
    monkeypatch.setattr(
        db_backups,
        "_run_postgres_tool",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["pg_dump"], 5)),
    )
    fake_backend = SimpleNamespace(
        backend_type=db_backups.BackendType.POSTGRESQL,
        config=SimpleNamespace(
            connection_string=None,
            pg_host="localhost",
            pg_port=5432,
            pg_user="postgres",
            pg_database="testdb",
            pg_password=None,
            pg_sslmode=None,
            connect_timeout=5,
        ),
    )
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_backup_dir:
        timeout_msg = db_backups.create_postgres_backup(fake_backend, tmp_backup_dir)
    assert "timed out" in timeout_msg.lower()

    # 4. DockerRunner.start_run image inspect & docker cp subprocess calls include timeout=
    import textwrap

    from tldw_Server_API.app.core.Sandbox.runners import docker_runner

    source = textwrap.dedent(inspect.getsource(docker_runner.DockerRunner.start_run))
    tree = ast.parse(source)
    docker_sub_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"check_output", "check_call"}:
                has_timeout = any(kw.arg == "timeout" for kw in node.keywords)
                docker_sub_calls.append((node.func.attr, has_timeout))
    assert len(docker_sub_calls) >= 2
    assert all(has_t for _, has_t in docker_sub_calls), f"Missing timeout in DockerRunner.start_run: {docker_sub_calls}"
