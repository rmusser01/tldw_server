"""Verify mounted endpoint contracts through the setup client's HTTP boundary."""

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from tldw_Server_API.cli.wizard import profile_verify as verify
from tldw_Server_API.cli.wizard.profiles import normalize_profile


@pytest.fixture
def server(monkeypatch, tmp_path: Path):
    """Serve the control plane and override individual responses without external I/O."""
    monkeypatch.delenv("QUICKSTART_URL", raising=False)
    responses = {
        "/health": httpx.Response(200, json={"status": "ok"}),
        "/ready": httpx.Response(200, json={"status": "ready"}),
        "/docs": httpx.Response(200, text='<html><div id="swagger-ui"></div></html>'),
        "/api/v1/config/quickstart": httpx.Response(307, headers={"location": "/docs"}),
        "/api/v1/auth/me": httpx.Response(200, json={"id": 1, "username": "example", "is_active": True}),
        "/api/v1/setup/first-run/state": httpx.Response(404),
    }
    seen = []

    def handle(request):
        seen.append(request)
        result = responses[request.url.path]
        return result(request) if callable(result) else result

    real_client = verify._verification_client
    monkeypatch.setattr(
        verify,
        "_verification_client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handle), **kwargs),
    )

    def run(profile="local-single", *, webui_url=None, check_provider=False):
        return verify.run_profile_checks(
            profile=normalize_profile(profile),
            base_url="http://example.test",
            webui_url=webui_url,
            env_path=tmp_path / ".env",
            first_value=False,
            check_provider=check_provider,
            timeout=1.0,
        )

    return responses, seen, run


@pytest.mark.parametrize("path", ["/health", "/ready", "/api/v1/auth/me", "/docs", "/api/v1/config/quickstart"])
@pytest.mark.parametrize("wrong", ["redirect", "wrong_body"])
def test_invalid_required_response_fails_without_echoing_body(server, path, wrong):
    responses, _, run = server
    responses[path] = (
        httpx.Response(307, headers={"location": "/login"})
        if wrong == "redirect"
        else httpx.Response(200, json={"message": "unrelated example response"})
    )
    result = run()
    assert result["status"] == "error"
    assert "unrelated example response" not in json.dumps(result)


@pytest.mark.parametrize("mode", ["local-single", "docker-multi-postgres"])
def test_authenticated_operator_readiness_and_documented_quickstart_redirect(server, monkeypatch, mode):
    responses, seen, run = server
    marker = uuid4().hex
    monkeypatch.setenv("SINGLE_USER_API_KEY", marker)
    monkeypatch.setenv("ADMIN_USERNAME", "example")
    monkeypatch.setenv("ADMIN_PASSWORD", marker)
    responses["/api/v1/auth/login"] = httpx.Response(200, json={"access_token": marker})
    result = run(mode)
    assert result["status"] == "ok"
    (ready,) = [req for req in seen if req.url.path == "/ready"]
    if mode == "local-single":
        assert ready.headers.get("X-API-KEY") == marker
    else:
        assert ready.headers.get("Authorization") == f"Bearer {marker}"
    assert marker not in json.dumps(result)


def test_old_marker_and_echoed_query_do_not_prove_new_search_visibility(server):
    responses, seen, _ = server
    responses["/api/v1/media/add"] = httpx.Response(200, json={"results": [{"status": "Success", "db_id": 13}]})

    def stale(request):
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": 12,
                        "content": "tldw-onboarding-verification-unique",
                        "query": json.loads(request.content)["query"],
                    }
                ]
            },
        )

    responses["/api/v1/media/search"] = stale
    result = verify._first_value_check("http://example.test", {}, 0.05)
    assert not result["ok"]
    assert len(seen) <= 3


def test_accepted_http_response_with_failed_ingest_does_not_trigger_search(server):
    responses, seen, _ = server
    responses["/api/v1/media/add"] = httpx.Response(200, json={"results": [{"status": "Error", "db_id": 13}]})
    responses["/api/v1/media/search"] = httpx.Response(200, json={"items": []})
    result = verify._first_value_check("http://example.test", {}, 0.1)
    assert result["ingest"] == "error" and not result["ok"]
    assert len(seen) == 1


def test_new_sample_is_visible_after_one_retry_and_verified_from_detail(server):
    responses, seen, _ = server
    phrases = []

    def search(request):
        query = json.loads(request.content)["query"]
        assert query.encode() in seen[0].content
        phrases.append(query)
        return httpx.Response(200, json={"items": [] if len(phrases) == 1 else [{"id": 13}]})

    responses["/api/v1/media/add"] = httpx.Response(200, json={"results": [{"status": "Success", "db_id": 13}]})
    responses["/api/v1/media/search"] = search
    responses["/api/v1/media/13"] = lambda req: httpx.Response(
        200, json={"media_id": 13, "content": {"text": f"verified {phrases[0]}"}}
    )
    result = verify._first_value_check("http://example.test", {}, 1.5)
    assert result["ok"] and len(phrases) == 2 and phrases[0] == phrases[1]
    assert phrases[0] not in json.dumps(result)


def test_late_search_response_does_not_extend_budget(server, monkeypatch):
    responses, seen, _ = server
    now = [0.0]
    monkeypatch.setattr(verify, "monotonic", lambda: now[0])

    def late(request):
        now[0] = 1.1
        return httpx.Response(200, json={"items": [{"id": 6, "content": json.loads(request.content)["query"]}]})

    responses["/api/v1/media/add"] = httpx.Response(200, json={"db_id": 6})
    responses["/api/v1/media/search"] = late
    assert not verify._first_value_check("http://example.test", {}, 1.0)["ok"]
    assert len(seen) == 2


def test_configured_quickstart_redirect_is_checked_without_following(server, monkeypatch):
    responses, seen, run = server
    target = "https://docs.example.test/start"
    monkeypatch.setenv("QUICKSTART_URL", target)
    responses["/api/v1/config/quickstart"] = httpx.Response(307, headers={"location": target})
    assert run()["status"] == "ok"
    assert all(request.url.host == "example.test" for request in seen)


def test_distinct_markers_per_verification(server):
    responses, seen, _ = server
    responses["/api/v1/media/add"] = httpx.Response(200, json={"db_id": 6})
    responses["/api/v1/media/search"] = lambda request: httpx.Response(
        200, json={"items": [{"id": 6, "content": json.loads(request.content)["query"]}]}
    )
    for _ in range(2):
        assert verify._first_value_check("http://example.test", {}, 1.0)["ok"]
    assert json.loads(seen[1].content)["query"] != json.loads(seen[3].content)["query"]
