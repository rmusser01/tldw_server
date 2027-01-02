"""Wire compatibility for the four known-total VN list routes."""

from __future__ import annotations

import json
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from tldw_Server_API.app.api.v1.endpoints import vn_policy, vn_scripts
from tldw_Server_API.app.api.v1.utils.vn_pagination import vn_pagination_payload

_PROFILE = {
    "profile_id": "a",
    "display_name": "A",
    "description": None,
    "definition": {},
    "version": 1,
    "builtin": True,
    "disabled": False,
}
_SCRIPT = {
    "id": 7,
    "title": "A",
    "description": None,
    "status": "published",
    "primary_asset_pack_id": 1,
    "policy_profile_id": "a",
    "generation_profile_id": "b",
    "generation_profiles": {},
    "content_rating": "general",
}
_VERSION = {
    "id": 1,
    "script_id": 7,
    "version_number": 1,
    "label": None,
    "draft_revision": 1,
    "program": {},
    "asset_pack_id": 1,
    "manifest_snapshot_id": 1,
    "policy_snapshot_id": 1,
    "generation_profile_snapshot_id": 1,
    "generation_profile_snapshots": {},
    "script_defaults": {},
    "validation": {},
    "created_at": "2026-01-01",
}


@pytest.fixture(scope="module")
def app() -> FastAPI:
    """Mount both real routers with controlled list results."""
    app = FastAPI()
    app.include_router(vn_policy.router)
    app.include_router(vn_scripts.router)
    return app


@pytest.fixture(scope="module")
def client(app: FastAPI) -> Iterator[TestClient]:
    """Exercise the production FastAPI serializers and request parsing."""
    with TestClient(app) as api:
        yield api


@pytest.mark.parametrize(
    ("path", "item"),
    [
        ("/vn-policy/profiles", _PROFILE),
        ("/vn-policy/generation-profiles", _PROFILE),
        ("/vn-scripts/scripts", _SCRIPT),
        ("/vn-scripts/scripts/7/versions", _VERSION),
    ],
)
@pytest.mark.parametrize(
    ("query", "limit", "offset", "size", "total", "next_offset"),
    [
        ("", 50, 0, 0, 0, None),
        ("?limit=2&offset=2", 2, 2, 2, 5, 4),
        ("?limit=2&offset=4", 2, 4, 1, 5, None),
        ("?limit=2&offset=8", 2, 8, 0, 5, None),
        ("?limit=2", 2, 0, 0, 1, None),
        ("?limit=3", 3, 0, 1, 3, None),
        ("?limit=999", 100, 0, 0, 101, 100),
        ("?limit=0&offset=-1", 1, 0, 1, 2, 1),
    ],
)
def test_vn_list_wire_contract(
    app: FastAPI,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    item: dict[str, Any],
    query: str,
    limit: int,
    offset: int,
    size: int,
    total: int,
    next_offset: int | None,
) -> None:
    """Compare full JSON, including types, under normal and inconsistent totals."""
    rows = [item] * size

    def read(*args: int, **kwargs: Any) -> tuple[list[dict[str, Any]], int]:
        assert (kwargs["limit"], kwargs["offset"]) == (limit, offset)
        return rows, total

    async def profiles(**kwargs: int) -> tuple[list[dict[str, Any]], int]:
        return read(**kwargs)

    service = SimpleNamespace(
        list_policy_profiles=profiles, list_generation_profiles=profiles, list_scripts=read, list_versions=read
    )
    for module in (vn_policy, vn_scripts):
        monkeypatch.setitem(app.dependency_overrides, module._service, lambda: service)

    response = client.get(path + query)
    aliases = {
        "limit": limit,
        "offset": offset,
        "total": total,
        "has_more": next_offset is not None,
        "next_offset": next_offset,
    }
    expected = {"items": rows, **aliases, "pagination": {"mode": "offset", **aliases}}
    assert response.status_code == 200
    assert json.dumps(response.json(), sort_keys=True) == json.dumps(expected, sort_keys=True)
    if not query:
        assert client.get(path + "?limit=invalid").status_code == 422
        assert client.get(path + "?offset=invalid").status_code == 422


def test_vn_pagination_rejects_negative_service_total() -> None:
    """The shared VN payload must still reject invalid totals at the model boundary."""
    with pytest.raises(ValidationError):
        vn_pagination_payload(limit=2, offset=0, total=-1)
