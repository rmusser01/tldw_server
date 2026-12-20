from __future__ import annotations

from datetime import UTC, datetime
from secrets import token_urlsafe

import pytest

from tldw_Server_API.app.api.v1.schemas.connectors import ConnectorSourceCreateRequest
from tldw_Server_API.app.core.External_Sources.onedrive import OneDriveConnector
from tldw_Server_API.app.core.External_Sources.sync_adapter import FileSyncWebhookSubscription


class _Resp:
    def __init__(self, payload: dict):
        self._payload = payload
        self.content = b""

    def json(self):
        return self._payload

    def raise_for_status(self):
        return None

    async def aclose(self):
        return None


@pytest.mark.asyncio
@pytest.mark.unit
async def test_onedrive_delta_returns_drive_and_item_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "value": [
            {
                "id": "item-1",
                "name": "report.pdf",
                "size": 128,
                "eTag": "etag-1",
                "lastModifiedDateTime": "2026-03-01T00:00:00Z",
                "webUrl": "https://onedrive.example/item-1",
                "parentReference": {
                    "driveId": "drive-123",
                    "id": "parent-1",
                    "path": "/drive/root:/Reports",
                },
                "file": {"mimeType": "application/pdf", "hashes": {"quickXorHash": "hash-1"}},
            }
        ],
        "@odata.deltaLink": "https://graph.microsoft.com/v1.0/me/drive/root/delta?token=terminal",
    }

    async def _fake_afetch(*, method, url, headers=None, params=None, timeout=None, allow_redirects=True):
        assert not allow_redirects
        assert method == "GET"
        assert url == "https://graph.microsoft.com/v1.0/me/drive/root/delta"
        return _Resp(payload)

    import tldw_Server_API.app.core.External_Sources.onedrive as onedrive_mod

    monkeypatch.setattr(onedrive_mod, "afetch", _fake_afetch)

    connector = OneDriveConnector(client_id="x", client_secret="y", redirect_base="http://localhost")
    changes, next_cursor, delta_link = await connector.list_changes(
        account={"tokens": {"access_token": "token"}},
        cursor=None,
    )

    first = changes[0]
    assert first.remote_id == "item-1"
    assert first.metadata["drive_id"] == "drive-123"
    assert first.remote_parent_id == "parent-1"
    assert next_cursor is None
    assert delta_link == "https://graph.microsoft.com/v1.0/me/drive/root/delta?token=terminal"


@pytest.mark.unit
def test_connector_source_request_accepts_onedrive_file_sources() -> None:
    payload = ConnectorSourceCreateRequest(
        account_id=1,
        provider="onedrive",
        remote_id="item-1",
        type="file",
    )

    assert payload.provider == "onedrive"
    assert payload.type == "file"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_onedrive_get_item_metadata_url_encodes_remote_id(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, str] = {}

    async def _fake_afetch(*, method, url, headers=None, params=None, timeout=None):
        seen["method"] = method
        seen["url"] = url
        return _Resp(
            {
                "id": "item/../unsafe",
                "name": "unsafe.txt",
                "eTag": "etag-1",
                "file": {"mimeType": "text/plain"},
            }
        )

    import tldw_Server_API.app.core.External_Sources.onedrive as onedrive_mod

    monkeypatch.setattr(onedrive_mod, "afetch", _fake_afetch)

    connector = OneDriveConnector(client_id="x", client_secret="y", redirect_base="http://localhost")
    metadata = await connector.get_item_metadata(
        {"tokens": {"access_token": "token"}},
        "item/../unsafe",
    )

    assert seen["method"] == "GET"
    assert seen["url"].endswith("/v1.0/me/drive/items/item%2F..%2Funsafe")
    assert metadata is not None
    assert metadata["remote_id"] == "item/../unsafe"


@pytest.mark.asyncio
@pytest.mark.unit
async def test_onedrive_subscribe_webhook_defaults_future_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def _fake_afetch(*, method, url, headers=None, json=None, timeout=None):
        seen["method"] = method
        seen["url"] = url
        seen["json"] = json
        return _Resp(
            {
                "id": "sub-1",
                "expirationDateTime": (json or {}).get("expirationDateTime"),
            }
        )

    import tldw_Server_API.app.core.External_Sources.onedrive as onedrive_mod

    monkeypatch.setattr(onedrive_mod, "afetch", _fake_afetch)

    connector = OneDriveConnector(client_id="x", client_secret="y", redirect_base="http://localhost")
    subscription = await connector.subscribe_webhook(
        {"tokens": {"access_token": "token"}},
        resource={
            "resource": "me/drive/root",
            "change_type": "updated",
            "clientState": "state-123",
        },
        callback_url="http://localhost/api/v1/connectors/providers/onedrive/webhook",
    )

    requested_expiration = str((seen.get("json") or {}).get("expirationDateTime") or "")
    requested_dt = datetime.fromisoformat(requested_expiration.replace("Z", "+00:00"))

    assert seen["method"] == "POST"
    assert seen["url"] == "https://graph.microsoft.com/v1.0/subscriptions"
    assert requested_expiration
    assert requested_dt > datetime.now(UTC)
    assert subscription is not None
    assert subscription.expires_at == requested_expiration


@pytest.mark.asyncio
@pytest.mark.unit
async def test_onedrive_renew_webhook_requests_new_future_expiration(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    async def _fake_afetch(*, method, url, headers=None, json=None, timeout=None):
        seen["method"] = method
        seen["url"] = url
        seen["json"] = json
        return _Resp(
            {
                "id": "sub-1",
                "expirationDateTime": (json or {}).get("expirationDateTime"),
            }
        )

    import tldw_Server_API.app.core.External_Sources.onedrive as onedrive_mod

    monkeypatch.setattr(onedrive_mod, "afetch", _fake_afetch)

    connector = OneDriveConnector(client_id="x", client_secret="y", redirect_base="http://localhost")
    renewed = await connector.renew_webhook(
        {"tokens": {"access_token": "token"}},
        subscription=FileSyncWebhookSubscription(
            subscription_id="sub-1",
            expires_at="2026-03-01T00:00:00Z",
            metadata={"expirationDateTime": "2026-03-01T00:00:00Z"},
        ),
    )

    requested_expiration = str((seen.get("json") or {}).get("expirationDateTime") or "")
    requested_dt = datetime.fromisoformat(requested_expiration.replace("Z", "+00:00"))

    assert seen["method"] == "PATCH"
    assert seen["url"] == "https://graph.microsoft.com/v1.0/subscriptions/sub-1"
    assert requested_expiration
    assert requested_expiration != "2026-03-01T00:00:00Z"
    assert requested_dt > datetime.now(UTC)
    assert renewed is not None
    assert renewed.expires_at == requested_expiration


@pytest.mark.asyncio
@pytest.mark.unit
async def test_list_providers_includes_onedrive() -> None:
    from tldw_Server_API.app.api.v1.endpoints import connectors as ep

    providers = await ep.list_providers()
    names = {item.name for item in providers}

    assert "onedrive" in names


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "facet, is_deleted, is_folder",
    [
        ({}, False, False),
        ({"deleted": None, "folder": None}, False, False),
        ({"deleted": {}}, True, False),
        ({"deleted": {"state": "deleted"}}, True, False),
        ({"folder": {}}, False, True),
        ({"folder": {"childCount": 2}}, False, True),
        ({"folder": {}, "deleted": {}}, True, True),
    ],
)
async def test_onedrive_item_facets_across_reads(monkeypatch, facet, is_deleted, is_folder):
    from tldw_Server_API.app.core.External_Sources import onedrive

    item = {"id": "report", "name": "Report", **facet}

    async def fetch(*, url, params, **kwargs):
        assert "deleted" in params["$select"].split(",")
        return _Resp({"value": [item]} if url.endswith(("/children", "/delta")) else item)

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector()
    account = {"access_token": token_urlsafe()}
    listing, _ = await connector.list_files(account, "root")
    changes, _, _ = await connector.list_changes(account)
    metadata = await connector.get_item_metadata(account, "report")
    assert [row["id"] for row in listing] == ([] if is_deleted else ["report"])
    if listing:
        assert listing[0]["is_folder"] is is_folder
    assert changes[0].event_type == ("deleted" if is_deleted else "content_updated")
    if not is_deleted:
        assert changes[0].metadata["is_folder"] is is_folder
    assert metadata["deleted"] is is_deleted
    assert metadata["is_folder"] is is_folder


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list_files", "list_changes"])
@pytest.mark.parametrize(
    "position",
    [
        "https://other.example.invalid/page",
        "http://graph.microsoft.com/v1.0/me/drive/root/delta?next=1",
        "https://graph.microsoft.com:444/v1.0/me/drive/root/delta?next=1",
        "https://graph.microsoft.com/v1.0/subscriptions?next=1",
        "https://graph.microsoft.com/v1.0/me/drive/root/delta?next=1#fragment",
    ],
)
async def test_invalid_onedrive_continuation_never_reaches_transport(monkeypatch, operation, position):
    from tldw_Server_API.app.core.External_Sources import onedrive

    seen = []

    async def fetch(**kwargs):
        seen.append(kwargs["url"])
        return _Resp({"value": []})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=token_urlsafe())
    account = {"id": 7, "user_id": 3, "access_token": token_urlsafe()}
    with pytest.raises(ValueError):
        if operation == "list_files":
            await connector.list_files(account, "root", cursor=position)
        else:
            await connector.list_changes(account, cursor=position)
    assert not seen


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list_files", "list_snapshot", "list_changes"])
async def test_wrong_graph_resource_is_never_published_or_followed(monkeypatch, operation):
    from tldw_Server_API.app.core.External_Sources import onedrive

    seen = []

    async def fetch(**kwargs):
        seen.append(kwargs["url"])
        if len(seen) > 1:
            pytest.fail("Fetched an unrelated provider resource")
        return _Resp({"value": [], "@odata.nextLink": "https://graph.microsoft.com/v1.0/subscriptions?page=2"})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=token_urlsafe())
    account = {"id": 7, "user_id": 3, "access_token": token_urlsafe()}
    with pytest.raises(ValueError):
        if operation == "list_files":
            await connector.list_files(account, "root")
        elif operation == "list_snapshot":
            await connector.list_snapshot(account, "root", source_type="folder", recursive=True)
        else:
            await connector.list_changes(account)
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_onedrive_next_page_survives_token_refresh_but_not_an_owner_change(monkeypatch):
    from tldw_Server_API.app.core.External_Sources import onedrive

    link = "https://graph.microsoft.com:443/v1.0/me/drive/root/children?$skiptoken=a%2Bb"
    seen = []

    async def fetch(**kwargs):
        seen.append(kwargs["url"])
        return _Resp({"@odata.nextLink": link} if len(seen) == 1 else {"value": []})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=token_urlsafe())
    account = {"id": 7, "user_id": 3, "access_token": token_urlsafe()}
    _, cursor = await connector.list_files(account, "root")
    with pytest.raises(onedrive.InvalidOneDriveCursor):
        await connector.list_files({**account, "user_id": 4}, "root", cursor=cursor)
    assert len(seen) == 1
    assert await connector.list_files({**account, "access_token": token_urlsafe()}, "root", cursor=cursor) == ([], None)
    assert seen[-1] == link


@pytest.mark.asyncio
async def test_onedrive_delta_accepts_persisted_odata_query_and_function(monkeypatch):
    from tldw_Server_API.app.core.External_Sources import onedrive

    endpoint = "https://graph.microsoft.com/v1.0/me/drive/root/delta"
    links = [endpoint + "?token=one%2Btwo", endpoint + "(token='next%3D')"]
    seen = []

    async def fetch(**kwargs):
        assert kwargs["allow_redirects"] is False
        assert kwargs["params"] is None
        seen.append(kwargs["url"])
        return _Resp({"@odata.nextLink": links[1]} if len(seen) == 1 else {"@odata.deltaLink": links[0]})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector()
    account = {"access_token": token_urlsafe()}
    _, more, _ = await connector.list_changes(account, cursor=links[0])
    _, _, end = await connector.list_changes(account, cursor=more)
    assert seen == links
    assert end == links[0]


@pytest.mark.asyncio
async def test_onedrive_delta_accepts_qualified_microsoft_graph_delta_links(monkeypatch):
    from tldw_Server_API.app.core.External_Sources import onedrive

    base = "https://graph.microsoft.com/v1.0/me/drive/root/microsoft.graph.delta"
    links = [base + "?token=abc%2B1", base + "(token='def%3D2')"]
    seen = []

    async def fetch(**kwargs):
        seen.append(kwargs["url"])
        return _Resp({"@odata.nextLink": links[1]} if len(seen) == 1 else {"@odata.deltaLink": links[0]})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector()
    account = {"access_token": token_urlsafe()}
    _, more, _ = await connector.list_changes(account, cursor=links[0])
    _, _, end = await connector.list_changes(account, cursor=more)
    assert seen == links
    assert end == links[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_id", [".", ".."])
async def test_onedrive_dot_segment_parent_rejected_without_transport(monkeypatch, parent_id):
    from tldw_Server_API.app.core.External_Sources import onedrive

    called = []

    async def fetch(**kwargs):
        called.append(kwargs["url"])
        return _Resp({"value": []})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=token_urlsafe())
    with pytest.raises(onedrive.InvalidOneDriveCursor):
        await connector.list_files({"id": 7, "user_id": 3, "access_token": token_urlsafe()}, parent_id)
    assert not called


@pytest.mark.asyncio
async def test_onedrive_missing_client_secret_raises_pagination_unavailable(monkeypatch):
    from tldw_Server_API.app.core.External_Sources import onedrive

    monkeypatch.delenv("CONNECTOR_ONEDRIVE_CLIENT_SECRET", raising=False)
    link = "https://graph.microsoft.com/v1.0/me/drive/root/children?$skiptoken=next"

    async def fetch(**kwargs):
        return _Resp({"value": [], "@odata.nextLink": link})

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=None)
    account = {"id": 7, "user_id": 3, "access_token": token_urlsafe()}
    with pytest.raises(onedrive.OneDrivePaginationUnavailable):
        await connector.list_files(account, "root")
    with pytest.raises(onedrive.OneDrivePaginationUnavailable):
        await connector.list_files(account, "root", cursor="opaque-cursor")


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [400, 410])
async def test_onedrive_upstream_400_and_410_map_to_invalid_cursor(monkeypatch, status_code):
    import httpx

    from tldw_Server_API.app.core.External_Sources import onedrive

    link = "https://graph.microsoft.com/v1.0/me/drive/root/children?$skiptoken=page2"
    calls = 0

    async def fetch(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _Resp({"value": [], "@odata.nextLink": link})
        req = httpx.Request("GET", kwargs["url"])
        return httpx.Response(status_code, request=req)

    monkeypatch.setattr(onedrive, "afetch", fetch)
    connector = OneDriveConnector(client_secret=token_urlsafe())
    account = {"id": 7, "user_id": 3, "access_token": token_urlsafe()}
    _, cursor = await connector.list_files(account, "root")
    with pytest.raises(onedrive.InvalidOneDriveCursor):
        await connector.list_files(account, "root", cursor=cursor)

