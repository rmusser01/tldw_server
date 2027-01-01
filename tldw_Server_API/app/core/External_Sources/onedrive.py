from __future__ import annotations

import hmac
import json
import os
import re
from datetime import UTC, datetime, timedelta
from time import time
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlsplit

from tldw_Server_API.app.core.http_client import afetch
from tldw_Server_API.app.core.Utils.base64url import encode_segment, verify_signed_token

from .connector_base import BaseConnector
from .sync_adapter import FileSyncChange, FileSyncWebhookSubscription

_GRAPH_ORIGIN = "https://graph.microsoft.com"
_DELTA_PATH = "/v1.0/me/drive/root/delta"
_DELTA_PATH_RE = re.compile(r"/v1\.0/me/drive/root/(?:microsoft\.graph\.)?delta(?:\(token='[^'/]+'\))?")
_CURSOR_SECONDS = 900
_CURSOR_LIMIT = 16384


class InvalidOneDriveCursor(ValueError):
    """The supplied browse position is invalid or has expired."""


class OneDrivePaginationUnavailable(RuntimeError):
    """There is no stable key or account identity for a browse cursor."""


def _graph_link(link: Any, path: str) -> str:
    """Accept only continuations for the requested Graph resource, preserving the exact query."""
    if not isinstance(link, str) or not link or len(link) > _CURSOR_LIMIT:
        raise ValueError("Invalid Graph continuation")
    if "#" in link or "\\" in link or any(ord(c) <= 32 or ord(c) == 127 for c in link):
        raise ValueError("Invalid Graph continuation")
    parsed = urlsplit(link)
    if parsed.scheme != "https" or parsed.netloc.lower() not in {"graph.microsoft.com", "graph.microsoft.com:443"}:
        raise ValueError("Invalid Graph origin")
    if parsed.path != path:
        # Graph may use the namespace-qualified OData delta function and/or inline token argument.
        if path != _DELTA_PATH or not _DELTA_PATH_RE.fullmatch(parsed.path):
            raise ValueError("Invalid Graph resource")
    return link


def _children_path(parent: str) -> str:
    """Keep a remote item ID in a single path segment."""
    if parent in {"", "root"}:
        return "/v1.0/me/drive/root/children"
    if parent in {".", ".."}:
        raise InvalidOneDriveCursor("Invalid OneDrive folder")
    return f"/v1.0/me/drive/items/{quote(parent, safe='!')}/children"


def _has_facet(item: dict[str, Any], name: str) -> bool:
    """Graph represents present facets as objects, including empty objects."""
    return isinstance(item.get(name), dict)


class OneDriveConnector(BaseConnector):
    name = "onedrive"
    _DEFAULT_WEBHOOK_LIFETIME_HOURS = 24

    def __init__(self, client_id: str | None = None, client_secret: str | None = None, redirect_base: str | None = None):
        super().__init__(
            client_id=client_id or os.getenv("CONNECTOR_ONEDRIVE_CLIENT_ID"),
            client_secret=client_secret or os.getenv("CONNECTOR_ONEDRIVE_CLIENT_SECRET"),
            redirect_base=redirect_base or os.getenv("CONNECTOR_REDIRECT_BASE_URL"),
        )

    @staticmethod
    def _access_token_from_account(account: dict[str, Any]) -> str | None:
        return (account.get("tokens") or {}).get("access_token") or account.get("access_token")

    @classmethod
    def _default_expiration_datetime(cls) -> str:
        return (
            datetime.now(UTC) + timedelta(hours=cls._DEFAULT_WEBHOOK_LIFETIME_HOURS)
        ).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    def authorize_url(
        self,
        state: str | None = None,
        scopes: list[str] | None = None,
        redirect_path: str = "/api/v1/connectors/providers/onedrive/callback",
    ) -> str:
        redirect_uri = f"{self.redirect_base}{redirect_path}"
        if not self.client_id:
            return f"{redirect_uri}?scaffold=1&state={state or ''}"
        scope = " ".join(scopes or ["Files.Read", "offline_access", "openid", "email", "profile"])
        params = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": redirect_uri,
            "response_mode": "query",
            "scope": scope,
        }
        if state:
            params["state"] = state
        return f"https://login.microsoftonline.com/common/oauth2/v2.0/authorize?{urlencode(params)}"

    async def exchange_code(self, code: str, redirect_uri: str) -> dict[str, Any]:
        resp = await afetch(
            method="POST",
            url="https://login.microsoftonline.com/common/oauth2/v2.0/token",
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "code": code,
                "redirect_uri": redirect_uri,
                "grant_type": "authorization_code",
            },
            timeout=30,
        )
        try:
            resp.raise_for_status()
            tok = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        return {
            "access_token": tok.get("access_token"),
            "refresh_token": tok.get("refresh_token"),
            "expires_in": tok.get("expires_in"),
            "token_type": tok.get("token_type"),
            "scope": tok.get("scope"),
            "provider": self.name,
            "display_name": "OneDrive Account",
            "email": None,
        }

    async def refresh_access_token(self, refresh_token: str) -> dict[str, Any] | None:
        if not (self.client_id and self.client_secret and refresh_token):
            return None
        resp = await afetch(
            method="POST",
            url="https://login.microsoftonline.com/common/oauth2/v2.0/token",
            data={
                "client_id": self.client_id,
                "client_secret": self.client_secret,
                "refresh_token": refresh_token,
                "grant_type": "refresh_token",
            },
            timeout=30,
        )
        try:
            resp.raise_for_status()
            tok = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        return {
            "access_token": tok.get("access_token"),
            "refresh_token": tok.get("refresh_token") or refresh_token,
            "expires_in": tok.get("expires_in"),
            "token_type": tok.get("token_type"),
            "scope": tok.get("scope"),
        }

    def _cursor_key(self, account: dict[str, Any], path: str) -> bytes:
        """Separate browse signatures by provider, account, owner and resource."""
        if not self.client_secret or not account.get("id") or not account.get("user_id"):
            raise OneDrivePaginationUnavailable("OneDrive pagination unavailable")
        scope = json.dumps(["onedrive-browse-v1", self.client_id, account["user_id"], account["id"], path])
        return hmac.digest(self.client_secret.encode(), scope.encode(), "sha256")

    def _browse_cursor(self, account: dict[str, Any], path: str, link: Any) -> str:
        """Wrap the provider position in a short-lived signed cursor."""
        url = _graph_link(link, path)
        payload = f"{int(time()) + _CURSOR_SECONDS}\n{url}".encode()
        signature = hmac.digest(self._cursor_key(account, path), payload, "sha256")
        encoded = f"{encode_segment(payload)}.{encode_segment(signature)}"
        if len(encoded) > _CURSOR_LIMIT:
            raise ValueError("Graph continuation too large")
        return encoded

    def _browse_url(self, account: dict[str, Any], path: str, cursor: str) -> str:
        """Verify client input before constructing a credentialed Graph request."""
        try:
            raw = verify_signed_token(cursor, self._cursor_key(account, path), max_encoded_len=_CURSOR_LIMIT)
            expiry, link = raw.decode().split("\n", 1)
            if int(expiry) <= time():
                raise ValueError("Expired cursor")
            return _graph_link(link, path)
        except ValueError as exc:
            raise InvalidOneDriveCursor("Invalid OneDrive cursor") from exc

    async def list_files(
        self,
        account: dict[str, Any],
        parent_remote_id: str,
        *,
        page_size: int = 50,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        token = self._access_token_from_account(account)
        if not token:
            return [], None
        path = _children_path(parent_remote_id)
        url = _GRAPH_ORIGIN + path if cursor is None else self._browse_url(account, path, cursor)
        headers = {"Authorization": f"Bearer {token}"}
        params: dict[str, Any] | None = None if cursor else {
            "$top": max(1, min(int(page_size), 200)),
            "$select": "id,name,size,lastModifiedDateTime,webUrl,eTag,cTag,parentReference,file,folder,deleted",
        }
        resp = await afetch(
            method="GET",
            url=url,
            headers=headers,
            params=params,
            timeout=30,
            allow_redirects=False,
        )
        try:
            if cursor is not None and getattr(resp, "status_code", None) in {400, 410}:
                raise InvalidOneDriveCursor("Invalid OneDrive cursor")
            resp.raise_for_status()
            data = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        items: list[dict[str, Any]] = []
        for item in data.get("value") or []:
            if not isinstance(item, dict) or _has_facet(item, "deleted"):
                continue
            items.append(
                {
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "size": int(item.get("size") or 0),
                    "modifiedTime": item.get("lastModifiedDateTime"),
                    "remote_revision": item.get("eTag") or item.get("cTag"),
                    "webUrl": item.get("webUrl"),
                    "is_folder": _has_facet(item, "folder"),
                    "mimeType": ((item.get("file") or {}).get("mimeType")),
                    "parentReference": item.get("parentReference") or {},
                }
            )
        following = data.get("@odata.nextLink")
        return items, self._browse_cursor(account, path, following) if following is not None else None

    async def _read_delta_page(self, token: str, cursor: str | None, page_size: int) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {token}"}
        url = _GRAPH_ORIGIN + _DELTA_PATH if cursor is None else _graph_link(cursor, _DELTA_PATH)
        params: dict[str, Any] | None = None if cursor else {
            "$top": max(1, min(int(page_size), 200)),
            "$select": "id,name,size,eTag,cTag,lastModifiedDateTime,webUrl,parentReference,file,folder,deleted,root",
        }
        resp = await afetch(
            method="GET",
            url=url,
            headers=headers,
            params=params,
            timeout=30,
            allow_redirects=False,
        )
        try:
            resp.raise_for_status()
            data = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        for name in ("@odata.nextLink", "@odata.deltaLink"):
            if data.get(name) is not None:
                _graph_link(data[name], _DELTA_PATH)
        return data

    async def list_snapshot(
        self, account: dict[str, Any], source_id: str, *, recursive: bool, source_type: str,
    ) -> tuple[list[dict[str, Any]], str]:
        """Select the source subtree from a complete initial Graph delta enumeration."""
        token = self._access_token_from_account(account)
        if not token:
            raise ValueError("OneDrive catalog requires an access token")
        records: dict[str, dict[str, Any]] = {}
        root_id = source_id
        cursor = None
        seen_links: set[str] = set()
        while True:
            page = await self._read_delta_page(token, cursor, 100)
            for item in page.get("value") or []:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                ident = str(item["id"])
                if source_id == "root" and isinstance(item.get("root"), dict):
                    root_id = ident
                # Graph can repeat an item across pages. Its final occurrence wins.
                records[ident] = item
            link = page.get("@odata.nextLink") or page.get("@odata.deltaLink")
            if not isinstance(link, str) or not link or link in seen_links:
                raise ValueError("OneDrive catalog requires a valid continuation or terminal delta link")
            if not page.get("@odata.nextLink"):
                break
            seen_links.add(link)
            cursor = link

        children: dict[str, list[str]] = {}
        for ident, item in records.items():
            parent = (item.get("parentReference") or {}).get("id")
            if parent and not isinstance(item.get("deleted"), dict):
                children.setdefault(parent, []).append(ident)

        pending = [root_id] if source_type == "file" else list(children.get(root_id, []))
        visited = set()
        files = []
        while pending:
            ident = pending.pop()
            if ident in visited:
                continue
            visited.add(ident)
            item = records.get(ident, {})
            if isinstance(item.get("deleted"), dict):
                continue
            if isinstance(item.get("folder"), dict):
                if recursive:
                    pending.extend(children.get(ident, []))
            elif isinstance(item.get("file"), dict):
                files.append({
                    "id": ident, "name": item.get("name"), "mimeType": item["file"].get("mimeType"),
                    "size": item.get("size"), "modifiedTime": item.get("lastModifiedDateTime"),
                    "remote_revision": item.get("eTag") or item.get("cTag"),
                    "remote_parent_id": (item.get("parentReference") or {}).get("id"),
                    "remote_path": (item.get("parentReference") or {}).get("path"),
                })
        return files, link

    async def list_changes(
        self,
        account: dict[str, Any],
        *,
        cursor: str | None = None,
        page_size: int = 100,
    ) -> tuple[list[FileSyncChange], str | None, str | None]:
        token = self._access_token_from_account(account)
        if not token:
            return [], None, None
        data = await self._read_delta_page(token, cursor, page_size)
        changes: list[FileSyncChange] = []
        for item in data.get("value") or []:
            if not isinstance(item, dict):
                continue
            remote_id = str(item.get("id") or "").strip()
            if not remote_id:
                continue
            parent_reference = item.get("parentReference") or {}
            if _has_facet(item, "deleted"):
                changes.append(
                    FileSyncChange(
                        event_type="deleted",
                        remote_id=remote_id,
                        remote_name=item.get("name"),
                        remote_parent_id=parent_reference.get("id"),
                        metadata={
                            "drive_id": parent_reference.get("driveId"),
                            "remote_path": parent_reference.get("path"),
                        },
                    )
                )
                continue
            file_info = item.get("file") or {}
            hashes = file_info.get("hashes") or {}
            changes.append(
                FileSyncChange(
                    event_type="content_updated",
                    remote_id=remote_id,
                    remote_name=item.get("name"),
                    remote_parent_id=parent_reference.get("id"),
                    remote_path=parent_reference.get("path"),
                    remote_revision=item.get("eTag") or item.get("cTag"),
                    remote_hash=hashes.get("quickXorHash") or hashes.get("sha1Hash"),
                    metadata={
                        "drive_id": parent_reference.get("driveId"),
                        "mime_type": file_info.get("mimeType"),
                        "size": int(item.get("size") or 0),
                        "remote_url": item.get("webUrl"),
                        "last_modified": item.get("lastModifiedDateTime"),
                        "is_folder": _has_facet(item, "folder"),
                    },
                )
            )
        return changes, data.get("@odata.nextLink"), data.get("@odata.deltaLink")

    async def get_item_metadata(self, account: dict[str, Any], remote_id: str) -> dict[str, Any] | None:
        token = self._access_token_from_account(account)
        if not token:
            return None
        headers = {"Authorization": f"Bearer {token}"}
        resource = "root" if remote_id == "root" else "items/" + quote(remote_id, safe="")
        resp = await afetch(
            method="GET",
            url=f"https://graph.microsoft.com/v1.0/me/drive/{resource}",
            headers=headers,
            params={"$select": "id,name,size,eTag,cTag,lastModifiedDateTime,webUrl,parentReference,file,folder,deleted"},
            timeout=30,
        )
        try:
            resp.raise_for_status()
            item = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        resolved_id = str(item.get("id") or remote_id).strip()
        if not resolved_id:
            return None
        parent_reference = item.get("parentReference") or {}
        file_info = item.get("file") or {}
        hashes = file_info.get("hashes") or {}
        return {
            "remote_id": resolved_id,
            "remote_name": item.get("name"),
            "mime_type": file_info.get("mimeType"),
            "size": int(item.get("size") or 0),
            "remote_revision": item.get("eTag") or item.get("cTag"),
            "remote_hash": hashes.get("quickXorHash") or hashes.get("sha1Hash"),
            "remote_url": item.get("webUrl"),
            "remote_parent_id": parent_reference.get("id"),
            "remote_path": parent_reference.get("path"),
            "drive_id": parent_reference.get("driveId"),
            "last_modified": item.get("lastModifiedDateTime"),
            "deleted": _has_facet(item, "deleted"),
            "is_folder": _has_facet(item, "folder"),
        }

    async def download_file(self, account: dict[str, Any], file_id: str, **kwargs: Any) -> bytes:
        _ = kwargs
        token = self._access_token_from_account(account)
        if not token:
            return b""
        headers = {"Authorization": f"Bearer {token}"}
        quoted_file_id = quote(file_id, safe="")
        resp = await afetch(
            method="GET",
            url=f"https://graph.microsoft.com/v1.0/me/drive/items/{quoted_file_id}/content",
            headers=headers,
            timeout=60,
        )
        try:
            resp.raise_for_status()
            return resp.content
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()

    async def resolve_shared_link(self, account: dict[str, Any], shared_link: str) -> dict[str, Any] | None:
        parsed = urlparse(shared_link)
        query = parse_qs(parsed.query)
        remote_id = (query.get("id") or query.get("resid") or [None])[0]
        if not remote_id:
            return None
        return await self.get_item_metadata(account, str(remote_id))

    async def subscribe_webhook(
        self,
        account: dict[str, Any],
        *,
        resource: dict[str, Any],
        callback_url: str,
    ) -> FileSyncWebhookSubscription | None:
        token = self._access_token_from_account(account)
        if not token:
            return None
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        requested_expiration = str(resource.get("expirationDateTime") or "").strip() or self._default_expiration_datetime()
        resp = await afetch(
            method="POST",
            url="https://graph.microsoft.com/v1.0/subscriptions",
            headers=headers,
            json={
                "changeType": resource.get("change_type", "updated"),
                "notificationUrl": callback_url,
                "resource": resource.get("resource", "me/drive/root"),
                "expirationDateTime": requested_expiration,
                "clientState": resource.get("clientState"),
            },
            timeout=30,
        )
        try:
            resp.raise_for_status()
            data = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        metadata = dict(data or {})
        metadata.setdefault("expirationDateTime", requested_expiration)
        return FileSyncWebhookSubscription(
            subscription_id=data.get("id"),
            expires_at=data.get("expirationDateTime") or requested_expiration,
            metadata=metadata,
        )

    async def renew_webhook(
        self,
        account: dict[str, Any],
        *,
        subscription: FileSyncWebhookSubscription,
    ) -> FileSyncWebhookSubscription | None:
        token = self._access_token_from_account(account)
        if not token or not subscription.subscription_id:
            return None
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        requested_expiration = self._default_expiration_datetime()
        resp = await afetch(
            method="PATCH",
            url=f"https://graph.microsoft.com/v1.0/subscriptions/{subscription.subscription_id}",
            headers=headers,
            json={"expirationDateTime": requested_expiration},
            timeout=30,
        )
        try:
            resp.raise_for_status()
            data = resp.json() or {}
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        metadata = dict(subscription.metadata or {})
        metadata.update(data or {})
        metadata["expirationDateTime"] = data.get("expirationDateTime") or requested_expiration
        return FileSyncWebhookSubscription(
            subscription_id=data.get("id", subscription.subscription_id),
            expires_at=data.get("expirationDateTime") or requested_expiration,
            metadata=metadata,
        )

    async def revoke_webhook(
        self,
        account: dict[str, Any],
        *,
        subscription: FileSyncWebhookSubscription,
    ) -> bool:
        token = self._access_token_from_account(account)
        if not token or not subscription.subscription_id:
            return False
        headers = {"Authorization": f"Bearer {token}"}
        resp = await afetch(
            method="DELETE",
            url=f"https://graph.microsoft.com/v1.0/subscriptions/{subscription.subscription_id}",
            headers=headers,
            timeout=30,
        )
        try:
            resp.raise_for_status()
        finally:
            close = getattr(resp, "aclose", None)
            if callable(close):
                await close()
        return True
