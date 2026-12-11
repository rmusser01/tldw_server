"""Bounded acquisition: policy and egress must precede source contact."""

import base64
import gzip
import zlib
from io import BytesIO

import httpx
import pytest
from PIL import Image

from tldw_Server_API.app.core.Image_Search import images
from tldw_Server_API.app.core.Image_Search.contracts import (
    IMAGE_MIME_TYPES,
    BackendSelection,
    ImageLimits,
    ImageSearchError,
    ImageSearchRequest,
    SearchContext,
)

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def png():
    output = BytesIO()
    Image.new("RGB", (2, 3)).save(output, format="PNG")
    return output.getvalue()


def selection(max_bytes=1024):
    return BackendSelection(
        "test", "custom_http", "sources", "direct", ImageLimits(max_bytes, 100, IMAGE_MIME_TYPES), 10
    )


async def allow(url):
    return "allow"


async def resolve(request, client, *, check=allow, limits=None):
    assert callable(getattr(images, "resolve_image", None)), "binary acquisition is missing"
    return await images.resolve_image(
        request,
        limits or selection(),
        SearchContext("777", frozenset(), "test", check),
        client=client,
        media_db=None,
        storage=None,
    )


async def test_inline_image_retains_private_provenance():
    async with httpx.AsyncClient() as client:
        result = await resolve(
            ImageSearchRequest(image_base64=base64.b64encode(png()).decode(), mime_type="image/png"), client
        )
    assert (result.width, result.height, result.public_url, result.data) == (2, 3, None, png())


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "unsupported-secret", "gzip, identity", "identity, gzip"])
async def test_http_content_encoding_rejected_before_decoder_or_body(monkeypatch, encoding):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    accesses, requests = [], []

    class RawBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            accesses.append("body")
            compress = zlib.compress if encoding == "deflate" else gzip.compress
            yield compress(b"x" * (4 * 1024 * 1024))

    class ObservedResponse(httpx.Response):
        def _get_content_decoder(self):
            accesses.append("decoder")
            return super()._get_content_decoder()

    def transport(request):
        requests.append(request.headers["accept-encoding"])
        return ObservedResponse(
            200,
            headers={"content-type": "image/png", "content-encoding": encoding},
            stream=RawBody(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(ImageSearchRequest(image_url="https://source.example/private-query"), client)
    assert error.value.reason_code == "image_fetch_failed"
    assert accesses == []
    assert requests == ["identity"]
    assert "private-query" not in str(error.value) and "unsupported-secret" not in str(error.value)


@pytest.mark.parametrize("encoding", [None, "identity", " Identity "])
async def test_http_identity_encoding_preserves_original_image(monkeypatch, encoding):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    requests = []

    class RawBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield png()

    def transport(request):
        requests.append(request.headers["accept-encoding"])
        headers = {"content-type": "image/png"}
        if encoding is not None:
            headers["content-encoding"] = encoding
        return httpx.Response(200, headers=headers, stream=RawBody())

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(transport), headers={"Accept-Encoding": "gzip"}
    ) as client:
        result = await resolve(ImageSearchRequest(image_url="https://source.example/image.png"), client)
    assert result.data == png()
    assert requests == ["identity"]


@pytest.mark.parametrize("decision,reason", [("deny", "permission_denied"), ("ask", "permission_required")])
async def test_redirect_permission_precedes_contact(monkeypatch, decision, reason):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    contacted = []

    def transport(request):
        contacted.append(request.headers["host"])
        return httpx.Response(302, headers={"location": "https://blocked.example/image.png"})

    async def check(url):
        return decision if "blocked.example" in url else "allow"

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), follow_redirects=True) as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(ImageSearchRequest(image_url="https://source.example/image.png"), client, check=check)
    assert error.value.reason_code == reason
    assert contacted == ["source.example"]


async def test_inline_selected_byte_cap():
    async with httpx.AsyncClient() as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(
                ImageSearchRequest(image_base64=base64.b64encode(png()).decode(), mime_type="image/png"),
                client,
                limits=selection(10),
            )
    assert error.value.reason_code == "image_limit_exceeded"


@pytest.mark.parametrize("encoded,maximum", [(base64.b64encode(png()).decode(), 10), ("YWJjZA==", 3)])
async def test_selected_inline_limit_is_checked_before_decode(monkeypatch, encoded, maximum):
    request = ImageSearchRequest(image_base64=encoded, mime_type="image/png")

    def forbidden_decode(*args, **kwargs):
        raise AssertionError("over-limit image decoded")

    monkeypatch.setattr(images.base64, "b64decode", forbidden_decode)
    async with httpx.AsyncClient() as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(request, client, limits=selection(maximum))
    assert error.value.reason_code == "image_limit_exceeded"


@pytest.mark.parametrize("state", ["owned", "other", "deleted", "trash", "file_deleted", "artifact", "missing"])
async def test_owned_numeric_file_lookup(tmp_path, state):
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
    from tldw_Server_API.app.core.Storage.filesystem_storage import FileSystemStorage
    from tldw_Server_API.tests.Image_Generation.test_reference_images import _create_test_image_media

    db = MediaDatabase(db_path=str(tmp_path / "media.db"), client_id="777")
    storage = FileSystemStorage(base_path=tmp_path / "files")
    try:
        media_id = _create_test_image_media(db, title="Image", content="", content_hash="unique")
        path = await storage.store("888" if state == "other" else "777", media_id, "image.png", png())
        db.insert_media_file(
            media_id=media_id,
            file_type="artifact" if state == "artifact" else "original",
            storage_path=path,
            mime_type="image/png",
            file_size=len(png()),
        )
        row = db.execute_query("SELECT id FROM MediaFiles WHERE media_id = ?", (media_id,)).fetchone()
        if state in {"deleted", "trash"}:
            field = "deleted" if state == "deleted" else "is_trash"
            db.execute_query(
                f"UPDATE Media SET {field} = 1, version = version + 1 WHERE id = ?", (media_id,), commit=True
            )
        if state == "file_deleted":
            db.soft_delete_media_file(row["id"])
        async with httpx.AsyncClient() as client:
            request = ImageSearchRequest(upload_id=row["id"] + (100 if state == "missing" else 0))
            if state == "owned":
                result = await images.resolve_image(
                    request,
                    selection(),
                    SearchContext("777", frozenset(), "r", allow),
                    client=client,
                    media_db=db,
                    storage=storage,
                )
                assert result.data == png() and result.public_url is None
            else:
                with pytest.raises(ImageSearchError) as error:
                    await images.resolve_image(
                        request,
                        selection(),
                        SearchContext("777", frozenset(), "r", allow),
                        client=client,
                        media_db=db,
                        storage=storage,
                    )
                assert error.value.reason_code == "image_not_found"
    finally:
        db.close_connection()


@pytest.mark.parametrize(
    "case,reason",
    [
        ("private", "outbound_policy_denied"),
        ("rebind", "outbound_policy_denied"),
        ("port", "outbound_policy_denied"),
        ("credentials", "outbound_policy_denied"),
        ("managed", "outbound_policy_denied"),
        ("staging", "outbound_policy_denied"),
        ("redirects", "image_fetch_failed"),
        ("malformed_redirect", "image_fetch_failed"),
        ("mime", "unsupported_image"),
        ("truncated", "unsupported_image"),
        ("oversized", "image_limit_exceeded"),
        ("no_context", "permission_denied"),
    ],
)
async def test_source_security_boundaries(monkeypatch, case, reason):
    from tldw_Server_API.app.core.Security import egress

    calls, lookups = [], []

    def dns(*args, **kwargs):
        lookups.append(args[0])
        if case == "private" or (case == "rebind" and len(lookups) > 1):
            return False, ["127.0.0.1"]
        return True, ["93.184.216.34"]

    monkeypatch.setattr(egress, "_resolve_and_check_private", dns)
    monkeypatch.setenv("WORKFLOWS_EGRESS_BLOCK_PRIVATE", "false")
    monkeypatch.setenv("WORKFLOWS_EGRESS_ALLOWED_PORTS", "80,443")
    target = {
        "port": "https://source.example:25/image.png",
        "credentials": "https://u:p@source.example/x",
        "managed": "https://source.example/api/v1/files/123",
        "staging": "https://source.example/api/v1/research/image-staging/token",
        "malformed_redirect": "https://[invalid-secret/image.png",
    }.get(case)

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(100):
                yield b"x" * 64

    def transport(request):
        calls.append(str(request.url))
        if target or case == "redirects":
            return httpx.Response(302, headers={"location": target or "/next"})
        if case == "oversized":
            return httpx.Response(200, headers={"content-type": "image/png"}, stream=Chunks())
        return httpx.Response(
            200,
            headers={"content-type": "image/jpeg" if case == "mime" else "image/png"},
            content=png()[:30] if case == "truncated" else png(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(
                ImageSearchRequest(image_url="https://source.example/image.png"),
                client,
                check=None if case == "no_context" else allow,
            )
    assert error.value.reason_code == reason
    assert len(calls) == (0 if case in {"private", "rebind", "no_context"} else 6 if case == "redirects" else 1)
    assert "invalid-secret" not in str(error.value)


async def test_real_pinned_target_preserves_host_and_sni(monkeypatch):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    requests = []

    def transport(request):
        requests.append((request.url.host, request.headers["host"], request.extensions.get("sni_hostname")))
        return httpx.Response(200, content=png(), headers={"content-type": "image/png"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await resolve(ImageSearchRequest(image_url="https://source.example/image.png"), client)
    assert requests == [("93.184.216.34", "source.example", "source.example")]
    assert result.public_url == "https://source.example/image.png"


async def test_public_source_scope_isolated_and_reset(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from tldw_Server_API.app.core import http_client
    from tldw_Server_API.app.core.Security import egress

    scopes = []

    def evaluate(url, **kwargs):
        scopes.append((url, egress.public_url_policy_active()))
        return SimpleNamespace(allowed=True, resolved_ips=("93.184.216.34",))

    monkeypatch.setattr(egress, "evaluate_url_policy", evaluate)

    source = "https://source.example/image.png"
    sibling = "https://sibling.example"
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={"content-type": "image/png"}, content=png()))
    async with httpx.AsyncClient(transport=transport) as client:
        await asyncio.gather(
            resolve(ImageSearchRequest(image_url=source), client),
            http_client._avalidate_egress_or_raise(sibling),
        )
    await http_client._avalidate_egress_or_raise(sibling)
    assert set(scopes) == {(source, True), (sibling, False)}
    assert not egress.public_url_policy_active()


@pytest.mark.parametrize(
    "credentials",
    [{"auth": ("user", "secret")}, {"cookies": {"session": "secret"}}, {"headers": {"Authorization": "secret"}}],
)
async def test_source_client_cannot_forward_credentials(monkeypatch, credentials):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    contacted = []

    def transport(request):
        contacted.append(request)
        return httpx.Response(200, headers={"content-type": "image/png"}, content=png())

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), **credentials) as client:
        with pytest.raises(ImageSearchError) as error:
            await resolve(ImageSearchRequest(image_url="https://source.example/x"), client)
    assert error.value.reason_code == "outbound_policy_denied"
    assert contacted == []


@pytest.mark.parametrize(
    "url,prefixes,denied",
    [
        ("https://own.example:443/api/v1/files/1", ("https://own.example/api/v1/files",), True),
        ("https://third.example/api/v1/files/1", ("https://own.example/api/v1/files",), False),
        ("https://own.example/api/v1/filesx/1", ("https://own.example/api/v1/files",), False),
        ("https://stage.example/token/a", ("https://stage.example/token",), True),
        ("https://third.example/api/v1/files/1", (), True),
    ],
)
async def test_managed_url_origin_and_path_boundaries(monkeypatch, url, prefixes, denied):
    from tldw_Server_API.app.core.Security import egress

    monkeypatch.setattr(egress, "_resolve_and_check_private", lambda *a, **k: (True, ["93.184.216.34"]))
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(200, headers={"content-type": "image/png"}, content=png())

    assert "managed_url_prefixes" in SearchContext.__dataclass_fields__, "trusted managed URL origins missing"
    context = SearchContext("777", frozenset(), "r", allow, managed_url_prefixes=prefixes)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        if denied:
            with pytest.raises(ImageSearchError) as error:
                await images.resolve_image(
                    ImageSearchRequest(image_url=url), selection(), context, client=client, media_db=None, storage=None
                )
            assert error.value.reason_code == "outbound_policy_denied"
            assert calls == []
        else:
            result = await images.resolve_image(
                ImageSearchRequest(image_url=url), selection(), context, client=client, media_db=None, storage=None
            )
            assert result.public_url == url
