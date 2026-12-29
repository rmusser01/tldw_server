"""Round trips for VN pack member identity, validation I/O and staged uploads."""

import io
import json
import os
from collections import Counter
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipExtFile, ZipFile

import aiofiles
import pytest
from fastapi import UploadFile

from tldw_Server_API.app.api.v1.endpoints import vn_assets
from tldw_Server_API.app.core.VN_Assets.portability.constants import CHECKSUMS_PATH
from tldw_Server_API.app.core.VN_Assets.portability.exporter import VNPackExporter
from tldw_Server_API.app.core.VN_Assets.portability.fingerprints import sha256_bytes
from tldw_Server_API.app.core.VN_Assets.portability.importer import VNPackImporter
from tldw_Server_API.app.core.VN_Assets.portability.models import VNPackExportOptions
from tldw_Server_API.app.core.VN_Assets.portability import preview as preview_module
from tldw_Server_API.app.core.VN_Assets.portability.preview import VNPackImportPreviewer
from tldw_Server_API.tests.VN_Assets.test_portability_export import (
    FakeGeneratedFilesRepo,
    chacha_db,  # noqa: F401 -- pytest discovers the imported fixture by name.
    character_id,  # noqa: F401 -- pytest discovers the imported fixture by name.
    pack_with_export_items,  # noqa: F401 -- pytest discovers the imported fixture by name.
    repo,  # noqa: F401 -- pytest discovers the imported fixture by name.
)
from tldw_Server_API.tests.VN_Assets.test_portability_import import (
    PNG_BYTES,
    USER_ID,
    FakeGeneratedFileSaver,
    _create_completed_preview,
    _item_payload,
    _pack_payload,
    _slot_payload,
    _write_import_archive,
    _write_import_archive_from_payloads,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def _commit(
    repository: Any, preview: dict[str, Any], character: int, saver: FakeGeneratedFileSaver
) -> dict[str, Any]:
    """Run a normal trusted restore into a new pack."""
    return await VNPackImporter(repo=repository, owner_user_id=USER_ID, save_vn_asset_image=saver).import_pack(
        preview_id=preview["id"],
        job_id="vn-test",
        trust_mode="trusted_restore",
        target_mode="create_new",
        character_action="link_existing_character",
        target_character_id=character,
    )


async def test_export_preview_and_commit_read_each_verified_stream_once(
    repo: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    character_id: int,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    pack_with_export_items: dict[str, Any],  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Count actual file opens, stream hashes, and inflated bytes, including the final storage read."""
    opens: list[Path] = []
    stream_hashes = 0
    inflated: Counter[str] = Counter()
    open_io, read_member, original_sha256_stream = io.open, ZipExtFile.read, preview_module.sha256_stream

    def observe_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, (str, os.PathLike)):
            candidate = Path(file)
            if candidate.suffix == ".tldw-vnpack" and "r" in mode and "b" in mode:
                opens.append(candidate)
        return open_io(file, mode, *args, **kwargs)

    def observe_sha256_stream(stream: Any, *args: Any, **kwargs: Any) -> str:
        nonlocal stream_hashes
        if not isinstance(stream, ZipExtFile):
            stream_hashes += 1
        return original_sha256_stream(stream, *args, **kwargs)

    def observe_read(stream: ZipExtFile, *args: Any, **kwargs: Any) -> bytes:
        data = read_member(stream, *args, **kwargs)
        inflated[stream.name] += len(data)
        return data

    monkeypatch.setattr(io, "open", observe_open)
    monkeypatch.setattr(preview_module, "sha256_stream", observe_sha256_stream)
    monkeypatch.setattr(ZipExtFile, "read", observe_read)
    record = {
        "id": 700,
        "user_id": USER_ID,
        "storage_path": "vn_assets/present.png",
        "mime_type": "image/png",
        "source_feature": "vn_assets",
        "source_ref": f"vn_asset_item:{pack_with_export_items['present_item']['id']}",
    }
    exported = await VNPackExporter(
        repo=repo,
        owner_user_id=USER_ID,
        generated_files_repo=FakeGeneratedFilesRepo({700: record}),
        read_generated_file_bytes=lambda _: PNG_BYTES,
        staging_root=tmp_path,
    ).export_pack(pack_id=pack_with_export_items["pack"]["id"], options=VNPackExportOptions())
    path = exported.archive_path
    # Export validates members once via ZipFile and hashes the archive once via sha256_file.
    assert opens == [path, path]  # nosec B101
    with ZipFile(path) as archive:
        expected = Counter(
            {
                info.filename: info.file_size
                for info in archive.infolist()
                if info.filename == CHECKSUMS_PATH or info.filename.endswith((".json", ".png"))
            }
        )
    assert any(name.startswith("assets/") for name in expected)  # nosec B101
    opens.clear()
    stream_hashes = 0
    preview = await _create_completed_preview(repo, path)
    assert opens == [path]  # nosec B101
    assert stream_hashes == 1  # nosec B101
    assert inflated == expected  # nosec B101
    opens.clear()
    stream_hashes = 0
    inflated.clear()
    saver = FakeGeneratedFileSaver()
    await _commit(repo, preview, character_id, saver)
    # One open for validation recheck and one ZipFile open to stream assets into storage.
    expected.update({name: size for name, size in expected.items() if name.startswith("assets/")})
    assert opens == [path, path]  # nosec B101
    assert stream_hashes == 1  # nosec B101
    assert inflated == expected  # nosec B101
    assert saver.calls[0]["image_bytes"] == PNG_BYTES  # nosec B101


@pytest.mark.parametrize(
    "member,item_path",
    [
        ("assets/scene.png", "assets/scene.png"),
        ("assets/scene.png", "assets/./scene.png"),
        ("assets/./scene.png", "./assets/scene.png"),
    ],
)
async def test_equivalent_member_names_preserve_imported_bytes_and_metadata(
    repo: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    character_id: int,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    tmp_path: Path,
    member: str,
    item_path: str,
) -> None:
    """Both archive and metadata spellings resolve to the same member."""
    items = _item_payload()
    items["items"][0]["asset_path"] = item_path
    items["items"][0]["asset_bytes_status"] = " present "
    path = _write_import_archive_from_payloads(
        tmp_path / "alias.tldw-vnpack",
        pack=_pack_payload(),
        slots=_slot_payload(),
        items=items,
        asset_payloads={member: PNG_BYTES},
    )
    saver = FakeGeneratedFileSaver()
    result = await _commit(repo, await _create_completed_preview(repo, path), character_id, saver)
    item = repo.get_item(result["id_maps"]["items"]["400"])
    assert (saver.calls[0]["image_bytes"], saver.calls[0]["image_format"]) == (PNG_BYTES, "png")  # nosec B101
    assert (item["review_status"], item["width"], item["height"]) == ("approved", 128, 256)  # nosec B101


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("duplicate", "duplicate_archive_member"),
        ("unsafe", "unsafe_archive_member"),
        ("item", "asset_checksum_mismatch"),
    ],
)
async def test_invalid_identity_or_item_digest_fails_before_mutation(
    repo: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    tmp_path: Path,
    fault: str,
    reason: str,
) -> None:
    """A valid checksum table never overrides an invalid item declaration."""
    items = _item_payload()
    item = items["items"][0]
    assets = {item["asset_path"]: PNG_BYTES}
    if fault == "duplicate":
        assets["assets/./items/neutral-0.png"] = PNG_BYTES
    elif fault == "unsafe":
        item["asset_path"] = "assets/../items/neutral-0.png"
    else:
        item["asset_sha256"] = "0" * 64
    path = _write_import_archive_from_payloads(
        tmp_path / "invalid.tldw-vnpack",
        pack=_pack_payload(),
        slots=_slot_payload(),
        items=items,
        asset_payloads=assets,
    )
    with pytest.raises(ValueError, match=reason):
        await _create_completed_preview(repo, path)
    assert repo.list_packs(owner_user_id=USER_ID) == []  # nosec B101


async def test_archive_replaced_after_preview_fails_before_commit(
    repo: Any,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    character_id: int,  # noqa: F811 -- pytest injects the imported fixture by parameter name.
    tmp_path: Path,
) -> None:
    """Commit hashes current bytes even if the replacement is no longer a ZIP."""
    path = _write_import_archive(tmp_path / "stale.tldw-vnpack")
    preview = await _create_completed_preview(repo, path)
    path.write_bytes(b"changed after preview")
    with pytest.raises(ValueError, match="import_archive_checksum_changed"):
        await _commit(repo, preview, character_id, FakeGeneratedFileSaver())
    assert repo.list_packs(owner_user_id=USER_ID) == []  # nosec B101


async def test_upload_returns_digest_of_all_chunks_without_a_second_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multipart idempotency uses the digest accumulated during the write."""
    path = tmp_path / "upload.tldw-vnpack"
    opens = []
    original = aiofiles.open

    def observe_open(name: Path, mode: str, **kwargs: Any) -> Any:
        opens.append((name, mode))
        return original(name, mode, **kwargs)

    monkeypatch.setattr(aiofiles, "open", observe_open)
    data = b"x" * vn_assets.UPLOAD_CHUNK_SIZE_BYTES + b"last chunk"
    result = await vn_assets._save_import_preview_archive(UploadFile(BytesIO(data)), path)
    assert result == (len(data), sha256_bytes(data))  # nosec B101
    assert opens == [(path, "wb")]  # nosec B101
    assert path.read_bytes() == data  # nosec B101


@pytest.mark.parametrize("fault", ["none", "checksum", "item"])
async def test_shared_member_digest_is_verified_for_each_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    """Aliases share one read even when the checksum table omits the asset."""
    items = _item_payload(two_present=True)
    member = items["items"][0]["asset_path"]
    items["items"][1].update(
        asset_path="assets/./items/neutral-0.png",
        asset_sha256="0" * 64 if fault == "item" else sha256_bytes(PNG_BYTES),
    )
    path = _write_import_archive_from_payloads(
        tmp_path / "shared.tldw-vnpack",
        pack=_pack_payload(),
        slots=_slot_payload(),
        items=items,
        asset_payloads={member: PNG_BYTES},
    )
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    checksums = json.loads(files[CHECKSUMS_PATH])
    if fault == "checksum":
        checksums["./" + member] = "0" * 64
    else:
        checksums.pop(member)
    files[CHECKSUMS_PATH] = json.dumps(checksums).encode()
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)

    inflated = 0
    original = ZipExtFile.read

    def read(stream: ZipExtFile, *args: Any, **kwargs: Any) -> bytes:
        nonlocal inflated
        data = original(stream, *args, **kwargs)
        if stream.name == member:
            inflated += len(data)
        return data

    monkeypatch.setattr(ZipExtFile, "read", read)
    previewer = VNPackImportPreviewer()
    if fault == "none":
        result = await previewer.create_preview(archive_path=path, owner_user_id=USER_ID)
        assert result["quota_estimate"]["asset_bytes"] == 2 * len(PNG_BYTES)  # nosec B101
    else:
        reason = "asset_checksum_mismatch" if fault == "item" else "^checksum_mismatch"
        with pytest.raises(ValueError, match=reason):
            await previewer.create_preview(archive_path=path, owner_user_id=USER_ID)
    assert inflated == len(PNG_BYTES)  # nosec B101
