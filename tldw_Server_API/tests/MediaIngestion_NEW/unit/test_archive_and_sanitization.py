import mimetypes
import tarfile
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing import Upload_Sink
from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import (
    FileValidator,
    process_and_validate_file,
)


def _make_archive(path: Path, member: str, content: bytes) -> None:
    """Write one small, ordinary file in the requested container format."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(member, content)
    else:
        with tarfile.open(path, "w") as archive:
            info = tarfile.TarInfo(member)
            info.size = len(content)
            archive.addfile(info, BytesIO(content))


@pytest.mark.unit
@pytest.mark.parametrize("outer_suffix, inner_suffix", [("zip", "tar"), ("tar", "zip"), ("zip", "zip"), ("tar", "tar")])
@pytest.mark.parametrize("direct", [True, False], ids=["direct", "upload"])
def test_each_archive_and_file_validated_once(
    tmp_path: Path, outer_suffix: str, inner_suffix: str, direct: bool
) -> None:
    inner = tmp_path / f"inner.{inner_suffix}"
    outer = tmp_path / f"outer.{outer_suffix}"
    _make_archive(inner, "story.txt", b"An ordinary story.")
    _make_archive(outer, inner.name, inner.read_bytes())
    validator = FileValidator(custom_media_configs={"archive": {"allowed_mimetypes": None}})
    with (
        patch.object(validator, "validate_file", wraps=validator.validate_file) as validate,
        patch.object(validator, "_scan_file_with_yara", wraps=validator._scan_file_with_yara) as scan,
    ):
        if direct:
            result = validator.validate_archive_contents(outer)
        else:
            result = process_and_validate_file(outer, validator, original_filename=f"upload.{outer_suffix}")

    assert result.is_valid, result.issues
    paths = [Path(call.args[0]) for call in validate.call_args_list]
    assert [path.name for path in paths] == [outer.name, inner.name, "story.txt"]
    assert paths[0] == outer
    assert [Path(call.args[0]) for call in scan.call_args_list] == paths


@pytest.mark.unit
def test_direct_archive_rejects_invalid_outer_file_before_opening(tmp_path: Path) -> None:
    outer = tmp_path / "outer.zip"
    _make_archive(outer, "story.txt", b"Short story")
    validator = FileValidator(custom_media_configs={"archive": {"allowed_extensions": {".tar"}}})
    with patch.object(zipfile, "ZipFile", wraps=zipfile.ZipFile) as opened:
        result = validator.validate_archive_contents(outer)
    assert not result.is_valid
    assert "Claimed extension" in " ".join(result.issues)
    opened.assert_not_called()


@pytest.fixture
def archive_mime_table(monkeypatch):
    """Keep filename-policy cases independent of host MIME registry aliases."""
    table = mimetypes.MimeTypes()
    table.add_type("application/zip", ".zip")
    table.add_type("application/x-tar", ".tar")
    monkeypatch.setattr(Upload_Sink, "mimetypes", table)
    return table


@pytest.mark.unit
def test_unapproved_registry_alias_rejects_claimed_name(tmp_path, archive_mime_table):
    archive_mime_table.add_type("application/x-zip-compressed", ".zip")
    path = tmp_path / "staged.tar"
    _make_archive(path, "story.txt", b"Short story")
    validator = FileValidator(custom_media_configs={"archive": {"allowed_mimetypes": {"application/zip"}}})
    validator.magic_available = False
    validator.python_magic_available = False

    result = process_and_validate_file(path, validator, original_filename="claimed.zip")

    assert not result.is_valid  # nosec B101 - pytest assertion
    assert any(  # nosec B101 - pytest assertion
        "claimed.zip" in issue and "application/x-zip-compressed" in issue for issue in result.issues
    )


@pytest.mark.unit
@pytest.mark.usefixtures("archive_mime_table")
@pytest.mark.parametrize(
    "rules",
    [
        {"allowed_extensions": {".zip"}, "allowed_mimetypes": None},
        {"allowed_mimetypes": {"application/zip"}},
    ],
)
def test_upload_keeps_staged_name_checks_without_another_scan(tmp_path: Path, rules: dict) -> None:
    outer = tmp_path / "staged.tar"
    _make_archive(outer, "story.txt", b"Short story")
    validator = FileValidator(custom_media_configs={"archive": rules})
    validator.magic_available = False
    validator.python_magic_available = False
    with patch.object(validator, "validate_file", wraps=validator.validate_file) as validate:
        result = process_and_validate_file(outer, validator, original_filename="claimed.zip")
    assert not result.is_valid
    assert "staged.tar" in " ".join(result.issues)
    validate.assert_called_once()


@pytest.mark.unit
@pytest.mark.usefixtures("archive_mime_table")
@pytest.mark.parametrize(
    "staged_name, extensions, mimes, accepted",
    [
        ("no-extension", {".zip"}, set(), False),
        ("lost.unknown-type", set(), {"application/zip"}, False),
        ("lost.unknown-type", None, None, True),
        ("lost.unknown-type", set(), set(), True),
        ("copy.TAR", {".ZIP", ".TAR"}, {"APPLICATION/ZIP", "APPLICATION/X-TAR"}, True),
    ],
)
def test_renamed_archive_matches_disk_filename_policy(
    tmp_path: Path, staged_name: str, extensions: set[str] | None, mimes: set[str] | None, accepted: bool
) -> None:
    path = tmp_path / staged_name
    _make_archive(path, "note.txt", b"Note")
    validator = FileValidator(
        custom_media_configs={"archive": {"allowed_extensions": extensions, "allowed_mimetypes": mimes}}
    )
    validator.magic_available = False
    validator.python_magic_available = False
    validator.archive_scanning_available = False
    disk = validator.validate_file(path, media_type_key="archive")
    result = process_and_validate_file(path, validator, original_filename="upload.zip")
    assert result.is_valid == disk.is_valid == accepted
    if accepted:
        assert result.detected_mime_type == disk.detected_mime_type
    else:
        assert all(issue in " ".join(result.issues) for issue in disk.issues)


@pytest.mark.unit
@pytest.mark.parametrize("direct", [True, False])
def test_disabled_content_scanning_only_validates_the_container(tmp_path: Path, direct: bool) -> None:
    outer = tmp_path / "outer.zip"
    _make_archive(outer, "story.txt", b"Short story")
    validator = FileValidator(custom_media_configs={"archive": {"scan_contents": False, "allowed_mimetypes": None}})
    with patch.object(validator, "validate_file", wraps=validator.validate_file) as validate:
        result = validator.validate_archive_contents(outer) if direct else process_and_validate_file(outer, validator)
    assert result.is_valid, result.issues
    validate.assert_called_once()
    assert validate.call_args.args[0] == outer


@pytest.mark.unit
@pytest.mark.asyncio
async def test_shallow_email_upload_checks_only_the_container(tmp_path: Path) -> None:
    from fastapi import UploadFile

    from tldw_Server_API.app.core.Ingestion_Media_Processing.input_sourcing import save_uploaded_files

    outer = tmp_path / "mail.zip"
    _make_archive(outer, "note.txt", b"Mail attachment")
    upload = UploadFile(filename="emails.zip", file=BytesIO(outer.read_bytes()))
    validator = FileValidator(custom_media_configs={"archive": {"allowed_mimetypes": None}})
    with patch.object(validator, "validate_file", wraps=validator.validate_file) as validate:
        saved, errors = await save_uploaded_files(
            [upload], tmp_path, validator, allowed_extensions=[".zip"], skip_archive_scanning=True
        )
    assert not errors
    validate.assert_called_once()
    assert validate.call_args.args[0] == saved[0]["path"]
    assert validate.call_args.kwargs["media_type_key"] == "archive"


@pytest.mark.unit
def test_validate_tar_archive_simple(tmp_path: Path):
    # Create a simple tar archive with one small file
    inner_dir = tmp_path / "inner"
    inner_dir.mkdir()
    (inner_dir / "a.txt").write_text("hello", encoding="utf-8")

    tar_path = tmp_path / "sample.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(inner_dir / "a.txt", arcname="a.txt")

    # Avoid MIME enforcement to make test robust across environments
    validator = FileValidator(custom_media_configs={
        "archive": {"allowed_mimetypes": None}
    })

    res = validator.validate_archive_contents(tar_path)
    assert res.is_valid, f"Expected valid tar archive, got issues: {res.issues}"


@pytest.mark.unit
def test_validate_tar_archive_limits(tmp_path: Path):
    # Create a tar archive with two files and set limit=1
    (tmp_path / "f1.txt").write_text("x", encoding="utf-8")
    (tmp_path / "f2.txt").write_text("y", encoding="utf-8")
    tar_path = tmp_path / "many.tar"
    with tarfile.open(tar_path, "w") as tar:
        tar.add(tmp_path / "f1.txt", arcname="f1.txt")
        tar.add(tmp_path / "f2.txt", arcname="f2.txt")

    validator = FileValidator(custom_media_configs={
        "archive": {
            "allowed_mimetypes": None,
            "max_internal_files": 1,
        }
    })

    res = validator.validate_archive_contents(tar_path)
    assert not res.is_valid
    joined = " ".join(res.issues).lower()
    assert "too many files" in joined or "exceeded max internal file limit" in joined


@pytest.mark.unit
def test_nested_archive_scanning_detects_inner_payload(tmp_path: Path):
    inner_zip = tmp_path / "inner.zip"
    with zipfile.ZipFile(inner_zip, "w") as zf:
        zf.writestr("payload.exe", b"MZ")

    outer_zip = tmp_path / "outer.zip"
    with zipfile.ZipFile(outer_zip, "w") as zf:
        zf.write(inner_zip, arcname="inner.zip")

    validator = FileValidator(custom_media_configs={
        "archive": {
            "allowed_mimetypes": None,
            "max_internal_files": 10,
            "max_depth": 2,
        }
    })

    res = validator.validate_archive_contents(outer_zip)
    assert not res.is_valid
    message = " ".join(res.issues).lower()
    assert "nested archive" in message or ".exe" in message


@pytest.mark.unit
def test_html_sanitization_removes_script():
    validator = FileValidator()
    html = "<html><head><script>alert('x')</script></head><body><p>OK</p></body></html>"
    cleaned = validator.sanitize_html_content(html, config={"strip": True})
    assert "script" not in cleaned.lower()
    assert "ok" in cleaned.lower()


@pytest.mark.unit
def test_xml_sanitization_strips_comments_and_pi():
    try:
        import defusedxml  # noqa: F401
    except Exception:
        pytest.skip("defusedxml not installed")

    validator = FileValidator()
    xml = """<?xml version='1.0'?>
    <?processing instruction?>
    <!-- a comment -->
    <root><child>ok</child></root>
    """
    cleaned = validator.sanitize_xml_content(xml, config={"strip_comments": True, "strip_processing_instructions": True})
    low = cleaned.lower()
    assert "processing" not in low and "comment" not in low
    assert "child" in low and "ok" in low


@pytest.mark.unit
def test_email_html_body_is_sanitized_before_text_conversion():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import (
        Email_Processing_Lib as email_lib,
    )

    eml = (
        b"From: A <a@example.com>\r\n"
        b"To: B <b@example.com>\r\n"
        b"Subject: HTML Body\r\n"
        b"MIME-Version: 1.0\r\n"
        b"Content-Type: text/html; charset=utf-8\r\n\r\n"
        b"<html><body><script>alert('x')</script><p>Hello</p></body></html>"
    )

    result = email_lib.process_email_task(
        file_bytes=eml,
        filename="test.eml",
        perform_chunking=False,
        perform_analysis=False,
    )

    assert result.get("status") == "Success"
    content = str(result.get("content") or "").lower()
    assert "hello" in content
    assert "alert" not in content
    assert "script" not in content


@pytest.mark.unit
def test_email_task_sanitizes_parse_failure(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import (
        Email_Processing_Lib as email_lib,
    )

    def _fail_parse(*_args, **_kwargs):
        raise RuntimeError("email parser exploded at /private/email/source.eml")

    monkeypatch.setattr(email_lib, "parse_eml_bytes", _fail_parse)

    result = email_lib.process_email_task(
        file_bytes=b"not an email",
        filename="source.eml",
        perform_chunking=False,
        perform_analysis=False,
    )

    assert result["status"] == "Error"
    assert result["error"] == "Email processing failed"
    assert "email parser exploded" not in str(result)
    assert "/private/email/source.eml" not in str(result)


@pytest.mark.unit
def test_email_task_sanitizes_chunking_failure(monkeypatch):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import (
        Email_Processing_Lib as email_lib,
    )

    monkeypatch.setattr(
        email_lib,
        "parse_eml_bytes",
        lambda *_args, **_kwargs: ("hello world", {"title": "Email"}, []),
    )

    def _fail_chunking(*_args, **_kwargs):
        raise RuntimeError("email chunker exploded at /private/email/chunks")

    monkeypatch.setattr(email_lib, "improved_chunking_process", _fail_chunking)

    result = email_lib.process_email_task(
        file_bytes=b"email",
        filename="source.eml",
        perform_chunking=True,
        perform_analysis=False,
    )

    assert result["status"] == "Success"
    assert result["warnings"] == ["Chunking failed"]
    assert result["chunks"][0]["metadata"]["error"] == "Email chunking failed"
    assert "email chunker exploded" not in str(result)
    assert "/private/email/chunks" not in str(result)


@pytest.mark.unit
def test_email_archive_rejects_oversized_member(tmp_path: Path):
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import (
        Email_Processing_Lib as email_lib,
    )

    archive_cfg = email_lib.DEFAULT_MEDIA_TYPE_CONFIG.get("archive", {})
    original_member_cap = archive_cfg.get("max_member_uncompressed_size_mb", 100)
    try:
        archive_cfg["max_member_uncompressed_size_mb"] = 1
        large_body = b"x" * (2 * 1024 * 1024)
        eml_payload = (
            b"From: A <a@example.com>\r\n"
            b"To: B <b@example.com>\r\n"
            b"Subject: Big\r\n"
            b"MIME-Version: 1.0\r\n"
            b"Content-Type: text/plain; charset=utf-8\r\n\r\n"
            + large_body
        )
        bio = BytesIO()
        with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("big.eml", eml_payload)

        results = email_lib.process_eml_archive_bytes(
            file_bytes=bio.getvalue(),
            archive_name="emails.zip",
            perform_chunking=False,
            perform_analysis=False,
        )
        assert results and results[0].get("status") == "Error"
        assert "member exceeds uncompressed size limit" in str(
            results[0].get("error", "")
        ).lower()
    finally:
        archive_cfg["max_member_uncompressed_size_mb"] = original_member_cap


@pytest.mark.unit
def test_email_archive_rejects_unsafe_member_path():
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import (
        Email_Processing_Lib as email_lib,
    )

    bio = BytesIO()
    with zipfile.ZipFile(bio, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("../escape.eml", b"From: A <a@example.com>\r\n\r\nbody")

    results = email_lib.process_eml_archive_bytes(
        file_bytes=bio.getvalue(),
        archive_name="emails.zip",
        perform_chunking=False,
        perform_analysis=False,
    )
    assert results and results[0].get("status") == "Error"
    assert "unsafe member path" in str(results[0].get("error", "")).lower()
