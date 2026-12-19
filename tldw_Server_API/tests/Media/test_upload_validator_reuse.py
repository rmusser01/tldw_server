"""Email and ebook requests reuse the configured native MIME detector."""

from types import ModuleType
from unittest.mock import Mock

import pytest

from tldw_Server_API.app.api.v1.API_Deps import validations_deps
from tldw_Server_API.app.api.v1.endpoints import media
from tldw_Server_API.app.core.Ingestion_Media_Processing import Upload_Sink
from tldw_Server_API.app.core.Ingestion_Media_Processing.Books import Book_Processing_Lib
from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import Email_Processing_Lib

pytestmark = pytest.mark.integration


def test_validator_fallback_tracks_configuration_and_respects_media_override(monkeypatch):
    """A missing legacy export uses the current configured instance."""
    exports = ModuleType("upload_exports")
    original = validations_deps.file_validator_instance
    configured = Mock()
    monkeypatch.setattr(validations_deps, "file_validator_instance", configured)
    assert validations_deps.resolve_media_file_validator(exports) is configured
    monkeypatch.setattr(exports, "file_validator_instance", original, raising=False)
    assert validations_deps.resolve_media_file_validator(exports) is original


@pytest.fixture
def mime_detector(monkeypatch):
    """Simulate the optional MIME library while using the configured validator."""
    validator = media.file_validator_instance
    assert validator is validations_deps.get_file_validator()
    native = Mock()
    monkeypatch.setattr(Upload_Sink, "puremagic", None)
    monkeypatch.setattr(Upload_Sink, "_get_python_magic_module", lambda: native)
    detector = Mock()
    monkeypatch.setattr(validator, "magic_available", False)
    monkeypatch.setattr(validator, "python_magic_available", True)
    monkeypatch.setattr(validator, "_python_magic_mime", detector)

    return native, detector


@pytest.mark.parametrize(
    "route, filename, mime, processor, method",
    [
        ("process-emails", "note.eml", "message/rfc822", Email_Processing_Lib, "process_email_task"),
        ("process-ebooks", "book.epub", "application/epub+zip", Book_Processing_Lib, "process_epub"),
    ],
)
def test_uploads_reuse_legacy_validator_and_native_detector(
    client_user_only, monkeypatch, mime_detector, route, filename, mime, processor, method
):
    """Keep the exported validator and fallback distinct on the second upload."""
    native, detector = mime_detector
    detector.from_file.return_value = mime

    def process(**kwargs):
        return {"status": "Success", "metadata": {}, "content": "Example content"}

    monkeypatch.setattr(processor, method, process)
    for index in range(2):
        if index:
            # A distinct dependency fallback must not supersede the legacy media export.
            monkeypatch.setattr(validations_deps, "file_validator_instance", Mock())
        response = client_user_only.post(
            f"/api/v1/media/{route}",
            files={"files": (filename, b"Example content", mime)},
            data={"perform_analysis": "false", "perform_chunking": "false"},
        )
        assert response.status_code == 200, response.text
        assert response.json()["results"][0]["status"] == "Success"
    assert detector.from_file.call_count == 2
    native.Magic.assert_not_called()
