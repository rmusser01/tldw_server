"""Configured email analysis across HTTP processing, archive expansion and persistence."""

import asyncio
from email.message import EmailMessage
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from tldw_Server_API.app.core.DB_Management.media_db import api
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.scope_context import scoped_context
from tldw_Server_API.app.core.exceptions import ChatAuthenticationError
from tldw_Server_API.app.core.Ingestion_Media_Processing import persistence
from tldw_Server_API.app.core.Ingestion_Media_Processing.Email import Email_Processing_Lib as email_lib
from tldw_Server_API.app.core.LLM_Calls import Summarization_General_Lib as summary

pytestmark = pytest.mark.integration
_ANALYSIS = "Send the report on Friday."
_PRIVATE = "private-credential-value"


@pytest.fixture
def eml():
    """Generate a valid standalone email and archive member."""
    message = EmailMessage()
    message["From"] = "alice@example.test"
    message["To"] = "bob@example.test"
    message["Subject"] = "Deadline"
    message["Message-ID"] = "<report@example.test>"
    message.set_content("The report should be sent on Friday.")
    return message.as_bytes()


def _upload(eml: bytes, archive: bool) -> tuple[str, bytes]:
    """Wrap the email only when exercising archive processing."""
    if not archive:
        return "report.eml", eml
    output = BytesIO()
    with ZipFile(output, "w") as container:
        container.writestr("report.eml", eml)
    return "mail.zip", output.getvalue()


@pytest.fixture
def adapter(monkeypatch):
    """Use the real summarizer and credential selection up to the provider boundary."""
    chat = Mock(return_value={"choices": [{"message": {"content": _ANALYSIS}}]})
    config = {
        "openai_api": {"api_key": _PRIVATE, "model": "test-hosted"},
        "ollama_api": {"api_key": None, "model": "test-local"},
    }
    monkeypatch.setattr(summary, "load_and_log_configs", lambda: config)
    monkeypatch.setattr(
        summary, "get_registry", lambda: SimpleNamespace(get_adapter=lambda name: SimpleNamespace(chat=chat))
    )
    return chat


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_configured_email_analysis_reaches_http_response(
    client_with_single_user,
    adapter,
    eml,
    archive,
    provider,
):
    client, _ = client_with_single_user
    name, data = _upload(eml, archive)
    response = client.post(
        "/api/v1/media/process-emails",
        files={"files": (name, data, "application/octet-stream")},
        data={
            "perform_analysis": "true",
            "api_name": provider,
            "system_prompt": "Summarize",
            "perform_chunking": "false",
            "accept_archives": str(archive).lower(),
        },
    )
    assert response.status_code == 200, response.text
    [item] = response.json()["results"]
    assert item["analysis"] == _ANALYSIS
    assert _PRIVATE not in response.text
    adapter.assert_called_once()
    assert adapter.call_args.args[0]["api_key"] == (_PRIVATE if provider == "openai" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("provider", ["openai", "ollama"])
async def test_configured_email_analysis_is_saved_with_the_document(
    tmp_path,
    adapter,
    eml,
    archive,
    provider,
):
    name, data = _upload(eml, archive)
    source = tmp_path / name
    source.write_bytes(data)
    path = str(tmp_path / "media.db")
    with scoped_context(user_id=42):
        result = await persistence.process_document_like_item(
            item_input_ref=name,
            processing_source=str(source),
            media_type="email",
            is_url=False,
            form_data=SimpleNamespace(
                api_name=provider,
                perform_analysis=True,
                system_prompt="Summarize",
                accept_archives=archive,
                perform_chunking=False,
                perform_claims_extraction=False,
                generate_embeddings=False,
            ),
            chunk_options=None,
            temp_dir=tmp_path,
            loop=asyncio.get_running_loop(),
            db_path=path,
            client_id="42",
            user_id=42,
        )
        adapter.assert_called_once()
        assert result["status"] == "Success", result
        item = result["children"][0] if archive else result
        assert item["analysis"] == _ANALYSIS
        media_id = result["child_db_results"][0]["db_id"] if archive else result["db_id"]
        db = MediaDatabase(db_path=path, client_id="42")
        try:
            [version] = api.list_document_versions(db, media_id, include_content=True)
            assert version["analysis_content"] == _ANALYSIS
        finally:
            db.close_connection()


def test_unavailable_credentials_report_a_safe_warning(adapter, eml, monkeypatch):
    monkeypatch.setattr(summary, "load_and_log_configs", lambda: {"openai_api": {"model": "test-hosted"}})
    adapter.side_effect = ChatAuthenticationError(_PRIVATE)
    result = email_lib.process_email_task(
        file_bytes=eml,
        filename="report.eml",
        perform_analysis=True,
        api_name="openai",
        perform_chunking=False,
    )
    adapter.assert_called_once()
    assert result["status"] == "Success"
    assert result["analysis"] is None
    assert result["warnings"] == ["Email analysis failed. Check the provider credentials."]
    assert _PRIVATE not in str(result)


@pytest.mark.parametrize(
    "outcome",
    [RuntimeError(_PRIVATE * 500), "Error: " + _PRIVATE, None, "  "],
    ids=["raised", "legacy", "none", "blank"],
)
def test_analysis_errors_do_not_become_email_content_or_private_warnings(monkeypatch, eml, outcome):
    analyze = Mock(side_effect=[outcome])
    monkeypatch.setattr(summary, "analyze", analyze)
    result = email_lib.process_email_task(
        file_bytes=eml,
        filename="report.eml",
        perform_analysis=True,
        api_name="openai",
        perform_chunking=False,
    )
    analyze.assert_called_once()
    assert result["analysis"] is None
    assert result["warnings"] == ["Email analysis failed."]
    assert _PRIVATE not in str(result)


def test_disabled_analysis_skips_the_configured_provider(eml, adapter):
    result = email_lib.process_email_task(
        file_bytes=eml,
        filename="report.eml",
        perform_analysis=False,
        api_name="openai",
        perform_chunking=False,
    )
    adapter.assert_not_called()
    assert result["analysis"] is None
    assert result["warnings"] == []
