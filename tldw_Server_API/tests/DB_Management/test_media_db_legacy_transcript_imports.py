import ast
import importlib
import inspect

from tldw_Server_API.app.core.DB_Management.media_db import legacy_transcripts
from tldw_Server_API.tests.DB_Management._media_db_legacy_stub import (
    install_legacy_media_db_stub,
)


def test_media_db_v2_no_longer_reexports_transcript_helpers(monkeypatch) -> None:
    media_db_v2 = install_legacy_media_db_stub(monkeypatch)

    assert not hasattr(media_db_v2, "upsert_transcript")
    assert not hasattr(media_db_v2, "soft_delete_transcript")


def test_audio_streaming_imports_upsert_transcript_from_legacy_transcripts(
    monkeypatch,
) -> None:
    media_db_v2 = install_legacy_media_db_stub(monkeypatch)
    audio_streaming = importlib.import_module(
        "tldw_Server_API.app.api.v1.endpoints.audio.audio_streaming"
    )

    def _shim_should_not_be_bound(*args, **kwargs):
        raise AssertionError(
            "audio_streaming should not bind upsert_transcript from Media_DB_v2"
        )

    monkeypatch.setattr(
        media_db_v2,
        "upsert_transcript",
        _shim_should_not_be_bound,
        raising=False,
    )

    reloaded = importlib.reload(audio_streaming)
    assert reloaded.legacy_transcripts is legacy_transcripts
    calls = [
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(inspect.getsource(reloaded)))
        if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == "upsert_transcript"
    ]
    if calls != ["legacy_transcripts.upsert_transcript"]:
        raise AssertionError(f"Unexpected transcript dispatch: {calls}")
