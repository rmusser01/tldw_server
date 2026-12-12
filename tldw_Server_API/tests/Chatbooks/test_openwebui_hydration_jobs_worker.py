from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Chatbooks.services import jobs_worker

pytestmark = pytest.mark.unit


def test_hydration_summary_caps_and_redacts_warnings():
    result = jobs_worker._openwebui_hydration_job_summary({
        "summary": {"referenced_files": 101, "failed_files": 101},
        "warnings": [f"Failed /private/openwebui/uploads/file-{index}.png" for index in range(101)],
    })

    assert result["referenced_files"] == 101
    assert len(result["warnings"]) == 100
    assert "/private/openwebui" not in repr(result["warnings"])


def test_redact_hydration_warning_redacts_windows_and_unc_paths():
    warning = jobs_worker._redact_hydration_warning(
        r"Failed C:\OpenWebUI\uploads\file.png and \\server\share\secret.pdf and /srv/openwebui/file.txt"
    )

    assert "C:\\OpenWebUI" not in warning
    assert "\\\\server\\share" not in warning
    assert "/srv/openwebui" not in warning
    assert warning.count("[redacted-path]") == 3


@pytest.mark.asyncio
async def test_handle_job_unsupported_job_type_still_errors(monkeypatch):
    monkeypatch.setattr(jobs_worker, "_get_service", lambda user_id: object())

    with pytest.raises(jobs_worker.ChatbooksJobError, match="Unsupported chatbooks job action: unknown"):
        await jobs_worker._handle_job(
            {
                "id": 46,
                "job_type": "unknown",
                "owner_user_id": "7",
                "payload": {"chatbooks_job_id": "legacy-job"},
            },
            jobs_manager=None,
        )
