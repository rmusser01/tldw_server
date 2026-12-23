"""File export validation and rendering through the mounted API and Jobs handler."""

import asyncio
import base64
import csv
import json
from io import BytesIO, StringIO
from unittest.mock import patch

import pytest
from openpyxl import load_workbook

from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.exceptions import FileArtifactsValidationError
from tldw_Server_API.app.core.File_Artifacts import file_artifacts_service, jobs_worker
from tldw_Server_API.app.core.File_Artifacts.adapters.data_table_adapter import DataTableAdapter
from tldw_Server_API.app.core.File_Artifacts.adapters.xlsx_adapter import XlsxAdapter
from tldw_Server_API.app.core.Jobs.manager import JobManager
from tldw_Server_API.app.core.Jobs.worker_sdk import WorkerConfig, WorkerSDK
from tldw_Server_API.tests.Files.test_files_endpoint import client_with_user as client_with_user

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("adapter", [XlsxAdapter(), DataTableAdapter()])
def test_workbook_writer_classifies_invalid_historical_cells(adapter):
    structured = adapter.normalize({"columns": ["Value"], "rows": [[{"private": "value"}]]})
    with pytest.raises(FileArtifactsValidationError) as failure:
        adapter.export(structured, format="xlsx")
    assert failure.value.code == "xlsx_cell_type_invalid"
    assert "private" not in str(failure.value)


def test_empty_table_exports_keep_their_existing_representations():
    adapter = DataTableAdapter()
    table = adapter.normalize({"columns": ["second", "first"], "rows": []})
    assert list(csv.reader(StringIO(adapter.export(table, format="csv").content.decode()))) == [table["columns"]]
    assert json.loads(adapter.export(table, format="json").content) == []
    workbook = load_workbook(BytesIO(adapter.export(table, format="xlsx").content))
    assert list(workbook.active.values) == [tuple(table["columns"])]


@pytest.fixture
def export_jobs(tmp_path, monkeypatch):
    manager = JobManager(db_path=str(tmp_path / "jobs.sqlite"), backend="sqlite")
    monkeypatch.setattr(file_artifacts_service, "jobs_manager_from_env", lambda: manager)
    return manager


@pytest.mark.parametrize(
    ("file_type", "format", "payload", "code", "path"),
    [
        ("data_table", "json", {"columns": [1, "1"], "rows": [["left", "right"]]}, "duplicate_columns", "columns"),
        (
            "xlsx",
            "xlsx",
            {"sheets": [{"name": "Q1/Q2", "columns": ["a"], "rows": []}]},
            "sheet_name_invalid",
            "sheets[0].name",
        ),
        ("xlsx", "xlsx", {"name": "Q1\x01Q2", "columns": ["a"], "rows": []}, "sheet_name_invalid", "sheets[0].name"),
        (
            "xlsx",
            "xlsx",
            {"sheets": [{"columns": ["ok"], "rows": []}, {"columns": ["a", "b"], "rows": [[0, {"private": 3}]]}]},
            "xlsx_cell_type_invalid",
            "sheets[1].rows[0][1]",
        ),
        ("xlsx", "xlsx", {"columns": ["a"], "rows": [[[1, 2]]]}, "xlsx_cell_type_invalid", "sheets[0].rows[0][0]"),
        (
            "data_table",
            "xlsx",
            {"columns": ["a"], "rows": [[{"private": [1]}]]},
            "xlsx_cell_type_invalid",
            "rows[0][0]",
        ),
        ("data_table", "xlsx", {"columns": ["a"], "rows": [["bad\x01cell"]]}, "xlsx_text_invalid", "rows[0][0]"),
        ("data_table", "xlsx", {"columns": ["a"], "rows": [[10**400]]}, "xlsx_number_invalid", "rows[0][0]"),
        ("xlsx", "xlsx", {"columns": ["bad\ufffeheader"], "rows": []}, "xlsx_text_invalid", "sheets[0].columns[0]"),
    ],
)
def test_rejected_table_export_never_creates_an_artifact_or_job(
    client_with_user, export_jobs, file_type, format, payload, code, path
):
    with patch.object(
        CollectionsDatabase, "create_file_artifact", autospec=True, side_effect=CollectionsDatabase.create_file_artifact
    ) as create:
        for mode, async_mode in [("url", "async"), ("inline", "sync"), ("url", "sync"), ("url", "auto")]:
            response = client_with_user.post(
                "/api/v1/files/create",
                json={
                    "file_type": file_type,
                    "payload": payload,
                    # A one-byte budget makes auto choose the queue even for these small inputs.
                    "options": {"persist": True, "max_bytes": 1 if async_mode == "auto" else None},
                    "export": {"format": format, "mode": mode, "async_mode": async_mode},
                },
            )
            assert response.status_code == 422, response.text
            detail = response.json()["detail"]
            if format == "json":
                assert detail == "duplicate_columns"
            else:
                assert [(issue["code"], issue["path"]) for issue in detail["errors"]] == [(code, path)]
        create.assert_not_called()
    assert export_jobs.list_jobs(domain="files", owner_user_id="321") == []


def test_historical_xlsx_export_job_keeps_invalid_cells_terminal(client_with_user, export_jobs):
    payload = {"columns": ["Value"], "rows": [[[1, 2]]]}
    created = client_with_user.post(
        "/api/v1/files/create", json={"file_type": "data_table", "payload": payload, "options": {"persist": True}}
    )
    assert created.status_code == 200, created.text
    artifact = created.json()["artifact"]
    job = export_jobs.create_job(
        domain="files",
        queue="default",
        job_type="file_artifact_export",
        owner_user_id="321",
        payload={"file_id": artifact["file_id"], "user_id": "321", "export_format": "xlsx"},
    )
    with CollectionsDatabase.for_user(user_id="321") as cdb:
        cdb.update_file_artifact_export(
            artifact["file_id"],
            export_status="pending",
            export_format="xlsx",
            export_job_id=str(job["id"]),
        )
    sdk = WorkerSDK(export_jobs, WorkerConfig(domain="files", queue="default", worker_id="historical-xlsx"))
    errors = []

    async def consume(claim):
        try:
            return await jobs_worker._handle_export_job(claim)
        except jobs_worker.FileArtifactsJobError as exc:
            errors.append(exc)
            raise
        finally:
            sdk.stop()

    asyncio.run(sdk.run(handler=consume, on_failed=jobs_worker._record_terminal_failure))
    assert len(errors) == 1 and not errors[0].retryable and str(errors[0]) == "xlsx_cell_type_invalid"
    assert export_jobs.get_job(job["id"], owner_user_id="321")["status"] == "failed"
    with CollectionsDatabase.for_user(user_id="321") as cdb:
        assert cdb.get_file_artifact(artifact["file_id"]).export_status == "none"


@pytest.mark.parametrize("format", ["csv", "json", "xlsx"])
def test_table_export_writers_agree_for_inline_and_queued_data(client_with_user, export_jobs, format):
    columns = ["Value", "value"] if format == "json" else ["Value", "Value"]
    rows = [[0, "=A1"], [False, None], [2.5, ""]]
    if format == "json":
        rows.append([{"nested": [1, 2]}, ["a", "b"]])
    for file_type in ["data_table", "xlsx"] if format == "xlsx" else ["data_table"]:
        sheet = {"columns": columns, "rows": rows}
        payload = {"sheets": [{"name": "Quarter 1", **sheet}]} if file_type == "xlsx" else sheet
        for mode, async_mode in [("inline", "sync"), ("url", "async")]:
            response = client_with_user.post(
                "/api/v1/files/create",
                json={
                    "file_type": file_type,
                    "title": "Display/title",
                    "payload": payload,
                    "options": {"persist": True},
                    "export": {"format": format, "mode": mode, "async_mode": async_mode},
                },
            )
            assert response.status_code == (200 if mode == "inline" else 202), response.text
            artifact = response.json()["artifact"]
            codes = [item["code"] for item in artifact["validation"]["warnings"]]
            assert codes == ([] if format == "json" else ["duplicate_columns"])
            if mode == "inline":
                data = base64.b64decode(artifact["export"]["content_b64"])
            else:
                job = export_jobs.get_job(int(artifact["export"]["job_id"]), owner_user_id="321")
                assert asyncio.run(jobs_worker._handle_export_job(job))["status"] == "ready"
                download = client_with_user.get(f"/api/v1/files/{artifact['file_id']}/export?format={format}")
                assert download.status_code == 200, download.text
                data = download.content
            if format == "csv":
                assert list(csv.reader(StringIO(data.decode()))) == [columns, ["0", "'=A1"], ["False", ""], ["2.5", ""]]
            elif format == "json":
                assert json.loads(data) == [dict(zip(columns, row, strict=True)) for row in rows]
            else:
                workbook = load_workbook(BytesIO(data))
                assert workbook.sheetnames == (["Quarter 1"] if file_type == "xlsx" else ["Sheet1"])
                assert list(workbook.active.values) == [tuple(columns), (0, "'=A1"), (False, None), (2.5, None)]
                assert workbook.active["B2"].data_type == "s"


@pytest.mark.parametrize("owner", [None, "654"])
def test_export_requires_matching_queue_owner(owner: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not open any account's storage for a mismatched or orphaned export."""
    job = {"owner_user_id": owner, "payload": {"user_id": "321", "file_id": 1, "export_format": "csv"}}
    monkeypatch.setattr(jobs_worker.CollectionsDatabase, "for_user", lambda **kwargs: pytest.fail("opened store"))
    with pytest.raises(jobs_worker.FileArtifactsJobError) as error:
        asyncio.run(jobs_worker._handle_export_job(job))
    assert not error.value.retryable
