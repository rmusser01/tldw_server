"""Verify row transfer and sample paging against both native dataset stores."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase

pytestmark = pytest.mark.integration


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.postgres)])
def dataset_db(request, tmp_path):
    backend = (
        DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
        if request.param == "postgres"
        else None
    )
    try:
        yield EvaluationsDatabase(str(tmp_path / "datasets.db"), backend=backend)
    finally:
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def stored_samples(dataset_db):
    samples = [
        {
            "input": {"index": index, "text": "A sample paragraph. " * 256},
            "expected": ["quoted \"text\"", None, False, 2**64],
            "metadata": {"batch": index // 128},
        }
        for index in range(256)
    ]
    dataset_id = dataset_db.create_dataset(
        name="Large fixture", samples=samples, created_by="alice", metadata={"purpose": "summary and sample reads"}
    )
    return dataset_id, samples


@pytest.fixture
def fetched_rows(dataset_db, monkeypatch):
    rows = []
    convert = dataset_db._row_to_dataset_dict

    def observe(row, **options):
        rows.append(dict(row))
        return convert(row, **options)

    monkeypatch.setattr(dataset_db, "_row_to_dataset_dict", observe)
    return rows


def test_dataset_catalog_and_metadata_detail_omit_sample_column(dataset_db, stored_samples, fetched_rows):
    dataset_id, samples = stored_samples
    second_id = dataset_db.create_dataset(name="Second fixture", samples=samples, created_by="alice")
    foreign_id = dataset_db.create_dataset(name="Other dataset", samples=samples, created_by="bob")

    first, has_more = dataset_db.list_datasets(limit=1, created_by="alice")
    assert has_more  # nosec B101
    assert first[0]["sample_count"] == len(samples)  # nosec B101
    last, has_more = dataset_db.list_datasets(limit=1, after=first[0]["id"], created_by="alice")
    assert not has_more  # nosec B101
    assert {first[0]["id"], last[0]["id"]} == {dataset_id, second_id}  # nosec B101
    detail = dataset_db.get_dataset(dataset_id, include_samples=False, created_by="alice")
    assert detail["metadata"] == {"purpose": "summary and sample reads"}  # nosec B101
    assert dataset_db.get_dataset(foreign_id, include_samples=False, created_by="alice") is None  # nosec B101
    assert dataset_db.count_datasets(created_by="alice") == 2  # nosec B101
    assert len(fetched_rows) == 3  # nosec B101
    assert all("samples" not in row for row in fetched_rows)  # nosec B101


def test_dataset_sample_page_transfers_only_its_ordered_slice(dataset_db, stored_samples, fetched_rows):
    dataset_id, samples = stored_samples
    offset = len(samples) - 2

    page = dataset_db.get_dataset(dataset_id, sample_limit=1, sample_offset=offset, created_by="alice")
    assert page["sample_count"] == len(samples)  # nosec B101
    assert page["samples"] == samples[offset:offset + 1]  # nosec B101
    payload = fetched_rows[0]["samples"]
    selected = json.loads(payload) if isinstance(payload, str) else payload
    assert len(selected) == 1  # nosec B101
    assert selected == page["samples"]  # nosec B101


def test_dataset_read_keeps_full_details_and_sample_boundaries(dataset_db, stored_samples):
    dataset_id, samples = stored_samples
    empty_id = dataset_db.create_dataset(name="Empty fixture", samples=[], created_by="alice")

    assert dataset_db.get_dataset(dataset_id)["samples"] == samples  # nosec B101
    assert dataset_db.get_dataset(dataset_id, sample_offset=len(samples) - 1)["samples"] == samples[-1:]  # nosec B101
    assert dataset_db.get_dataset(dataset_id, sample_limit=0)["samples"] == []  # nosec B101
    assert dataset_db.get_dataset(dataset_id, sample_limit=1, sample_offset=len(samples))["samples"] == []  # nosec B101
    assert dataset_db.get_dataset(dataset_id, sample_limit=1, sample_offset=10**24)["samples"] == []  # nosec B101
    assert dataset_db.get_dataset(dataset_id, sample_limit=10**24)["samples"] == samples  # nosec B101
    assert dataset_db.get_dataset(empty_id, sample_limit=1)["samples"] == []  # nosec B101
