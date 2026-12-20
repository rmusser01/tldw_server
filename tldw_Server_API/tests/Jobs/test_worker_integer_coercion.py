"""Configuration and payload integer semantics shared by the Jobs workers."""

from importlib import import_module

import pytest

from tldw_Server_API.app.core.Jobs.worker_utils import coerce_int

pytestmark = pytest.mark.unit

WORKERS = (
    "tldw_Server_API.app.core.Chatbooks.services.jobs_worker",
    "tldw_Server_API.app.core.Embeddings.services.jobs_worker",
    "tldw_Server_API.app.core.Evaluations.embeddings_abtest_jobs_worker",
    "tldw_Server_API.app.core.Prompt_Management.prompt_studio.services.jobs_worker",
    "tldw_Server_API.app.services.media_ingest_jobs_worker",
    "tldw_Server_API.app.services.presentation_render_jobs_worker",
)


@pytest.mark.parametrize("worker", WORKERS)
@pytest.mark.parametrize(
    ("value", "default", "expected"),
    [(" -17 ", 60, -17), ("0", 20, 0), ("bad", 180, 180), (None, 5, 5), (1.9, 30, 1)],
)
def test_worker_integer_conversion(worker: str, value: object, default: int, expected: int) -> None:
    """Each caller keeps its own fallback even when the parsed value is zero."""
    convert = import_module(worker)._coerce_int
    assert convert(value, default) == coerce_int(value, default) == expected


@pytest.mark.parametrize("worker", WORKERS)
def test_worker_integer_overflow_is_not_a_default(worker: str) -> None:
    """An infinite numeric input must still surface an overflow."""
    convert = import_module(worker)._coerce_int
    with pytest.raises(OverflowError):
        convert(float("inf"), 60)
