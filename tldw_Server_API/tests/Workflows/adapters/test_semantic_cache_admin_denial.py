"""TASK-13950.221: the Workflows semantic cache step reports an embeddings refusal with its code."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Workflows.adapters.rag import query as query_adapter
from tldw_Server_API.tests.helpers.embedding_policy import (
    DENIAL_CASES,
    deny,
    engine_must_not_run,  # noqa: F401 - a pytest fixture, used by name
)
from tldw_Server_API.tests.Workflows.adapters.test_semantic_cache_embeds_via_batch_function import (
    cache_store,  # noqa: F401 -- pytest discovers the imported fixtures in this module
)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", DENIAL_CASES)
@pytest.mark.usefixtures("engine_must_not_run", "cache_store")
async def test_cache_check_reports_the_refusal_code(case):
    deny(case)

    result = await query_adapter.run_semantic_cache_check_adapter({"query": "calm"}, {"user_id": "7"})

    assert result == {"cache_hit": False, "query": "calm", "error": "embedding_refused", "error_code": case}
