import pytest
from pydantic import ValidationError

pytestmark = pytest.mark.unit


def test_websearch_request_accepts_max_archived_threads_per_board():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    payload = WebSearchRequest(
        query="rust memory safety",
        engine="4chan",
        max_archived_threads_per_board=200,
    )

    assert payload.max_archived_threads_per_board == 200


def test_websearch_request_rejects_max_archived_threads_per_board_out_of_range():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    with pytest.raises(ValidationError):
        WebSearchRequest(
            query="rust memory safety",
            engine="4chan",
            max_archived_threads_per_board=0,
        )

    with pytest.raises(ValidationError):
        WebSearchRequest(
            query="rust memory safety",
            engine="4chan",
            max_archived_threads_per_board=501,
        )


def test_websearch_request_defaults_max_archived_threads_per_board_to_none():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    payload = WebSearchRequest(
        query="rust memory safety",
        engine="4chan",
    )

    assert payload.max_archived_threads_per_board is None


def test_websearch_request_accepts_searxng_alias():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    payload = WebSearchRequest(
        query="rust memory safety",
        engine="searxng",
    )

    assert payload.engine == "searx"


def test_websearch_request_accepts_deepseek_and_need_content():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    payload = WebSearchRequest(
        query="deepseek search api",
        engine="deepseek",
        deepseek_need_content=True,
    )
    assert payload.engine == "deepseek"
    assert payload.deepseek_need_content is True


def test_websearch_request_rejects_deepseek_query_over_128_chars():
    from tldw_Server_API.app.api.v1.schemas.websearch_schemas import WebSearchRequest

    with pytest.raises(ValidationError, match="128-character limit"):
        WebSearchRequest(
            query="a" * 115,
            engine="deepseek",
            site_blacklist=["very-long-domain.example.com"],
        )
