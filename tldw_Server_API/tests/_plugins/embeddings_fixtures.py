"""Opt-in fixtures for tests that stub local embedding inference."""

import pytest


@pytest.fixture
def local_hf_tokenizer_lookups(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Tokenize mocked local inference inputs without downloading model assets."""
    from tldw_Server_API.tests.helpers.embedding_policy import stub_hf_tokenizer

    return stub_hf_tokenizer(monkeypatch)
