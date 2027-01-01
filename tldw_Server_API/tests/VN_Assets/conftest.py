"""Keep VN prompt estimates independent of external tokenizer downloads."""

from collections.abc import Iterator

import pytest
import tiktoken.load
from requests import RequestException

from tldw_Server_API.app.core.VN_Assets.prompts import _get_prompt_token_encoder


@pytest.fixture(autouse=True)
def offline_vn_tokenizer(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Exercise the production fallback on cache misses without contacting the BPE host."""
    read_file = tiktoken.load.read_file

    def read_local_or_cached(path: str) -> bytes:
        if path == "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken":
            raise RequestException("offline VN token cache")
        return read_file(path)

    monkeypatch.setattr(tiktoken.load, "read_file", read_local_or_cached)
    _get_prompt_token_encoder.cache_clear()
    try:
        yield
    finally:
        _get_prompt_token_encoder.cache_clear()
