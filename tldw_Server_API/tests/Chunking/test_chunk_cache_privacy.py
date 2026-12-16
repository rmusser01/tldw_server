"""The local text cache must distinguish provider contexts without retaining them."""

import re

import pytest

from tldw_Server_API.app.core.Chunking.base import ChunkerConfig
from tldw_Server_API.app.core.Chunking.chunker import Chunker
from tldw_Server_API.app.core.Chunking.llm_context import llm_override_scope


def test_cache_reuses_equivalent_options_without_retaining_provider_material() -> None:
    chunker = Chunker(config=ChunkerConfig(enable_cache=True, cache_size=16))
    prompt = "private-instruction-" * 2000
    base = {"api_key": "synthetic-alpha", "model": "one", "temp": 0.1, "owner": 17, "system_message": prompt}

    def run(config: dict, note: str = "private-option") -> None:
        with llm_override_scope(chunker, llm_config=config):
            assert chunker.chunk_text("alpha beta", method="words", max_size=3, overlap=0, note=note) == ["alpha beta"]

    run(base)
    run(dict(reversed(list(base.items()))))
    for change in (
        {"api_key": "synthetic-bravo"},
        {"model": "two"},
        {"temp": 0.8},
        {"owner": 18},
        {"system_message": prompt + "!"},
    ):
        run({**base, **change})
    run(base, note="private-option-" * 2000)
    run(base)
    stats = chunker.get_cache_stats()
    assert (stats["hits"], stats["misses"]) == (2, 7)
    keys = list(chunker._cache.cache)
    signature = chunker._get_llm_signature(llm_config=base)
    for marker in ("synthetic-alpha", "synthetic-bravo", "private-instruction", "private-option"):
        assert marker not in repr(keys) and marker not in signature
    assert all(re.fullmatch("[0-9a-f]{64}", key) for key in [*keys, signature])


@pytest.mark.parametrize("enabled, minimum, maximum", [(False, 0, 10), (True, 9, 10), (True, 0, 2)])
def test_bypassed_cache_never_serializes_provider_state(enabled: bool, minimum: int, maximum: int) -> None:
    class UnusedContext:
        def __str__(self) -> str:
            pytest.fail("serializing an unused LLM configuration")

    config = ChunkerConfig(enable_cache=enabled, min_text_length_to_cache=minimum, max_text_length_to_cache=maximum)
    chunker = Chunker(config=config, llm_config={"provider_credentials": UnusedContext()})
    assert chunker.chunk_text("hello", method="words") == ["hello"]


def test_opaque_handles_and_uncacheable_contexts_do_not_share_keys() -> None:
    class Handle:
        def __repr__(self) -> str:
            return "<redacted>"

    class CredentialHandle:
        def __init__(
            self,
            *,
            provider: str = "openai",
            api_key: str = "synthetic-alpha",
            trusted_endpoint: str = "https://api.example.test",
            endpoint_provenance: str = "server_config",
            auth_source: str = "byok",
            credential_source: str = "user",
            app_config: dict | None = None,
        ) -> None:
            self.provider = provider
            self.api_key = api_key
            self.trusted_endpoint = trusted_endpoint
            self.endpoint_provenance = endpoint_provenance
            self.auth_source = auth_source
            self.credential_source = credential_source
            self.app_config = app_config

        def __repr__(self) -> str:
            return "ProviderCallCredentials(provider='openai', credentials=[REDACTED])"

    chunker = Chunker()

    # Inspectable credential handles reuse keys for identical content and stay
    # isolated across sequential lifetimes even when CPython reuses object ids.
    key_alpha = chunker._get_llm_signature(llm_config={"provider_credentials": CredentialHandle(api_key="alpha")})
    key_alpha_repeat = chunker._get_llm_signature(
        llm_config={"provider_credentials": CredentialHandle(api_key="alpha")}
    )
    assert key_alpha_repeat == key_alpha
    assert "alpha" not in key_alpha
    assert Chunker()._get_llm_signature(llm_config={"provider_credentials": CredentialHandle(api_key="alpha")}) != key_alpha

    sequential_keys = [
        chunker._get_llm_signature(
            llm_config={"provider_credentials": CredentialHandle(api_key=f"secret-{idx}")}
        )
        for idx in range(6)
    ]
    assert len(set(sequential_keys)) == 6
    assert (
        chunker._get_llm_signature(
            llm_config={"provider_credentials": CredentialHandle(trusted_endpoint="https://alt.example.test")}
        )
        != key_alpha
    )

    # Unknown opaque handles with no inspectable credential attributes fail closed
    # across sequential lifetimes rather than relying on GC-reused id().
    opaque_keys = [
        chunker._get_llm_signature(llm_config={"provider_credentials": Handle()})
        for _ in range(6)
    ]
    assert len(set(opaque_keys)) == 6

    recursive = {}
    recursive["self"] = recursive
    assert chunker._get_llm_signature(llm_config=recursive) != chunker._get_llm_signature(llm_config=recursive)
