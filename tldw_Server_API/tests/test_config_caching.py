"""Cached ``load_and_log_configs`` snapshot (TASK-13513 stage 4).

``load_and_log_configs()`` rebuilds an ~2000-line assembled config dict on
every call, which lands on every chat call and every provider-adapter
fallback. These tests pin the module-level snapshot caching and its
invalidation via ``refresh_config_cache()``.

Mutation audit (2026-10-07, rebinding-aware AST pass over all 3358 app
modules, tracking every name bound from ``load_and_log_configs()`` OR
``ensure_app_config()`` — the loader-forwarding alias): no caller writes
into the shared snapshot. Findings:

- ``Summarization_General_Lib`` line 253 ``effective_app_config.setdefault``
  operates on the ``copy.deepcopy`` made at line 250, never on the loader
  return.
- ``openai_embeddings_adapter.embed`` writes ``app_config["openai_api"]``
  (lines 79/95) only after ``app_config = dict(app_config or {})`` shallow
  copies (lines 78/94); request-carried configs arrive via
  ``bind_provider_call_credentials`` which deepcopies.
- All 27 pass-throughs funnel into six read-only callees, each verified by
  inspection: ``resolve_provider_model``, ``resolve_provider_api_key_from_config``,
  ``_resolve_openai_embeddings_api_key``, ``_resolve_adapter_timeout``,
  StudyPacks ``_config_default_llm_provider`` (typed ``Mapping``), and
  ``ensure_app_config`` itself.
- No inline ``load_and_log_configs()[...] = ...`` or ``.update/.setdefault``
  call-site mutation exists (grep-verified).

``WebSearch_APIs.get_loaded_config`` already returns an ``lru_cache``-backed
shared object, so cross-call sharing is the established pattern. Decision:
return the shared snapshot; no deepcopy. Callers passing an explicit
``environment=`` view (BYOK snapshots) bypass the shared snapshot and always
build fresh, because the snapshot is only valid for the process environment.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tldw_Server_API.app.core import config

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def reset_snapshot_cache() -> Iterator[None]:
    """Keep the module snapshot isolated per test."""
    config.refresh_config_cache()
    yield
    config.refresh_config_cache()


def test_load_and_log_configs_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two default-env calls return the same object with one build."""
    builds: list[int] = []

    def fake_build(*, environment=None):  # noqa: ARG001
        builds.append(1)
        return {"marker": "snapshot"}

    monkeypatch.setattr(config, "_build_and_log_configs", fake_build)

    first = config.load_and_log_configs()
    second = config.load_and_log_configs()

    assert first is second
    assert len(builds) == 1


def test_refresh_config_cache_invalidates(monkeypatch: pytest.MonkeyPatch) -> None:
    """A refresh forces the next call to rebuild the snapshot."""
    builds: list[int] = []

    def fake_build(*, environment=None):  # noqa: ARG001
        builds.append(1)
        return {"build": len(builds)}

    monkeypatch.setattr(config, "_build_and_log_configs", fake_build)

    first = config.load_and_log_configs()
    config.refresh_config_cache()
    second = config.load_and_log_configs()

    assert first is not second
    assert first["build"] == 1
    assert second["build"] == 2
    assert len(builds) == 2


def test_custom_environment_view_bypasses_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    """BYOK-style immutable env views must never be served the shared snapshot."""
    builds: list[object] = []

    def fake_build(*, environment=None):
        builds.append(environment)
        return {"env": dict(environment or {})}

    monkeypatch.setattr(config, "_build_and_log_configs", fake_build)

    shared = config.load_and_log_configs()
    scoped = config.load_and_log_configs(environment={"OPENAI_API_KEY": "scoped-key"})

    assert shared is not scoped
    assert shared == {"env": {}}
    assert scoped == {"env": {"OPENAI_API_KEY": "scoped-key"}}
    assert builds == [None, {"OPENAI_API_KEY": "scoped-key"}]


def test_real_snapshot_shared_across_calls() -> None:
    """End-to-end: the real builder produces one shared, usable snapshot."""
    first = config.load_and_log_configs()
    second = config.load_and_log_configs()

    assert isinstance(first, dict)
    assert first is second


class _MutationDetector(dict):
    """A real dict that fails the test on any top-level mutation attempt.

    A MappingProxyType is not a faithful guard here: hot callers type-check
    sections with isinstance(..., dict), which the proxy fails. This subclass
    stays a dict while making writes observable.
    """

    def _blocked(self, *args, **kwargs):  # noqa: ANN002, ANN003, ARG002
        raise AssertionError("hot caller mutated the shared config snapshot")

    __setitem__ = _blocked
    __delitem__ = _blocked
    update = _blocked
    pop = _blocked
    popitem = _blocked
    setdefault = _blocked
    clear = _blocked


def test_callers_do_not_mutate_shared_snapshot() -> None:
    """Guard: known hot callers only read the snapshot (audit found no mutators).

    Passing a write-trapping dict through the hot read paths (chat
    default-provider resolution and the provider-adapter model fallback)
    proves they never need to write into the shared snapshot. If a caller
    ever does mutate, this test fails and ``load_and_log_configs`` must
    switch to returning ``copy.deepcopy(snapshot)`` per the stage-4 brief.
    """
    from tldw_Server_API.app.core.Chat.chat_target_resolution import config_default_llm_provider
    from tldw_Server_API.app.core.LLM_Calls.adapter_utils import resolve_provider_model

    # NOTE: the provider section key is the mapped name ("openai_api"), not
    # the provider id ("openai") — see adapter_utils._PROVIDER_SECTION_MAP.
    read_only = _MutationDetector(
        {
            "llm_api_settings": {"default_api": "openai"},
            "API": {"default_api": "anthropic"},
            "openai_api": {"model": "gpt-test-model"},
        }
    )

    assert config_default_llm_provider(read_only) == "openai"
    assert resolve_provider_model("openai", read_only) == "gpt-test-model"
    assert read_only == {
        "llm_api_settings": {"default_api": "openai"},
        "API": {"default_api": "anthropic"},
        "openai_api": {"model": "gpt-test-model"},
    }
