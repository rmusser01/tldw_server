"""Profile persistence and validation tests using isolated JSON files."""

import json
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Local_LLM.llamacpp_profile_store import JsonLlamaCppProfileStore
from tldw_Server_API.app.core.Local_LLM.llamacpp_runtime_models import (
    LlamaCppPortPolicy,
    LlamaCppProfile,
    LlamaCppProfileConflictError,
    LlamaCppProfileMode,
    LlamaCppProfileStoreError,
)

pytestmark = pytest.mark.unit


def profile(
    profile_id: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    enabled: bool = True,
    port_policy: LlamaCppPortPolicy = LlamaCppPortPolicy.EXPLICIT,
) -> LlamaCppProfile:
    return LlamaCppProfile(
        profile_id=profile_id,
        name=f"Profile {profile_id}",
        enabled=enabled,
        mode=LlamaCppProfileMode.CHAT,
        model_id=f"gguf:{profile_id}",
        model_path=f"/models/{profile_id}.gguf",
        mmproj_model_id=None,
        host=host,
        port=port,
        port_policy=port_policy,
        server_args={"ctx-size": 4096},
        autostart=False,
        restart_policy={"max_restarts": 1},
        provider_alias=f"llamacpp-{profile_id}",
        tags=["test"],
    )


def test_profile_store_bootstraps_default_profile_from_config(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")

    default_profile = store.ensure_default_profile(
        model_id="gguf:abc",
        model_path="/models/abc.gguf",
        host="127.0.0.1",
        port=8080,
        server_args={"ctx-size": 2048},
    )

    assert default_profile.profile_id == "default"
    assert default_profile.name == "Default llama.cpp server"
    assert default_profile.enabled is True
    assert default_profile.mode == LlamaCppProfileMode.CHAT
    assert default_profile.model_id == "gguf:abc"
    assert default_profile.model_path == "/models/abc.gguf"
    assert default_profile.host == "127.0.0.1"
    assert default_profile.port == 8080
    assert default_profile.port_policy == LlamaCppPortPolicy.EXPLICIT
    assert default_profile.server_args == {"ctx-size": 2048}
    assert store.get("default") == default_profile


def test_profile_store_rejects_duplicate_enabled_explicit_ports(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one", host="127.0.0.1", port=8181, enabled=True))

    with pytest.raises(LlamaCppProfileConflictError, match="host/port"):
        store.upsert(profile("two", host="127.0.0.1", port=8181, enabled=True))


def test_profile_store_allows_disabled_profile_on_duplicate_explicit_port(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one", host="127.0.0.1", port=8181, enabled=True))

    disabled = store.upsert(profile("two", host="127.0.0.1", port=8181, enabled=False))

    assert disabled.profile_id == "two"
    assert {item.profile_id for item in store.list_profiles()} == {"one", "two"}


def test_profile_store_allows_autoselect_profile_on_duplicate_port(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one", host="127.0.0.1", port=8181, enabled=True))

    autoselect = store.upsert(
        profile("two", host="127.0.0.1", port=8181, enabled=True, port_policy=LlamaCppPortPolicy.AUTOSELECT)
    )

    assert autoselect.profile_id == "two"
    assert {item.profile_id for item in store.list_profiles()} == {"one", "two"}


def test_profile_store_round_trips_updates_and_deletes(tmp_path: Path):
    store_path = tmp_path / "profiles.json"
    store = JsonLlamaCppProfileStore(store_path)
    store.upsert(profile("one", port=8181))

    reloaded = JsonLlamaCppProfileStore(store_path)
    assert reloaded.get("one") == profile("one", port=8181)
    assert reloaded.get("missing") is None

    reloaded.upsert(profile("one", port=8282))
    assert JsonLlamaCppProfileStore(store_path).get("one") == profile("one", port=8282)

    assert reloaded.delete("one") is True
    assert reloaded.delete("one") is False
    assert JsonLlamaCppProfileStore(store_path).list_profiles() == []


def test_old_profile_defaults_snapshot_opt_in_and_retention(tmp_path: Path):
    legacy = profile("legacy").model_dump()
    legacy.pop("snapshots_enabled", None)
    legacy.pop("snapshot_retention", None)
    store_path = tmp_path / "profiles.json"
    store_path.write_text(json.dumps({"version": 1, "profiles": [legacy]}), encoding="utf-8")

    loaded = JsonLlamaCppProfileStore(store_path).get("legacy")

    assert loaded is not None
    assert loaded.snapshots_enabled is False
    assert loaded.snapshot_retention == 10


def test_profile_store_round_trips_snapshot_settings_without_implicit_deletion(tmp_path: Path):
    store_path = tmp_path / "profiles.json"
    store = JsonLlamaCppProfileStore(store_path)
    configured = profile("one").model_copy(update={"snapshots_enabled": True, "snapshot_retention": 25})

    store.upsert(configured)
    loaded = JsonLlamaCppProfileStore(store_path).get("one")

    assert loaded == configured


def test_profile_store_rejects_invalid_dict_store_without_overwriting(tmp_path: Path):
    store_path = tmp_path / "profiles.json"
    original_payload = {"unexpected": "preserve me"}
    store_path.write_text(json.dumps(original_payload), encoding="utf-8")
    store = JsonLlamaCppProfileStore(store_path)

    with pytest.raises(LlamaCppProfileStoreError, match="profiles"):
        store.upsert(profile("one"))

    assert json.loads(store_path.read_text(encoding="utf-8")) == original_payload


@pytest.mark.parametrize("wildcard_host", ["0.0.0.0", "::"])
def test_profile_store_rejects_wildcard_host_port_conflicts(tmp_path: Path, wildcard_host: str):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one", host=wildcard_host, port=8181, enabled=True))

    with pytest.raises(LlamaCppProfileConflictError, match="host/port"):
        store.upsert(profile("two", host="127.0.0.1", port=8181, enabled=True))


def test_profile_store_rejects_concrete_host_when_wildcard_port_already_exists(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    store.upsert(profile("one", host="127.0.0.1", port=8181, enabled=True))

    with pytest.raises(LlamaCppProfileConflictError, match="host/port"):
        store.upsert(profile("two", host="0.0.0.0", port=8181, enabled=True))


def test_failed_replace_preserves_legacy_document_and_releases_writer(tmp_path: Path, monkeypatch):
    path = tmp_path / "profiles.json"
    original = json.dumps([profile("one").model_dump(mode="json")])
    path.write_text(original, encoding="utf-8")
    store = JsonLlamaCppProfileStore(path)

    def fail_replace(*args):
        raise OSError("Cannot publish profile store")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(LlamaCppProfileStoreError, match="Cannot publish"):
            store.upsert(profile("two", port=8081))
    assert path.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob("*.tmp"))
    store.upsert(profile("two", port=8081))
    assert store.list_profiles() == [profile("one"), profile("two", port=8081)]


def test_compare_and_replace_cannot_recreate_deleted_profile(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    first = store.upsert(profile("one"))
    other = JsonLlamaCppProfileStore(store.path)
    assert other.delete("one")
    assert not store.replace_if_unchanged(first.model_copy(update={"name": "Updated"}), first)
    assert not store.list_profiles()


def test_compare_and_replace_checks_ports_against_latest_document(tmp_path: Path):
    store = JsonLlamaCppProfileStore(tmp_path / "profiles.json")
    first = store.upsert(profile("one"))
    other = JsonLlamaCppProfileStore(store.path)
    other.upsert(profile("two", port=8182))
    with pytest.raises(LlamaCppProfileConflictError, match="host/port"):
        store.replace_if_unchanged(first.model_copy(update={"port": 8182}), first)
    assert store.get("one") == first
