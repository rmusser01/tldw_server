"""Offline public-manager tests for local Hugging Face installation and ownership."""

import asyncio
import json
import multiprocessing
import os
import threading
import time
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import ModelDownloadError
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Manager import LLMInferenceManager
from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Schemas import HuggingFaceConfig, LLMManagerConfig
from tldw_Server_API.app.core.Local_LLM.huggingface_model_store import installed_model


def manager(root):
    return LLMInferenceManager(
        LLMManagerConfig(huggingface=HuggingFaceConfig(models_dir=root), ollama=None, llamafile=None)
    )


def files_in(directory):
    return {
        path.relative_to(directory).as_posix(): path.read_bytes() for path in directory.rglob("*") if path.is_file()
    }


def local_bundle(directory, source="local/model"):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps({"model_type": "gpt2", "_name_or_path": source}))
    (directory / "tokenizer.json").write_text('{"fictional":"tokenizer"}')
    (directory / "model.safetensors").write_bytes(source.encode())


def fake_provider(mgr, calls, *, entered=None, release=None, problem=None, sharded=False):
    class Tokenizer:
        @classmethod
        def from_pretrained(cls, source, **kwargs):
            if not kwargs.get("local_files_only"):
                calls.append(str(source))
            return cls()

        def save_pretrained(self, directory):
            path = Path(directory) / "tokenizer.json"
            if problem != "missing_tokenizer":
                path.write_text('{"fictional":"tokenizer"}')
            return (str(path),)

    class Model:
        def __init__(self, source):
            self.source = source

        @classmethod
        def from_pretrained(cls, source, **kwargs):
            return cls(str(source))

        def save_pretrained(self, directory):
            directory = Path(directory)
            (directory / "config.json").write_text(json.dumps({"model_type": "gpt2", "_name_or_path": self.source}))
            if entered is not None:
                entered.set()
                if not release.wait(15):
                    raise RuntimeError("Fixture publisher was not released")
            if problem == "interrupted":
                raise OSError("Fixture model save interrupted")
            if sharded:
                parts = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
                (directory / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"a": parts[0], "b": parts[1]}})
                )
                for part in parts[:1] if problem == "missing_shard" else parts:
                    (directory / part).write_bytes(self.source.encode())
            elif problem != "missing_weights":
                (directory / "model.safetensors").write_bytes(self.source.encode())

    mgr.huggingface._ensure_hf_dependencies = lambda: (None, Model, Tokenizer, None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("preexisting", [False, True])
async def test_failed_save_never_removes_unrelated_bytes_or_publishes_a_partial_model(tmp_path, preexisting):
    manager_ = manager(tmp_path)
    prior = tmp_path / "prior"
    local_bundle(prior)
    before = files_in(prior)
    target = tmp_path / "chosen"
    if preexisting:
        target.mkdir()
        (target / "notes.txt").write_bytes(b"Retain this local file.")
    fake_provider(manager_, [], problem="interrupted")
    with pytest.raises(ModelDownloadError):
        await manager_.download_model("huggingface", "harbor/demo", save_directory=str(target))
    assert files_in(prior) == before  # nosec B101
    if preexisting:
        assert files_in(target) == {"notes.txt": b"Retain this local file."}  # nosec B101
    else:
        assert not target.exists()  # nosec B101
    directories = {p for p in tmp_path.iterdir() if p.is_dir()}
    assert directories == ({prior, target} if preexisting else {prior})  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["missing_weights", "missing_tokenizer", "missing_shard"])
async def test_publisher_verifies_real_required_files_before_releasing_destination(tmp_path, problem):
    mgr = manager(tmp_path)
    fake_provider(mgr, [], problem=problem, sharded=problem == "missing_shard")
    with pytest.raises(ModelDownloadError):
        await mgr.download_model("huggingface", "harbor/demo", save_directory="model")
    assert not (tmp_path / "model").exists()  # nosec B101
    assert await mgr.list_local_models("huggingface") == []  # nosec B101


@pytest.mark.asyncio
async def test_full_source_identity_and_cache_hits_survive_a_new_manager(tmp_path):
    first = manager(tmp_path)
    calls = []
    fake_provider(first, calls, sharded=True)
    alpha = Path(await first.download_model("huggingface", "harbor/demo"))
    beta = Path(await first.download_model("huggingface", "prairie/demo"))
    assert alpha != beta  # nosec B101
    assert (alpha / "model-00002-of-00002.safetensors").read_text() == "harbor/demo"  # nosec B101
    assert (beta / "model-00001-of-00002.safetensors").read_text() == "prairie/demo"  # nosec B101
    again = manager(tmp_path)
    fake_provider(again, calls)
    assert Path(await again.download_model("huggingface", "harbor/demo")) == alpha  # nosec B101
    assert calls == ["harbor/demo", "prairie/demo"]  # nosec B101
    assert await again.huggingface.is_model_available("harbor/demo")  # nosec B101
    assert again.huggingface._resolve_model_dir("prairie/demo") == beta.resolve()  # nosec B101
    assert sorted(await again.list_local_models("huggingface")) == ["harbor/demo", "prairie/demo"]  # nosec B101
    (beta / "model-00001-of-00002.safetensors").unlink()
    assert not await again.huggingface.is_model_available("prairie/demo")  # nosec B101
    with pytest.raises(ModelDownloadError):
        await again.download_model("huggingface", "prairie/demo")


@pytest.mark.asyncio
async def test_legacy_local_paths_remain_readable_without_acquiring_a_false_remote_identity(tmp_path):
    mgr = manager(tmp_path)
    legacy = tmp_path / "demo"
    local_bundle(legacy, source="harbor/demo")
    marked = tmp_path / "partial"
    marked.mkdir()
    (marked / "config.json").write_text("{}")
    calls = []
    fake_provider(mgr, calls)
    assert not await mgr.huggingface.is_model_available("partial")  # nosec B101
    assert await mgr.list_local_models("huggingface") == ["demo"]  # nosec B101
    assert await mgr.huggingface.is_model_available(str(legacy))  # nosec B101
    assert mgr.huggingface._resolve_model_dir("demo") == legacy  # nosec B101
    before = files_in(legacy)
    with pytest.raises(ModelDownloadError):
        await mgr.download_model("huggingface", "prairie/demo", save_directory="demo")
    assert files_in(legacy) == before  # nosec B101
    fresh = Path(await mgr.download_model("huggingface", "prairie/demo"))
    assert fresh != legacy  # nosec B101
    assert (fresh / "model.safetensors").read_text() == "prairie/demo"  # nosec B101


@pytest.mark.asyncio
async def test_verified_explicit_install_preserves_extra_content_and_rejects_other_sources(tmp_path):
    mgr = manager(tmp_path)
    calls = []
    fake_provider(mgr, calls)
    explicit = tmp_path / "chosen"
    explicit.mkdir()
    assert Path(await mgr.download_model("huggingface", "harbor/demo", save_directory="chosen")) == explicit  # nosec B101
    (explicit / "operator.txt").write_text("keep")
    original = files_in(explicit)
    assert Path(await mgr.download_model("huggingface", "harbor/demo", save_directory=str(explicit))) == explicit  # nosec B101
    with pytest.raises(ModelDownloadError):
        await mgr.download_model("huggingface", "prairie/demo", save_directory=str(explicit))
    assert files_in(explicit) == original  # nosec B101
    assert calls == ["harbor/demo"]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_in_progress_and_cancelled_downloads_are_private(tmp_path, cancel):
    mgr = manager(tmp_path)
    entered, release = threading.Event(), threading.Event()
    fake_provider(mgr, [], entered=entered, release=release)
    task = asyncio.create_task(mgr.download_model("huggingface", "harbor/demo", save_directory="chosen"))
    try:
        assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
        assert not (tmp_path / "chosen").exists()  # nosec B101
        assert await mgr.list_local_models("huggingface") == []  # nosec B101
        assert not await mgr.huggingface.is_model_available("chosen")  # nosec B101
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
    if cancel:
        assert task.cancelled()  # nosec B101
        assert not (tmp_path / "chosen").exists()  # nosec B101
        assert not any(p.is_dir() for p in tmp_path.iterdir())  # nosec B101
    else:
        assert Path(task.result()) == tmp_path / "chosen"  # nosec B101


def _publish_in_process(root, label, ready, release, connection, contended=None):
    """Each spawned interpreter owns its own manager and controlled provider."""
    if contended is not None:
        from tldw_Server_API.app.core.Infrastructure import distributed_lock

        acquire = distributed_lock._acquire_platform_file_lock

        def observe_native_contention(fd):
            try:
                return acquire(fd)
            except OSError:
                contended.set()
                raise

        distributed_lock._acquire_platform_file_lock = observe_native_contention
    mgr = manager(root)
    calls = []
    fake_provider(mgr, calls, entered=ready, release=release)
    try:
        output = asyncio.run(mgr.download_model("huggingface", label, save_directory="chosen"))
        connection.send(("ok", Path(output, "model.safetensors").read_text(), calls))
    except ModelDownloadError:
        connection.send(("conflict", None, calls))
    finally:
        connection.close()


@pytest.mark.parametrize("second_source", ["harbor/demo", "prairie/demo"])
def test_distinct_process_publishers_share_only_a_verified_winner(tmp_path, second_source):
    ctx = multiprocessing.get_context("spawn")
    entered, release, contended = ctx.Event(), ctx.Event(), ctx.Event()
    one, first_result = ctx.Pipe(duplex=False)
    two, second_result = ctx.Pipe(duplex=False)
    first = ctx.Process(target=_publish_in_process, args=(tmp_path, "harbor/demo", entered, release, first_result))
    second = ctx.Process(
        target=_publish_in_process, args=(tmp_path, second_source, None, None, second_result, contended)
    )
    try:
        first.start()
        assert entered.wait(10)  # nosec B101
        second.start()
        assert contended.wait(10)  # nosec B101
        release.set()
        first.join(20)
        second.join(20)
        assert (first.exitcode, second.exitcode) == (0, 0)  # nosec B101
        assert one.poll() and two.poll()  # nosec B101
        result_1 = one.recv()
        result_2 = two.recv()
        assert result_1 == ("ok", "harbor/demo", ["harbor/demo"])  # nosec B101
        assert result_2 == (("ok", "harbor/demo", []) if second_source == "harbor/demo" else ("conflict", None, []))  # nosec B101
        assert (tmp_path / "chosen" / "model.safetensors").read_text() == "harbor/demo"  # nosec B101
    finally:
        release.set()
        for proc in (first, second):
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        for connection in (one, two, first_result, second_result):
            connection.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("contents", ["notes", "complete"])
async def test_a_user_publish_during_staging_survives_both_a_failed_and_a_completed_save(tmp_path, contents):
    for problem in ("interrupted", None):
        root = tmp_path / (problem or "completed")
        root.mkdir()
        mgr = manager(root)
        busy, resume = threading.Event(), threading.Event()
        fake_provider(mgr, [], entered=busy, release=resume, problem=problem)
        pending = asyncio.create_task(mgr.download_model("huggingface", "harbor/demo", save_directory="chosen"))
        target = root / "chosen"
        try:
            assert await asyncio.to_thread(busy.wait, 5)  # nosec B101
            target.mkdir(exist_ok=True)
            if contents == "complete":
                local_bundle(target, "unrelated/source")
            (target / "notes.txt").write_text("user content")
            before = files_in(target)
        finally:
            resume.set()
        with pytest.raises(ModelDownloadError):
            await pending
        assert files_in(target) == before  # nosec B101


@pytest.mark.asyncio
async def test_failed_publisher_releases_waiting_manager_without_touching_its_model(tmp_path):
    first, second = manager(tmp_path), manager(tmp_path)
    entered, release = threading.Event(), threading.Event()
    calls = []
    fake_provider(first, [], entered=entered, release=release, problem="interrupted")
    fake_provider(second, calls)
    pending = asyncio.create_task(first.download_model("huggingface", "harbor/demo", save_directory="chosen"))
    try:
        assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
        winner = asyncio.create_task(second.download_model("huggingface", "prairie/demo", save_directory="chosen"))
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(ModelDownloadError):
        await pending
    target = Path(await winner)
    assert (target / "model.safetensors").read_text() == "prairie/demo"  # nosec B101
    assert calls == ["prairie/demo"]  # nosec B101


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["config_array", "index_points_to_config", "unreadable_index"])
async def test_malformed_local_bundle_does_not_hide_a_valid_neighbor(tmp_path, invalid):
    mgr = manager(tmp_path)
    good, broken = tmp_path / "good", tmp_path / "broken"
    local_bundle(good)
    local_bundle(broken)
    if invalid == "config_array":
        (broken / "config.json").write_text("[]")
    else:
        (broken / "model.safetensors").unlink()
        (broken / "model.safetensors.index.json").write_text(
            '{"weight_map":{"layer":"config.json"}}' if invalid == "index_points_to_config" else "not JSON"
        )
    assert await mgr.list_local_models("huggingface") == ["good"]  # nosec B101
    assert not await mgr.huggingface.is_model_available("broken")  # nosec B101


@pytest.mark.asyncio
async def test_real_transformers_round_trip_of_a_tiny_generated_local_model(tmp_path, monkeypatch):
    """The provider doubles route a fictitious repository to a locally constructed model."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf-cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    provider = tmp_path / "offline-provider"
    unknown_symbol = "[UNK]"
    vocab = tokenizers.Tokenizer(
        tokenizers.models.WordLevel({"[UNK]": 0, "harbor": 1, "dock": 2}, unk_token=unknown_symbol)
    )
    native_tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=vocab, unk_token=unknown_symbol)
    native_tokenizer.save_pretrained(provider)
    config = transformers.GPT2Config(
        vocab_size=3, n_layer=1, n_head=1, n_embd=4, n_positions=16, pad_token_id=0, eos_token_id=0, bos_token_id=0
    )
    transformers.GPT2LMHeadModel(config).save_pretrained(provider)

    class LocalTokenizer:
        @classmethod
        def from_pretrained(cls, value, **kwargs):
            return transformers.AutoTokenizer.from_pretrained(
                provider if value == "fiction/harbor" else value, local_files_only=True
            )

    class LocalModel:
        @classmethod
        def from_pretrained(cls, value, **kwargs):
            return transformers.AutoModelForCausalLM.from_pretrained(
                provider if value == "fiction/harbor" else value, local_files_only=True, **kwargs
            )

    mgr = manager(tmp_path / "installed")
    mgr.huggingface.config.default_device_map = "cpu"
    mgr.huggingface.config.default_torch_dtype = "torch.float32"
    monkeypatch.setattr(
        mgr.huggingface, "_ensure_hf_dependencies", lambda: (torch, LocalModel, LocalTokenizer, None, None)
    )
    saved = Path(await mgr.download_model("huggingface", "fiction/harbor"))
    assert (saved / "model.safetensors").stat().st_size > 0  # nosec B101
    assert await mgr.list_local_models("huggingface") == ["fiction/harbor"]  # nosec B101
    reply = await mgr.run_inference("huggingface", "fiction/harbor", "harbor", max_new_tokens=1, temperature=0)
    assert reply["done"] and reply["model"] == "fiction/harbor" and isinstance(reply["response"], str)  # nosec B101


@pytest.mark.asyncio
async def test_full_identifier_resolves_even_if_an_unrelated_working_directory_has_the_same_name(tmp_path, monkeypatch):
    model_root, working = tmp_path / "models", tmp_path / "working"
    (working / "harbor" / "demo").mkdir(parents=True)
    monkeypatch.chdir(working)
    mgr = manager(model_root)
    fake_provider(mgr, [])
    saved = Path(await mgr.download_model("huggingface", "harbor/demo"))
    assert mgr.huggingface._resolve_model_dir("harbor/demo") == saved  # nosec B101


@pytest.mark.asyncio
async def test_missing_dependencies_keep_the_existing_error_type_and_destination(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Local_LLM.LLM_Inference_Exceptions import InferenceError

    mgr = manager(tmp_path)

    def unavailable():
        raise InferenceError("optional runtime unavailable")

    monkeypatch.setattr(mgr.huggingface, "_ensure_hf_dependencies", unavailable)
    with pytest.raises(InferenceError, match="optional runtime unavailable"):
        await mgr.download_model("huggingface", "harbor/demo", save_directory="chosen")
    assert not (tmp_path / "chosen").exists()  # nosec B101


@pytest.mark.asyncio
async def test_listing_disambiguates_a_bare_remote_source_and_its_legacy_namesake(tmp_path):
    legacy = tmp_path / "demo"
    local_bundle(legacy, "legacy/local")
    mgr = manager(tmp_path)
    fake_provider(mgr, [])
    installed = Path(await mgr.download_model("huggingface", "demo"))
    assert set(await mgr.list_local_models("huggingface")) == {"demo", str(legacy)}  # nosec B101
    assert mgr.huggingface._resolve_model_dir("demo") == installed  # nosec B101
    assert mgr.huggingface._resolve_model_dir(str(legacy)) == legacy  # nosec B101


@pytest.mark.asyncio
async def test_existing_nonstandard_local_tokenizer_is_checked_offline(tmp_path):
    root = tmp_path / "custom"
    local_bundle(root)
    (root / "tokenizer.json").unlink()
    (root / "tokenizer_config.json").write_text('{"tokenizer_class":"FixtureTokenizer"}')
    (root / "dictionary.asset").write_text("custom vocabulary")
    attempts = []

    class NativeTokenizer:
        @classmethod
        def from_pretrained(cls, directory, *, local_files_only):
            attempts.append((directory, local_files_only))
            if not (directory / "dictionary.asset").exists():
                raise OSError("missing fixture vocabulary")
            return cls()

    mgr = manager(tmp_path)
    mgr.huggingface._ensure_hf_dependencies = lambda: (None, None, NativeTokenizer, None, None)
    assert await mgr.huggingface.is_model_available("custom")  # nosec B101
    (root / "dictionary.asset").unlink()
    assert not await mgr.huggingface.is_model_available("custom")  # nosec B101
    assert attempts == [(root, True), (root, True)]  # nosec B101


@pytest.mark.asyncio
async def test_verified_repeat_can_read_without_creating_or_reacquiring_a_lock(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock

    mgr = manager(tmp_path)
    fake_provider(mgr, [])
    installed = await mgr.download_model("huggingface", "harbor/demo")

    def unexpected_lock(*args):
        pytest.fail("A verified cached read attempted to acquire a write lock")

    monkeypatch.setattr(FileLock, "acquire", unexpected_lock)
    assert await mgr.download_model("huggingface", "harbor/demo") == installed  # nosec B101


@pytest.mark.asyncio
async def test_explicit_nested_destination_cannot_alias_another_repository(tmp_path):
    mgr = manager(tmp_path)
    fake_provider(mgr, [])
    saved = Path(await mgr.download_model("huggingface", "harbor/demo", save_directory="prairie/demo"))
    assert await mgr.huggingface.is_model_available(str(saved))  # nosec B101
    assert mgr.huggingface._resolve_model_dir("./prairie/demo") == saved  # nosec B101
    assert not await mgr.huggingface.is_model_available("prairie/demo")  # nosec B101
    prairie = Path(await mgr.download_model("huggingface", "prairie/demo"))
    assert mgr.huggingface._resolve_model_dir("prairie/demo") == prairie  # nosec B101
    assert (saved / "model.safetensors").read_text() == "harbor/demo"  # nosec B101


@pytest.mark.asyncio
async def test_concurrent_publication_into_empty_destination_is_rechecked_under_lock(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Local_LLM import huggingface_model_store as store

    destination = tmp_path / "chosen"
    destination.mkdir()
    mgr = manager(tmp_path)
    calls = []
    fake_provider(mgr, calls)
    inspected, resume = threading.Event(), threading.Event()
    installed = store.installed_model

    def inspect_before_publication(directory, *args):
        readiness = installed(directory, *args)
        if directory == destination and not inspected.is_set():
            inspected.set()
            if not resume.wait(10):
                raise RuntimeError("Fixture installation did not finish")
        return readiness

    monkeypatch.setattr(store, "installed_model", inspect_before_publication)
    first = asyncio.create_task(mgr.download_model("huggingface", "harbor/demo", save_directory="chosen"))
    try:
        assert await asyncio.to_thread(inspected.wait, 5)  # nosec B101
        assert await mgr.download_model("huggingface", "harbor/demo", save_directory="chosen") == str(destination)  # nosec B101
    finally:
        resume.set()
    assert await first == str(destination)  # nosec B101
    assert calls == ["harbor/demo"]  # nosec B101


@pytest.mark.asyncio
async def test_unnormalized_save_directory_rejects_models_root_without_creating_stray_dirs(tmp_path):
    mgr = manager(tmp_path)
    calls = []
    fake_provider(mgr, calls)
    with pytest.raises(ModelDownloadError, match="allowed directories"):
        await mgr.download_model("huggingface", "harbor/demo", save_directory="foo/..")
    assert calls == []  # nosec B101
    assert not (tmp_path / "foo").exists()  # nosec B101
    assert list(tmp_path.iterdir()) == []  # nosec B101


@pytest.mark.asyncio
async def test_unnormalized_nested_save_directory_canonicalizes_destination_and_lock_scope(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Infrastructure import distributed_lock

    first, second = manager(tmp_path), manager(tmp_path)
    entered, release, contended = threading.Event(), threading.Event(), threading.Event()
    first_calls, second_calls = [], []
    fake_provider(first, first_calls, entered=entered, release=release)
    fake_provider(second, second_calls)

    original_acquire = distributed_lock._acquire_platform_file_lock

    def observe_contention(fd):
        try:
            return original_acquire(fd)
        except OSError:
            contended.set()
            raise

    monkeypatch.setattr(distributed_lock, "_acquire_platform_file_lock", observe_contention)

    pending_first = asyncio.create_task(
        first.download_model("huggingface", "harbor/demo", save_directory="target/sub/..")
    )
    pending_second = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
        assert not (tmp_path / "target" / "sub").exists()  # nosec B101
        pending_second = asyncio.create_task(
            second.download_model("huggingface", "harbor/demo", save_directory="target")
        )
        assert await asyncio.to_thread(contended.wait, 5)  # nosec B101
    finally:
        release.set()
    saved_first = Path(await pending_first)
    saved_second = Path(await pending_second)
    expected = (tmp_path / "target").resolve()
    assert saved_first == expected  # nosec B101
    assert saved_second == expected  # nosec B101
    assert not (tmp_path / "target" / "sub").exists()  # nosec B101
    assert first_calls == ["harbor/demo"]  # nosec B101
    assert second_calls == []  # nosec B101
    assert (expected / "model.safetensors").read_text() == "harbor/demo"  # nosec B101


@pytest.mark.asyncio
async def test_symlink_save_directory_preserves_symlink_for_allowlist_and_ownership_checks(tmp_path):
    models_dir = tmp_path / "models"
    outside_dir = tmp_path / "outside"
    models_dir.mkdir()
    outside_dir.mkdir()
    real_target = models_dir / "real_target"
    real_target.mkdir()
    (real_target / "notes.txt").write_text("keep")

    outside_link = models_dir / "outside_link"
    outside_link.symlink_to(outside_dir)
    inside_link = models_dir / "inside_link"
    inside_link.symlink_to(real_target)

    mgr = manager(models_dir)
    calls = []
    fake_provider(mgr, calls)

    with pytest.raises(ModelDownloadError, match="allowed directories"):
        await mgr.download_model("huggingface", "harbor/demo", save_directory="outside_link")
    with pytest.raises(ModelDownloadError, match="occupied"):
        await mgr.download_model("huggingface", "harbor/demo", save_directory="inside_link")
    assert calls == []  # nosec B101
    assert files_in(real_target) == {"notes.txt": b"keep"}  # nosec B101


@pytest.mark.asyncio
async def test_cancelling_a_download_waiting_on_file_lock_aborts_promptly(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Infrastructure import distributed_lock

    first, second = manager(tmp_path), manager(tmp_path)
    entered, release, contended = threading.Event(), threading.Event(), threading.Event()
    first_calls, second_calls = [], []
    fake_provider(first, first_calls, entered=entered, release=release)
    fake_provider(second, second_calls)

    original_acquire = distributed_lock._acquire_platform_file_lock

    def observe_contention(fd):
        try:
            return original_acquire(fd)
        except OSError:
            contended.set()
            raise

    monkeypatch.setattr(distributed_lock, "_acquire_platform_file_lock", observe_contention)

    holder = asyncio.create_task(first.download_model("huggingface", "harbor/demo", save_directory="chosen"))
    waiter = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)  # nosec B101
        waiter = asyncio.create_task(second.download_model("huggingface", "prairie/demo", save_directory="chosen"))
        assert await asyncio.to_thread(contended.wait, 5)  # nosec B101

        started = time.monotonic()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(waiter, timeout=2.0)
        assert time.monotonic() - started < 2.0  # nosec B101
        assert not holder.done()  # nosec B101
        assert second_calls == []  # nosec B101
    finally:
        release.set()
        if waiter is not None:
            await asyncio.gather(waiter, return_exceptions=True)

    saved = Path(await holder)
    assert saved == (tmp_path / "chosen").resolve()  # nosec B101
    assert (saved / "model.safetensors").read_text() == "harbor/demo"  # nosec B101
    assert first_calls == ["harbor/demo"]  # nosec B101


def test_precancelled_publish_skips_mkdir_and_releases_lock_if_cancelled_on_acquire(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Infrastructure.distributed_lock import FileLock
    from tldw_Server_API.app.core.Local_LLM.huggingface_model_store import _acquire_publish_lock, publish_model

    cancelled = threading.Event()
    cancelled.set()
    nested_destination = tmp_path / "nested" / "chosen"
    publish_model("harbor/demo", nested_destination, cancelled, lambda: pytest.fail("provider must not load"))
    assert not (tmp_path / "nested").exists()  # nosec B101
    assert list(tmp_path.iterdir()) == []  # nosec B101

    race_cancel = threading.Event()
    lock_path = tmp_path / ".tldw-hf-race.lock"
    original_acquire = FileLock.acquire

    def acquire_then_cancel(self):
        acquired = original_acquire(self)
        race_cancel.set()
        return acquired

    monkeypatch.setattr(FileLock, "acquire", acquire_then_cancel)
    with _acquire_publish_lock(lock_path, race_cancel) as acquired:
        assert acquired is False  # nosec B101
    monkeypatch.setattr(FileLock, "acquire", original_acquire)

    probe = FileLock(lock_path, timeout=0)
    assert probe.acquire() is True  # nosec B101
    probe.release()


@pytest.mark.skipif(os.name == "nt", reason="the backslash is a separator there, so the shard cannot be created")
@pytest.mark.parametrize("shard", ["\\part.safetensors", "C:part.safetensors", "..\\part.safetensors"])
def test_shard_names_that_windows_would_resolve_elsewhere_are_not_installed_files(tmp_path, shard):
    """The files exist here under these literal names, so only the name check can refuse them."""
    directory = tmp_path / "bundle"
    local_bundle(directory)
    assert installed_model(directory) == (True, None)  # nosec B101
    (directory / "model.safetensors").rename(directory / shard)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"layer": shard}}))
    assert installed_model(directory) == (False, None)  # nosec B101
