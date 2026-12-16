"""Publication through the Kokoro setup entry points, using a local Hub cache."""

import json
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Setup import install_manager as installer


@pytest.fixture
def hub(tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    voices = cache / "voices"
    voices.mkdir(parents=True)
    (cache / "model.onnx").write_bytes(b"new model")
    (voices / "one.bin").write_bytes(b"voice one")
    (voices / "two.bin").write_bytes(b"voice two")
    calls = []

    def download_file(**options):
        calls.append(options)
        return str(cache / "model.onnx")

    def download_tree(**options):
        calls.append(options)
        return str(cache)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            hf_hub_download=download_file,
            snapshot_download=download_tree,
        ),
    )
    monkeypatch.setenv("TLDW_SETUP_SKIP_DOWNLOADS", "0")
    monkeypatch.setenv("HF_DEFAULT_REVISION", "pinned")
    for flag in ("TLDW_SETUP_FORCE_DOWNLOADS", "TLDW_SETUP_FORCE", "TLDW_FORCE"):
        monkeypatch.delenv(flag, raising=False)
    return cache, calls


def fetch(kind, path):
    if kind == "file":
        installer._download_hf_file("org/repo", "model.onnx", path)
    else:
        installer._download_hf_dir("org/repo", "voices", path)


@pytest.mark.parametrize("kind", ["file", "tree"])
@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_copy_keeps_prior_asset_and_allows_retry(tmp_path, hub, monkeypatch, kind, existing):
    path = tmp_path / "installed"
    if existing:
        if kind == "file":
            path.write_bytes(b"operator model")
        else:
            path.mkdir()
            (path / "old.bin").write_bytes(b"operator voice")
        monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")

    def interrupted(source, dest, *args, **kwargs):
        if kind == "file":
            Path(dest).write_bytes(b"half")
        else:
            Path(dest).mkdir(exist_ok=True)
            (Path(dest) / "one.bin").write_bytes(b"half")
        raise OSError("copy interrupted")

    with monkeypatch.context() as failing:
        failing.setattr(installer.shutil, "copy2" if kind == "file" else "copytree", interrupted)
        with pytest.raises(OSError, match="copy interrupted"):
            fetch(kind, path)
    if existing:
        if kind == "file":
            assert path.read_bytes() == b"operator model"
        else:
            assert {x.name for x in path.iterdir()} == {"old.bin"}
    else:
        assert not path.exists()

    fetch(kind, path)
    if kind == "file":
        assert path.read_bytes() == b"new model"
    else:
        assert {p.name for p in path.glob("*.bin")} == {"one.bin", "two.bin"}
    assert not any(p.name.endswith(".stage") for p in tmp_path.iterdir())


def test_recorded_inventory_repairs_missing_or_truncated_managed_voices(tmp_path, hub, monkeypatch):
    cache, calls = hub
    dest = tmp_path / "voices"
    fetch("tree", dest)
    (dest / "one.bin").unlink()
    (dest / "two.bin").write_bytes(b"x")
    fetch("tree", dest)
    fetch("tree", dest)
    assert len(calls) == 2
    assert all(c["revision"] == "pinned" for c in calls)
    for name in ("one.bin", "two.bin"):
        assert (dest / name).read_bytes() == (cache / "voices" / name).read_bytes()


@pytest.mark.parametrize("kind", ["file", "tree"])
def test_concurrent_normal_installs_download_once(tmp_path, hub, monkeypatch, kind):
    cache, calls = hub
    dest = tmp_path / "new" / "asset"
    module = sys.modules["huggingface_hub"]
    api = "hf_hub_download" if kind == "file" else "snapshot_download"
    original = getattr(module, api)
    entered, release, contender = threading.Event(), threading.Event(), threading.Event()

    def paused(**kw):
        result = original(**kw)
        entered.set()
        assert release.wait(10)
        return result

    monkeypatch.setattr(module, api, paused)

    def compete():
        contender.set()
        fetch(kind, dest)

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(fetch, kind, dest)
        assert entered.wait(10)
        b = pool.submit(compete)
        try:
            assert contender.wait(10)
        finally:
            release.set()
        a.result(10)
        b.result(10)
    assert len(calls) == 1
    assert (dest if kind == "file" else dest / "two.bin").read_bytes() in (b"new model", b"voice two")


def test_repair_keeps_independent_operator_voices(tmp_path, hub):
    dest = tmp_path / "voices"
    fetch("tree", dest)
    (dest / "extra.txt").write_text("my voice notes")
    (dest / "groups").mkdir()
    (dest / "groups" / "custom.bin").write_bytes(b"custom")
    (dest / "one.bin").unlink()
    fetch("tree", dest)
    assert (dest / "one.bin").read_bytes() == b"voice one"
    assert (dest / "extra.txt").read_text() == "my voice notes"
    assert (dest / "groups" / "custom.bin").read_bytes() == b"custom"


def test_managed_truncation_repairs_but_independent_file_replacement_is_preserved(tmp_path, hub):
    _cache, calls = hub
    dest = tmp_path / "model.onnx"
    fetch("file", dest)
    dest.write_bytes(b"x")
    fetch("file", dest)
    assert dest.read_bytes() == b"new model"
    replacement = tmp_path / "quantized"
    replacement.write_bytes(b"operator model")
    replacement.replace(dest)
    fetch("file", dest)
    assert dest.read_bytes() == b"operator model"
    assert len(calls) == 2


def test_setup_installer_does_not_publish_empty_voices_before_a_failed_download(tmp_path, hub, monkeypatch):
    dest = tmp_path / "voices"
    monkeypatch.setattr(
        installer,
        "_load_config",
        lambda: {
            "TTS-Settings": {
                "kokoro_model_path": str(tmp_path / "onnx" / "model.onnx"),
                "kokoro_voices_json": str(dest),
            }
        },
    )

    def offline(**kwargs):
        raise RuntimeError("network connection unavailable")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", offline)
    with pytest.raises(installer.DownloadBlockedError):
        installer._install_kokoro(["voices"])
    assert not dest.exists()


def test_existing_empty_directory_uses_regular_publication(tmp_path, hub, monkeypatch):
    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    dest = tmp_path / "voices"
    dest.mkdir()
    monkeypatch.setattr(publication, "_exchange", lambda *_: pytest.fail("empty directories need no exchange"))
    fetch("tree", dest)
    assert (dest / "two.bin").read_bytes() == b"voice two"


def test_native_exchange_error_keeps_prior_inventory_and_live_tree(tmp_path, hub, monkeypatch):
    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    cache, calls = hub
    dest = tmp_path / "voices"
    fetch("tree", dest)
    (cache / "voices" / "one.bin").write_bytes(b"replacement")

    def unavailable(*_):
        raise OSError("filesystem cannot exchange directories")

    with monkeypatch.context() as failed:
        failed.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")
        failed.setattr(publication, "_exchange", unavailable)
        with pytest.raises(OSError, match="cannot exchange"):
            fetch("tree", dest)
    assert not list(tmp_path.rglob("*.previous"))
    assert (dest / "one.bin").read_bytes() == b"voice one"
    fetch("tree", dest)
    assert len(calls) == 2


def test_incomplete_staged_source_is_never_published(tmp_path, hub, monkeypatch):
    dest = tmp_path / "voices"
    original = installer.shutil.copytree

    def incomplete(source, staged, *args, **kwargs):
        result = original(source, staged, *args, **kwargs)
        (Path(staged) / "two.bin").unlink()
        return result

    with monkeypatch.context() as bad:
        bad.setattr(installer.shutil, "copytree", incomplete)
        with pytest.raises(ValueError, match="inventory"):
            fetch("tree", dest)
    assert not dest.exists()
    fetch("tree", dest)
    assert (dest / "two.bin").read_bytes() == b"voice two"


def _publisher_process(cache, dest, log, label, entered, release, *, fail=False, force=False):
    from tldw_Server_API.app.core.Setup.model_asset_publication import publish_setup_asset

    def get_source(work):
        with log.open("a", encoding="utf-8") as handle:
            handle.write(label + "\n")
        (work / "download-fragment").write_bytes(b"partial")
        entered.set()
        if not release.wait(25):
            raise TimeoutError("test publisher was never released")
        if fail:
            os._exit(19)
        return cache / "voices"

    publish_setup_asset(
        dest, "tree", repo_id="org/repo", name="voices", revision="pinned", force=force, download=get_source
    )


@pytest.mark.parametrize("crash", [False, True])
def test_native_process_lock_and_orphan_recovery(tmp_path, hub, crash):
    cache, _calls = hub
    dest = tmp_path / "voices"
    log = tmp_path / "calls"
    if crash:
        fetch("tree", dest)
    ctx = multiprocessing.get_context("spawn")
    first_entered, second_entered, release = ctx.Event(), ctx.Event(), ctx.Event()
    first = ctx.Process(
        target=_publisher_process,
        args=(cache, dest, log, "first", first_entered, release),
        kwargs={"fail": crash, "force": crash},
    )
    second = ctx.Process(target=_publisher_process, args=(cache, dest, log, "second", second_entered, release))
    first.start()
    try:
        assert first_entered.wait(25)
        second.start()
        assert not second_entered.wait(0.2)
        release.set()
        first.join(25)
        second.join(25)
        assert (first.exitcode, second.exitcode) == (19 if crash else 0, 0)
    finally:
        release.set()
        for child in (first, second):
            if child.is_alive():
                child.terminate()
                child.join(10)
    assert log.read_text().splitlines() == ["first"]
    assert (dest / "two.bin").read_bytes() == b"voice two"
    assert not list(tmp_path.rglob("*.stage"))


@pytest.mark.skipif(os.listdir not in os.supports_fd, reason="Directory handles require POSIX listdir")
def test_open_directory_survives_refresh_and_only_one_previous_tree_is_retained(tmp_path, hub, monkeypatch):
    """A reader may open the directory before the swap and enumerate it after cleanup."""
    cache, _calls = hub
    dest = tmp_path / "voices"
    fetch("tree", dest)
    state = tmp_path / ".tldw-setup-assets" / "voices"
    unrelated = state / "user.previous"
    unrelated.mkdir()
    (unrelated / "keep").touch()
    (tmp_path / "marker").write_bytes(b"tldw-setup-previous-v1")
    (unrelated / "setup-owner").symlink_to(tmp_path / "marker")
    monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")
    for before, after in [("one.bin", "three.bin"), ("three.bin", "four.bin")]:
        (cache / "voices" / before).rename(cache / "voices" / after)
        fd = os.open(dest, os.O_RDONLY)
        try:
            fetch("tree", dest)
            assert set(os.listdir(fd)) == {before, "two.bin"}
        finally:
            os.close(fd)
        assert set(os.listdir(dest)) == {after, "two.bin"}
        assert (unrelated / "keep").is_file()
        assert len(list(state.rglob("two.bin"))) == 1
        assert not list(state.glob("*.stage"))


def test_readers_always_see_an_entire_generation_during_native_directory_swap(tmp_path, hub, monkeypatch):
    cache, _calls = hub
    dest = tmp_path / "voices"
    fetch("tree", dest)
    (cache / "voices" / "one.bin").rename(cache / "voices" / "three.bin")
    (cache / "voices" / "two.bin").rename(cache / "voices" / "four.bin")
    old, new = frozenset(["one.bin", "two.bin"]), frozenset(["three.bin", "four.bin"])
    started, stop = threading.Event(), threading.Event()

    def observe():
        seen = set()
        while not stop.is_set():
            seen.add(frozenset(os.listdir(dest)))
            started.set()
        return seen

    with ThreadPoolExecutor() as pool:
        observer = pool.submit(observe)
        try:
            assert started.wait(10)
            monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")
            fetch("tree", dest)
        finally:
            stop.set()
        assert observer.result(10) <= {old, new}
    assert frozenset(os.listdir(dest)) == new


def test_windows_exchange_rejects_other_platforms(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    monkeypatch.setattr(publication, "sys", SimpleNamespace(platform="linux"))
    with pytest.raises(OSError, match="requires Windows"):
        publication._windows_exchange(tmp_path / "staged", tmp_path / "live")


@pytest.mark.parametrize("failure", ["first_move", "second_move", "commit", None])
def test_windows_transaction_releases_handle_and_publishes_only_on_commit(tmp_path, monkeypatch, failure):
    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    staged = tmp_path / "work" / "asset"
    dest = tmp_path / "voices"
    for folder, name in [(staged, "next"), (dest, "installed")]:
        folder.mkdir(parents=True)
        (folder / name).touch()
    pending, closed = [], []

    def move(src, dst, progress, data, flags, tx):
        assert tx == 17
        pending.append((src, dst))
        operation = "first_move" if len(pending) == 1 else "second_move"
        return failure != operation

    def commit(tx):
        assert tx == 17
        if failure == "commit":
            return False
        for src, dst in pending:
            os.rename(src, dst)
        return True

    def close(tx):
        closed.append(tx)
        return True

    monkeypatch.setattr(publication, "sys", SimpleNamespace(platform="win32"))
    kernel = SimpleNamespace(MoveFileTransactedW=move, CloseHandle=close)
    ktm = SimpleNamespace(CreateTransaction=lambda *_: 17, CommitTransaction=commit)
    monkeypatch.setattr(
        publication.ctypes, "WinDLL", lambda dll, **_: {"kernel32": kernel, "KtmW32": ktm}[dll], raising=False
    )
    monkeypatch.setattr(publication.ctypes, "get_last_error", lambda: 50, raising=False)
    monkeypatch.setattr(publication.ctypes, "WinError", lambda code: OSError(code, "transaction failed"), raising=False)
    if failure:
        with pytest.raises(OSError, match="transaction failed"):
            publication._exchange(staged, dest)
        assert (dest / "installed").is_file()
    else:
        publication._exchange(staged, dest)
        assert (dest / "next").is_file()
    assert closed == [17]


def test_force_can_replace_an_asset_with_damaged_receipt(tmp_path, hub, monkeypatch):
    dest = tmp_path / "voices"
    fetch("tree", dest)
    receipt = next(tmp_path.rglob("inventory.json"))
    receipt.write_text("incomplete metadata")
    monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")
    fetch("tree", dest)
    assert json.loads(receipt.read_text())["version"] == 1
    assert (dest / "two.bin").read_bytes() == b"voice two"


def _interrupt_commit(cache, destination, after_swap):
    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    exchange = publication._exchange

    def interrupted(staged, current):
        if after_swap:
            exchange(staged, current)
        os._exit(31)

    publication._exchange = interrupted
    publication.publish_setup_asset(
        destination,
        "tree",
        repo_id="org/repo",
        name="voices",
        revision="pinned",
        force=True,
        download=lambda _work: cache / "voices",
    )


@pytest.mark.parametrize("after_swap", [False, True])
def test_process_exit_either_side_of_commit_recovers_the_visible_inventory(tmp_path, hub, after_swap):
    cache, calls = hub
    dest = tmp_path / "voices"
    fetch("tree", dest)
    (cache / "voices" / "one.bin").write_bytes(b"next generation")
    child = multiprocessing.get_context("spawn").Process(target=_interrupt_commit, args=(cache, dest, after_swap))
    child.start()
    try:
        child.join(25)
        assert child.exitcode == 31
    finally:
        if child.is_alive():
            child.terminate()
            child.join(10)
    fetch("tree", dest)
    assert len(calls) == 1
    assert (dest / "one.bin").read_bytes() == (b"next generation" if after_swap else b"voice one")
    assert not list(tmp_path.rglob("*.stage"))


def test_linux_uses_atomic_exchange_and_keeps_old_tree_on_an_unsupported_volume(tmp_path, monkeypatch):
    import ctypes
    import errno

    from tldw_Server_API.app.core.Setup import model_asset_publication as publication

    dest = tmp_path / "voices"
    dest.mkdir()
    (dest / "original").touch()
    staged = tmp_path / "staged"
    staged.mkdir()
    calls = []

    def renameat2(*args):
        calls.append(args)
        ctypes.set_errno(errno.EOPNOTSUPP)
        return -1

    with monkeypatch.context() as linux:
        linux.setattr(publication.sys, "platform", "linux")
        linux.setattr(publication.os, "name", "posix")
        linux.setattr(publication.ctypes, "CDLL", lambda *a, **k: SimpleNamespace(renameat2=renameat2))
        with pytest.raises(OSError) as error:
            publication._exchange(staged, dest)
    assert error.value.errno == errno.EOPNOTSUPP
    assert calls == [(-100, os.fsencode(staged), -100, os.fsencode(dest), 2)]
    assert (dest / "original").is_file()


def test_download_policy_precedes_skip_and_revision_changes_require_refresh(tmp_path, hub, monkeypatch):
    _cache, calls = hub
    dest = tmp_path / "model.onnx"
    fetch("file", dest)
    monkeypatch.setenv("TLDW_SETUP_SKIP_DOWNLOADS", "1")
    with pytest.raises(installer.DownloadBlockedError):
        fetch("file", dest)
    monkeypatch.setenv("TLDW_SETUP_SKIP_DOWNLOADS", "0")
    monkeypatch.setenv("HF_DEFAULT_REVISION", "updated")
    with pytest.raises(ValueError, match="source changed"):
        fetch("file", dest)
    monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", "1")
    fetch("file", dest)
    assert [call["revision"] for call in calls] == ["pinned", "updated"]


def test_type_mismatch_preserves_existing_destination_without_downloading(tmp_path, hub, monkeypatch):
    _cache, calls = hub
    existing_file = tmp_path / "voices-v1.0.bin"
    existing_file.write_bytes(b"user voices binary")
    with pytest.raises(ValueError, match="already exists as a file"):
        fetch("tree", existing_file)
    assert existing_file.is_file()
    assert existing_file.read_bytes() == b"user voices binary"
    assert calls == []

    existing_dir = tmp_path / "model-dir"
    existing_dir.mkdir()
    (existing_dir / "keep.bin").write_bytes(b"user dir file")
    for force in ("0", "1"):
        monkeypatch.setenv("TLDW_SETUP_FORCE_DOWNLOADS", force)
        with pytest.raises(ValueError, match="already exists as a directory"):
            fetch("file", existing_dir)
    assert existing_dir.is_dir()
    assert (existing_dir / "keep.bin").read_bytes() == b"user dir file"
    assert calls == []
    assert not list((tmp_path / ".tldw-setup-assets").rglob("inventory.json"))
