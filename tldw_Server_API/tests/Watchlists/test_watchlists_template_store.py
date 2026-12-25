import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.Watchlists import template_store

pytestmark = pytest.mark.unit


def test_assert_within_base_rejects_escape(tmp_path):
    base = tmp_path / "templates"
    escape = base / ".." / "escape.md"
    with pytest.raises(ValueError):
        template_store._assert_within_base(escape, base)


def test_assert_within_base_allows_child_path(tmp_path):
    base = tmp_path / "templates"
    path = base / "safe.md"
    template_store._assert_within_base(path, base)


def test_template_path_rejects_unsanitized_name(tmp_path, monkeypatch):
    monkeypatch.setitem(settings, "WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        template_store._template_path("bad/name", "md", tmp_path)


def test_template_store_version_history_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setitem(settings, "WATCHLIST_TEMPLATE_DIR", str(tmp_path))

    first = template_store.save_template(
        name="daily_md",
        fmt="md",
        content="v1 content",
        description="First version",
        overwrite=False,
    )
    assert first.version == 1
    assert first.history_count == 0
    assert first.available_versions == [1]

    second = template_store.save_template(
        name="daily_md",
        fmt="md",
        content="v2 content",
        description="Second version",
        overwrite=True,
    )
    assert second.version == 2
    assert second.history_count == 1
    assert second.available_versions == [1, 2]

    older = template_store.load_template("daily_md", version=1)
    assert older.version == 1
    assert older.content == "v1 content"
    assert older.description == "First version"

    versions = template_store.list_template_versions("daily_md")
    assert [entry.version for entry in versions] == [1, 2]
    assert versions[-1].is_current is True


def test_template_store_missing_version_raises(tmp_path, monkeypatch):
    monkeypatch.setitem(settings, "WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    template_store.save_template(
        name="snapshot",
        fmt="md",
        content="only version",
        overwrite=False,
    )

    with pytest.raises(template_store.TemplateVersionNotFoundError):
        template_store.load_template("snapshot", version=3)


def test_template_store_persists_composer_metadata(tmp_path, monkeypatch):
    monkeypatch.setitem(settings, "WATCHLIST_TEMPLATE_DIR", str(tmp_path))

    saved = template_store.save_template(
        name="composer_meta",
        fmt="md",
        content="# {{ title }}",
        description="composer metadata",
        overwrite=False,
        composer_ast={"nodes": [{"id": "header-1", "type": "HeaderBlock"}]},
        composer_schema_version="1.0.0",
        composer_sync_hash="abc123",
        composer_sync_status="in_sync",
    )
    assert saved.composer_ast == {"nodes": [{"id": "header-1", "type": "HeaderBlock"}]}
    assert saved.composer_schema_version == "1.0.0"
    assert saved.composer_sync_hash == "abc123"
    assert saved.composer_sync_status == "in_sync"

    loaded = template_store.load_template("composer_meta")
    assert loaded.composer_ast == {"nodes": [{"id": "header-1", "type": "HeaderBlock"}]}
    assert loaded.composer_schema_version == "1.0.0"
    assert loaded.composer_sync_hash == "abc123"
    assert loaded.composer_sync_status == "in_sync"


def test_template_store_clears_stale_composer_metadata_when_omitted(tmp_path, monkeypatch):
    monkeypatch.setitem(settings, "WATCHLIST_TEMPLATE_DIR", str(tmp_path))

    template_store.save_template(
        name="composer_meta_legacy",
        fmt="md",
        content="# {{ title }}",
        overwrite=False,
        composer_ast={"nodes": [{"id": "header-1", "type": "HeaderBlock"}]},
        composer_schema_version="1.0.0",
        composer_sync_hash="abc123",
        composer_sync_status="in_sync",
    )

    updated = template_store.save_template(
        name="composer_meta_legacy",
        fmt="md",
        content="# Updated title content",
        overwrite=True,
    )

    assert updated.composer_ast is None
    assert updated.composer_schema_version is None
    assert updated.composer_sync_hash is None
    assert updated.composer_sync_status == "needs_repair"

    loaded = template_store.load_template("composer_meta_legacy")
    assert loaded.composer_ast is None
    assert loaded.composer_schema_version is None
    assert loaded.composer_sync_hash is None
    assert loaded.composer_sync_status == "needs_repair"


@pytest.mark.parametrize("new_format", ["md", "html"])
def test_interrupted_publication_keeps_committed_revision(tmp_path, monkeypatch, new_format):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    template_store.save_template("digest", "md", "older")
    committed = template_store.save_template("digest", "md", "before", overwrite=True)

    def fail_publication(*args, **kwargs):
        raise OSError("injected failure publishing metadata")

    with monkeypatch.context() as patch:
        patch.setattr(template_store, "_save_metadata", fail_publication)
        with pytest.raises(OSError, match="publishing metadata"):
            template_store.save_template("digest", new_format, "after", overwrite=True)

    assert template_store.load_template("digest") == committed
    assert template_store.load_template("digest", version=1).content == "older"
    retry = template_store.save_template("digest", new_format, "retry", overwrite=True)
    assert (retry.version, retry.content) == (3, "retry")


def test_concurrent_saves_return_their_own_retrievable_revision(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    template_store.save_template("digest", "md", "initial")
    writers = 6
    start = Barrier(writers)

    def write(index):
        start.wait(timeout=10)
        return template_store.save_template("digest", "md", str(index), overwrite=True)

    with ThreadPoolExecutor(max_workers=writers) as pool:
        revisions = list(pool.map(write, range(writers)))

    assert sorted(revision.version for revision in revisions) == list(range(2, writers + 2))
    for index, revision in enumerate(revisions):
        assert revision.content == str(index)
        assert template_store.load_template("digest", version=revision.version).content == str(index)


def test_template_lists_do_not_read_revision_bodies(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    large = "é" * 65536
    template_store.save_template("digest", "md", large)
    template_store.save_template("digest", "html", large, overwrite=True)
    reads = []
    original = Path.open

    def track_read(path, mode="r", *args, **kwargs):
        if "r" in mode:
            reads.append(path.stat().st_size)
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_read)
    assert [e.version for e in template_store.list_template_versions("digest")] == [1, 2]
    assert [e.available_versions for e in template_store.list_templates()] == [[1, 2]]
    assert 0 < sum(reads) < 4096


def test_legacy_revisions_survive_format_change_and_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    old = "# révision\r\n"
    current = "<b>second</b>\r\n"
    (tmp_path / "digest.html").write_bytes(current.encode())
    (tmp_path / "digest.meta.json").write_text(
        json.dumps(
            {
                "current_version": 4,
                "description": "Latest",
                "composer_sync_status": "in_sync",
                "history": [
                    {
                        "version": 2,
                        "format": "md",
                        "content": old,
                        "description": "Old",
                        "updated_at": "2025-01-02T03:04:05+00:00",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    before = template_store.list_template_versions("digest")
    assert template_store.load_template("digest", version=2).content == old
    assert template_store.load_template("digest").content == current
    latest = template_store.save_template("digest", "md", "third\r\n", overwrite=True)
    assert latest.available_versions == [2, 4, 5]
    assert latest.content == "third\r\n"
    after = template_store.list_template_versions("digest")
    assert after[0] == before[0]
    assert (after[1].description, after[1].updated_at) == ("Latest", before[1].updated_at)
    assert template_store.load_template("digest", version=4).content == current
    assert [r.format for r in template_store.list_templates()] == ["md"]
    template_store.delete_template("digest")
    assert template_store.list_templates() == []
    fresh = template_store.save_template("digest", "html", "new timeline")
    assert fresh.available_versions == [1]


def test_warm_listing_upgrades_inline_history_without_an_edit(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    history = {
        "version": 1,
        "format": "html",
        "content": "x" * 65536,
        "description": "First",
        "updated_at": "2025-01-01T00:00:00+00:00",
    }
    (tmp_path / "digest.md").write_text("latest", encoding="utf-8")
    (tmp_path / "digest.meta.json").write_text(json.dumps({"current_version": 2, "history": [history]}))
    assert template_store.list_templates()[0].version == 2
    assert (tmp_path / "digest.meta.json").stat().st_size < 4096
    assert [entry.version for entry in template_store.list_template_versions("digest")] == [1, 2]
    assert template_store.load_template("digest", version=1).content == history["content"]


def _save_from_fresh_process(body, start, observed):
    initial = template_store.load_template("digest", version=1)
    start.wait(timeout=15)
    revision = template_store.save_template("digest", "html", body, overwrite=True)
    observed.put((initial.content, revision.version, revision.content))


def test_failed_legacy_upgrade_keeps_inline_history_readable(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    (tmp_path / "digest.md").write_bytes(b"current\r\n")
    metadata = {
        "current_version": 2,
        "history": [{"version": 1, "format": "html", "content": "<b>original</b>", "updated_at": "2025-01-01"}],
    }
    index = tmp_path / "digest.meta.json"
    index.write_text(json.dumps(metadata), encoding="utf-8")
    original = template_store.os.replace

    def fail_index(source, destination):
        if destination == index:
            raise PermissionError("index not writable")
        original(source, destination)

    monkeypatch.setattr(template_store.os, "replace", fail_index)
    assert template_store.load_template("digest", version=1).content == "<b>original</b>"
    with pytest.raises(PermissionError, match="index not writable"):
        template_store.save_template("digest", "html", "replacement", overwrite=True)
    assert json.loads(index.read_bytes()) == metadata
    assert template_store.load_template("digest").content == "current\r\n"


def test_fresh_processes_serialize_revisions(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    template_store.save_template("digest", "md", "initial")
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Barrier(2)
    observed = ctx.Queue()
    workers = [
        ctx.Process(target=_save_from_fresh_process, args=(body, start, observed))
        for body in ("first process", "second process")
    ]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
        replies = sorted(observed.get(timeout=5) for _ in workers)
        assert [version for _, version, _ in replies] == [2, 3]
        for initial, version, body in replies:
            assert initial == "initial"
            assert template_store.load_template("digest", version=version).content == body
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        observed.close()


def test_reader_cannot_mix_deleted_and_recreated_template(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    template_store.save_template("digest", "md", "A", description="original")
    original = Path.read_bytes

    def read_after_recreation(path):
        if path.suffix == ".rev":
            monkeypatch.setattr(Path, "read_bytes", original)
            template_store.delete_template("digest")
            template_store.save_template("digest", "md", "B", description="replacement")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read_after_recreation)
    with pytest.raises(template_store.TemplateNotFoundError):
        template_store.load_template("digest")
    latest = template_store.load_template("digest")
    assert (latest.content, latest.description) == ("B", "replacement")


@pytest.mark.parametrize("broken_index", ["{", '{"current": {"version": "one"}, "history": []}'])
def test_malformed_sidecar_cannot_hide_other_templates(tmp_path, monkeypatch, broken_index):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    template_store.save_template("healthy", "md", "ready")
    template_store.save_template("damaged", "md", "published")
    (tmp_path / "legacy.md").write_text("raw", encoding="utf-8")
    (tmp_path / "legacy.meta.json").write_text("{", encoding="utf-8")
    (tmp_path / "damaged.meta.json").write_text(broken_index, encoding="utf-8")

    assert [(rec.name, rec.version) for rec in template_store.list_templates()] == [("healthy", 1), ("legacy", 1)]
    assert template_store.load_template("legacy").content == "raw"
    with pytest.raises(ValueError):
        template_store.save_template("damaged", "md", "replacement", overwrite=True)
    assert (tmp_path / "damaged.meta.json").read_text(encoding="utf-8") == broken_index


def test_read_state_raises_not_found_when_legacy_deleted_before_upgrade_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    (tmp_path / "digest.md").write_text("latest", encoding="utf-8")
    (tmp_path / "digest.meta.json").write_text(
        json.dumps(
            {
                "current_version": 2,
                "history": [{"version": 1, "format": "md", "content": "old", "updated_at": "2025-01-01"}],
            }
        ),
        encoding="utf-8",
    )
    original_lock = template_store._template_lock

    def delete_before_lock(name, *args, **kwargs):
        monkeypatch.setattr(template_store, "_template_lock", original_lock)
        template_store.delete_template(name)
        return original_lock(name, *args, **kwargs)

    monkeypatch.setattr(template_store, "_template_lock", delete_before_lock)
    with pytest.raises(template_store.TemplateNotFoundError):
        template_store._read_state("digest", tmp_path)


def test_read_state_rechecks_legacy_state_after_acquiring_upgrade_lock(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    (tmp_path / "digest.md").write_text("latest", encoding="utf-8")
    (tmp_path / "digest.meta.json").write_text(
        json.dumps(
            {
                "current_version": 2,
                "history": [{"version": 1, "format": "md", "content": "old", "updated_at": "2025-01-01"}],
            }
        ),
        encoding="utf-8",
    )
    original_lock = template_store._template_lock

    def replace_with_raw_legacy_before_lock(name, *args, **kwargs):
        monkeypatch.setattr(template_store, "_template_lock", original_lock)
        template_store.delete_template(name)
        (tmp_path / f"{name}.html").write_text("<p>fresh</p>", encoding="utf-8")
        return original_lock(name, *args, **kwargs)

    monkeypatch.setattr(template_store, "_template_lock", replace_with_raw_legacy_before_lock)
    meta, variants = template_store._read_state("digest", tmp_path)
    assert meta == {}
    assert variants == [tmp_path / "digest.html"]
    assert not (tmp_path / "digest.meta.json").exists()


def test_list_templates_skips_legacy_deleted_before_stat(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    template_store.save_template("healthy", "md", "ready")
    (tmp_path / "legacy.md").write_text("raw", encoding="utf-8")
    original_read_state = template_store._read_state

    def delete_after_read_state(name, base):
        state = original_read_state(name, base)
        if name == "legacy":
            template_store.delete_template("legacy")
        return state

    monkeypatch.setattr(template_store, "_read_state", delete_after_read_state)
    assert [rec.name for rec in template_store.list_templates()] == ["healthy"]


@pytest.mark.parametrize("delete_stage", ["before_stat", "before_read"])
def test_load_template_translates_concurrent_legacy_deletion_to_not_found(tmp_path, monkeypatch, delete_stage):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    legacy_path = tmp_path / "legacy.md"
    legacy_path.write_text("raw", encoding="utf-8")

    if delete_stage == "before_stat":
        original_read_state = template_store._read_state

        def delete_after_read_state(name, base):
            state = original_read_state(name, base)
            monkeypatch.setattr(template_store, "_read_state", original_read_state)
            template_store.delete_template(name)
            return state

        monkeypatch.setattr(template_store, "_read_state", delete_after_read_state)
    else:
        original_read_bytes = Path.read_bytes

        def delete_before_read_bytes(path):
            if path == legacy_path:
                monkeypatch.setattr(Path, "read_bytes", original_read_bytes)
                template_store.delete_template("legacy")
            return original_read_bytes(path)

        monkeypatch.setattr(Path, "read_bytes", delete_before_read_bytes)

    with pytest.raises(template_store.TemplateNotFoundError):
        template_store.load_template("legacy")


def test_list_template_versions_translates_concurrent_legacy_deletion_to_not_found(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(template_store, "_defaults_seeded", True)
    (tmp_path / "legacy.md").write_text("raw", encoding="utf-8")
    original_read_state = template_store._read_state

    def delete_after_read_state(name, base):
        state = original_read_state(name, base)
        monkeypatch.setattr(template_store, "_read_state", original_read_state)
        template_store.delete_template(name)
        return state

    monkeypatch.setattr(template_store, "_read_state", delete_after_read_state)
    with pytest.raises(template_store.TemplateNotFoundError):
        template_store.list_template_versions("legacy")


def test_operator_can_copy_one_complete_legacy_history_to_a_verified_owner(tmp_path, monkeypatch):
    """An offline copy preserves two revisions and leaves the root usable after rollback."""
    from shutil import copy2

    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(tmp_path))
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    template_store.save_template("legacy", "md", "original")
    template_store.save_template("legacy", "html", "latest", overwrite=True, composer_ast={"title": "Mine"})
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    for owner in (1, 2):
        with pytest.raises(template_store.TemplateNotFoundError):
            template_store.load_template("legacy", owner_id=owner)

    target = tmp_path / ".owners" / "2"
    target.mkdir(parents=True, exist_ok=True)
    for body in tmp_path.glob(".legacy.*.rev"):
        copy2(body, target)
    copy2(tmp_path / "legacy.meta.json", target)
    assert template_store.load_template("legacy", version=1, owner_id=2).content == "original"
    assert template_store.load_template("legacy", owner_id=2).composer_ast == {"title": "Mine"}
    with pytest.raises(template_store.TemplateNotFoundError):
        template_store.load_template("legacy", owner_id=1)
    template_store.delete_template("legacy", owner_id=2)
    monkeypatch.setattr(mode, "AUTH_MODE", "single_user")
    assert template_store.load_template("legacy").content == "latest"
    assert template_store.load_template("legacy", version=1).content == "original"


def test_published_templates_render_with_grouped_context():
    from jinja2.sandbox import SandboxedEnvironment

    env = SandboxedEnvironment(autoescape=True, enable_async=False)
    context = {
        "title": "Daily Digest",
        "generated_at": "2026-12-25T00:00:00Z",
        "job_name": "AI News",
        "run_id": 1,
        "item_count": 1,
        "group_count": 1,
        "has_briefing_summary": True,
        "briefing_summary": "Top updates",
        "has_groups": True,
        "groups": [
            {
                "name": "Research",
                "item_count": 1,
                "summary": "Key papers",
                "items": [
                    {
                        "title": "Paper One",
                        "url": "https://example.com/1",
                        "summary": "Short summary",
                        "published_at": "2026-12-25",
                        "tags": ["ml"],
                    }
                ],
            }
        ],
        "items": [
            {
                "title": "Paper One",
                "url": "https://example.com/1",
                "summary": "Short summary",
                "published_at": "2026-12-25",
                "tags": ["ml"],
            }
        ],
        "suggestions": [],
    }
    rendered_names = set()
    for record in template_store.published_templates():
        rendered = env.from_string(record.content).render(**context)
        assert "Paper One" in rendered
        if record.name == "grouped_briefing_markdown":
            assert "Research" in rendered
            assert "Key papers" in rendered
        rendered_names.add(record.name)
    assert "grouped_briefing_markdown" in rendered_names


def test_multi_user_read_and_delete_work_on_readonly_template_dir_and_owners_mode(tmp_path, monkeypatch):
    import stat

    from tldw_Server_API.app.core.AuthNZ.settings import get_settings

    mode = get_settings()
    monkeypatch.setattr(mode, "AUTH_MODE", "multi_user")
    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    monkeypatch.setenv("WATCHLIST_TEMPLATE_DIR", str(ro_dir))

    ro_dir.chmod(0o500)
    try:
        listed = template_store.list_templates(owner_id=42)
        assert any(rec.name == "grouped_briefing_markdown" for rec in listed)
        assert not (ro_dir / ".owners").exists()
        assert template_store.load_template("grouped_briefing_markdown", owner_id=42).is_published
        with pytest.raises(template_store.TemplateNotFoundError):
            template_store.load_template("missing_custom", owner_id=42)
        with pytest.raises(template_store.TemplateNotFoundError):
            template_store.list_template_versions("missing_custom", owner_id=42)
        with pytest.raises(template_store.TemplateNotFoundError):
            template_store.delete_template("missing_custom", owner_id=42)
        assert not (ro_dir / ".owners").exists()
    finally:
        ro_dir.chmod(0o700)

    template_store.save_template("custom_owned", "md", "# Hi", owner_id=42)
    owners_mode = stat.S_IMODE((ro_dir / ".owners").stat().st_mode)
    owner_mode = stat.S_IMODE((ro_dir / ".owners" / "42").stat().st_mode)
    assert owners_mode == 0o700
    assert owner_mode == 0o700
