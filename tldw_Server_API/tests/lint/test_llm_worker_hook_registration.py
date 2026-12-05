"""Every LLM-calling worker registers the Moderation gateway hooks (TASK-13950.27 PR C).

A standalone worker never runs the app lifespan, so without its own call its provider calls reach the
gateway unmoderated. The worker set is the ``command:`` modules of the workers and embeddings compose files, the users of
``standalone_llm_provider_overrides*`` and the two named jobs workers. A worker that makes no LLM call
is allowlisted below with its reason.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from tldw_Server_API.tests.lint._ast_cache import APP_ROOT, REPO_ROOT

pytestmark = pytest.mark.unit

COMPOSE = REPO_ROOT / "Dockerfiles" / "docker-compose.workers.yml"
EMBEDDINGS_COMPOSE = REPO_ROOT / "Dockerfiles" / "docker-compose.embeddings.yml"
COMPOSES = (COMPOSE, EMBEDDINGS_COMPOSE)
OVERRIDES_DEFINITION = "core/Provider_Credentials/llm_provider_overrides.py"
NAMED = ("core/Explainer/jobs_worker.py", "core/Research/jobs_worker.py")
MARKER = "register_moderation_gateway_hooks"

# worker module path (relative to app/) -> why it makes no LLM call
NO_LLM_CALL = {
    "services/core_jobs_worker.py": "Chatbooks export/import jobs; no provider call",
    "core/File_Artifacts/jobs_worker.py": "renders file artifacts; no provider call",
    "services/privilege_snapshot_worker.py": "builds privilege snapshots; no provider call",
    "core/Collections/reading_digest_jobs_worker.py": "assembles digests from stored items; no provider call",
    "services/connectors_worker.py": "syncs external connector files into ingestion; no provider call",
    "core/Embeddings/services/redis_worker.py": "embeddings pipeline stages; no contextualization or HyDE call (final review 2.6)",
}


def compose_worker_files(compose: Path, app_root: Path) -> set[str]:
    out = set()
    for module in re.findall(
        r"command:\s*python -m tldw_Server_API\.app\.([\w.]+)", compose.read_text(encoding="utf-8")
    ):
        out.add(module.replace(".", "/") + ".py")
    return {p for p in out if (app_root / p).exists()}


def overrides_user_files(app_root: Path) -> set[str]:
    return {
        p.relative_to(app_root).as_posix()
        for p in app_root.rglob("*.py")
        if "standalone_llm_provider_overrides" in p.read_text(encoding="utf-8")
        and p.relative_to(app_root).as_posix() != OVERRIDES_DEFINITION
    }


def unregistered(app_root: Path, compose: Path | tuple[Path, ...], allowlist: dict[str, str]) -> list[str]:
    composes = compose if isinstance(compose, tuple) else (compose,)
    compose_workers = set().union(*(compose_worker_files(c, app_root) for c in composes))
    workers = compose_workers | overrides_user_files(app_root) | {n for n in NAMED if (app_root / n).exists()}
    return sorted(w for w in workers - set(allowlist) if MARKER not in (app_root / w).read_text(encoding="utf-8"))


def test_every_llm_worker_registers_the_moderation_hooks():
    assert unregistered(APP_ROOT, COMPOSES, NO_LLM_CALL) == []


def test_the_allowlist_names_only_compose_workers_without_the_marker():
    for rel in NO_LLM_CALL:
        assert any(rel in compose_worker_files(c, APP_ROOT) for c in COMPOSES), rel
        assert MARKER not in (APP_ROOT / rel).read_text(encoding="utf-8"), (
            f"{rel} registers; drop it from the allowlist"
        )


def test_the_worker_set_is_not_empty():
    assert len(compose_worker_files(COMPOSE, APP_ROOT)) == 12
    assert overrides_user_files(APP_ROOT)


def test_lint_flags_a_seeded_compose_worker_and_overrides_user(tmp_path):
    app = tmp_path / "app"
    (app / "services").mkdir(parents=True)
    (app / "core").mkdir()
    (app / "services" / "a_worker.py").write_text("def main():\n    pass\n")
    (app / "core" / "b_worker.py").write_text("from x import standalone_llm_provider_overrides\n")
    (app / "core" / "c_worker.py").write_text(
        "from x import standalone_llm_provider_overrides\nregister_moderation_gateway_hooks()\n"
    )
    compose = tmp_path / "c.yml"
    compose.write_text("    command: python -m tldw_Server_API.app.services.a_worker\n")
    assert unregistered(app, compose, {}) == ["core/b_worker.py", "services/a_worker.py"]
    assert unregistered(app, compose, {"services/a_worker.py": "no llm"}) == ["core/b_worker.py"]


def test_worker_hook_lint_reads_utf8_with_a_cp1252_default(tmp_path, monkeypatch):
    """Repository text uses UTF8 even when the host default cannot decode it."""
    app = tmp_path / "app"
    (app / "services").mkdir(parents=True)
    (app / "core").mkdir()
    (app / "services" / "a_worker.py").write_text(
        "# UTF8 closing quote: \u201d\ndef main():\n    pass\n", encoding="utf-8"
    )
    (app / "core" / "b_worker.py").write_text(
        "# UTF8 closing quote: \u201d\nfrom x import standalone_llm_provider_overrides\n", encoding="utf-8"
    )
    compose = tmp_path / "workers.yml"
    compose.write_text(
        "# UTF8 closing quote: \u201d\ncommand: python -m tldw_Server_API.app.services.a_worker\n", encoding="utf-8"
    )
    read_text = Path.read_text
    seeded_sources = {compose, app / "services/a_worker.py", app / "core/b_worker.py"}

    def host_read_text(path, encoding=None, errors=None):
        if path in seeded_sources and encoding is None:
            encoding = "cp1252"
        return read_text(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", host_read_text)
    assert unregistered(app, compose, {}) == ["core/b_worker.py", "services/a_worker.py"]
    namespace = sys.modules[__name__]
    monkeypatch.setattr(namespace, "APP_ROOT", app)
    monkeypatch.setattr(namespace, "COMPOSES", (compose,))
    monkeypatch.setattr(namespace, "NO_LLM_CALL", {"services/a_worker.py": "no llm"})
    test_the_allowlist_names_only_compose_workers_without_the_marker()
