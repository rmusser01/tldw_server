"""Regression tests for Batch K-2 retro review fixes (#5204 #5142 #5141 #5139 #5083 #5081 #5080 #5078)."""

from __future__ import annotations

import asyncio
import configparser
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import text

from mcp_unified.gateway.bootstrap import bootstrap_profile_gateway
from mcp_unified.profiles.models import MCPProfile
from mcp_unified.profiles.presets import duplicate_builtin_preset
from mcp_unified.profiles.store import InMemoryProfileAssignmentStore, InMemoryProfileStore, ProfileAlreadyExistsError
from mcp_unified.storage.models import ProfileAssignment
from mcp_unified.storage.sqlite import SQLiteMCPStore
from tldw_Server_API.app.core.MCP_unified.command_runtime.adapters import PhaseOneCommandAdapters
from tldw_Server_API.app.core.MCP_unified.command_runtime.executor import CommandRuntimeExecutor
from tldw_Server_API.app.core.MCP_unified.command_runtime.models import CommandSpillReference, CommandStepResult
from tldw_Server_API.app.core.MCP_unified.command_runtime.parser import parse_command
from tldw_Server_API.cli.wizard import cli as wizard_cli
from tldw_Server_API.cli.wizard import profile_verify
from tldw_Server_API.cli.wizard.profiles import normalize_profile
from tldw_Server_API.tests.wizard.cli_runner import CliRunner

pytestmark = pytest.mark.unit
runner = CliRunner()


# --- PR #5142: CommandRuntimeExecutor cooperative yield & generator cleanup ---


@pytest.mark.asyncio
async def test_command_runtime_long_inline_chain_yields_for_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FastBackend:
        async def execute(self, argv, stdin, ctx):
            return CommandStepResult(stdout="ok", stderr="", exit_code=0)

    executor = CommandRuntimeExecutor(backend=_FastBackend(), spill_dir=tmp_path, spill_threshold_bytes=65536)
    chain = parse_command(";".join(["pwd"] * 5000))
    yields = 0
    real_sleep = asyncio.sleep

    async def _counting_sleep(delay: float) -> None:
        nonlocal yields
        yields += 1
        await real_sleep(delay)

    monkeypatch.setattr(asyncio, "sleep", _counting_sleep)
    res = await executor.execute(chain)
    assert res.exit_code == 0
    assert yields >= 5000 // 64


@pytest.mark.asyncio
async def test_command_runtime_head_closes_spill_generator_deterministically(tmp_path: Path, monkeypatch) -> None:
    closed = False

    def _gen(_self, _stdin):
        nonlocal closed
        try:
            yield "line1\n"
            yield "line2\n"
            yield "line3\n"
        finally:
            closed = True

    monkeypatch.setattr(PhaseOneCommandAdapters, "_iter_stdin_lines", _gen)
    adapters = PhaseOneCommandAdapters(SimpleNamespace(cwd=str(tmp_path)))
    ref = CommandSpillReference(path=str(tmp_path / "unused.txt"), bytes_written=18)
    result = await adapters._pure_line_slice(["head", "1"], ref)
    assert result.stdout == "line1\n"
    assert closed is True


# --- PR #5141: bootstrap_profile_gateway atomic pre-validation & concurrent delete retry ---


@pytest.mark.asyncio
async def test_bootstrap_does_not_persist_earlier_profiles_on_collision_or_invalid_preset() -> None:
    store = InMemoryProfileStore()
    preset_id = "project-researcher"
    other = MCPProfile(id="other-profile", name="Other")
    colliding = MCPProfile(id=preset_id, name="Collision")

    with pytest.raises(ValueError, match="already exists"):
        await bootstrap_profile_gateway(
            SimpleNamespace(),
            profile_store=store,
            profiles=[other, colliding],
            default_preset_id=preset_id,
        )
    assert await store.get_profile("other-profile") is None

    unrelated = duplicate_builtin_preset(preset_id, profile_id=preset_id)
    unrelated.provenance["source"] = "import"
    await store.create_profile(unrelated)
    with pytest.raises(ValueError, match="without matching preset provenance"):
        await bootstrap_profile_gateway(
            SimpleNamespace(),
            profile_store=store,
            profiles=[other],
            default_preset_id=preset_id,
        )
    assert await store.get_profile("other-profile") is None


@pytest.mark.asyncio
async def test_bootstrap_retries_concurrent_delete_toctou() -> None:
    class _VanishingOnceStore(InMemoryProfileStore):
        def __init__(self) -> None:
            super().__init__()
            self._failed_once = False

        async def create_profile(self, profile: MCPProfile | dict) -> MCPProfile:
            if not self._failed_once:
                self._failed_once = True
                raise ProfileAlreadyExistsError(profile.id if isinstance(profile, MCPProfile) else profile["id"])
            return await super().create_profile(profile)

    store = _VanishingOnceStore()
    preset_id = "project-researcher"
    boot = await bootstrap_profile_gateway(SimpleNamespace(), profile_store=store, default_preset_id=preset_id)
    assert boot.seeded_profile_ids == (preset_id,)
    assert await store.get_profile(preset_id) is not None


# --- PR #5139: SQLiteMCPStore canonical UTC microseconds & InMemoryProfileAssignmentStore lock ---


@pytest.mark.asyncio
async def test_sqlite_normalizes_noncanonical_utc_timestamps_and_uses_microseconds(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp.db"
    store = SQLiteMCPStore(db_path)
    try:
        await store.upsert_profile(MCPProfile(id="p1", name="Profile 1"))
        await store.upsert_profile(MCPProfile(id="p2", name="Profile 2"))
        t1 = datetime(2026, 2, 1, 10, 1, 0, tzinfo=timezone.utc)
        t2 = datetime(2026, 2, 1, 10, 1, 0, 500000, tzinfo=timezone.utc)
        a1 = ProfileAssignment(id="a-whole", profile_id="p1", is_default=True, updated_at=t1)
        a2 = ProfileAssignment(id="b-half", profile_id="p2", is_default=True, updated_at=t2)
        await store.upsert_assignment(a1)
        await store.upsert_assignment(a2)

        # Inject legacy non-canonical +00:00 strings directly into the sort column.
        with store._engine.begin() as conn:
            conn.execute(
                text("UPDATE mcp_profile_assignments SET updated_at = :ts WHERE id = :id"),
                {"ts": "2026-02-01T10:01:00.000000+00:00", "id": "a-whole"},
            )
            conn.execute(
                text("UPDATE mcp_profile_assignments SET updated_at = :ts WHERE id = :id"),
                {"ts": "2026-02-01 10:01:00.5+00:00", "id": "b-half"},
            )
    finally:
        await store.aclose()

    reopened = SQLiteMCPStore(db_path)
    try:
        winner = await reopened.get_gateway_default_assignment()
        assert winner is not None
        assert winner.id == "b-half"
    finally:
        await reopened.aclose()


def test_inmemory_assignment_store_has_thread_lock() -> None:
    import concurrent.futures

    store = InMemoryProfileAssignmentStore()
    assert hasattr(store, "_lock")

    def _worker(idx: int) -> None:
        for i in range(25):
            aid = f"assign-{idx}-{i}"
            asyncio.run(store.upsert_assignment(ProfileAssignment(id=aid, profile_id="p1", is_default=True)))
            asyncio.run(store.get_gateway_default_assignment())
            asyncio.run(store.delete_assignment(aid))

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_worker, n) for n in range(4)]
        for fut in futures:
            fut.result()
    assert asyncio.run(store.get_gateway_default_assignment()) is None


def test_profile_verify_loads_raw_values_and_providers_handles_invalid_ini_json(
    monkeypatch, tmp_path: Path
) -> None:
    import json
    from typer.testing import CliRunner

    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_USERNAME=admin\nADMIN_PASSWORD=#secret123\n", encoding="utf-8")
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)
    loaded = profile_verify._env_values_for_profile(env_file, raw_values=True)
    assert loaded["ADMIN_PASSWORD"] == "#secret123"

    # Replacing a '#'-prefixed secret value must not hoist the old secret into a persisted comment line.
    replaced = wizard_cli._replace_ini_value("openai_api_key = #old-secret\n", len("openai_api_key ="), "sk-new")
    assert "#old-secret" not in replaced
    assert replaced == "openai_api_key = sk-new\n"

    # Multi-line provider secret emits structured JSON error with exit code 2 instead of traceback.
    cfg_file = tmp_path / "config.txt"
    cfg_file.write_text("[API]\nopenai_api_key =\n", encoding="utf-8")
    monkeypatch.setattr("tldw_Server_API.app.core.config_paths.resolve_config_file", lambda: cfg_file)
    monkeypatch.setenv("OPENAI_API_KEY", "bad\nvalue")
    runner = CliRunner()
    res = runner.invoke(
        wizard_cli.app,
        ["providers", "--env-file", str(env_file), "--write-config", "--json"],
    )
    assert res.exit_code == 2
    payload = json.loads(res.stdout)
    assert payload["command"] == "providers"
    assert payload["status"] == "error"


# --- PR #5083: profile_verify provider, WebUI HTML, and config.txt quickstart_url ---


def test_profile_verify_rejects_nonmatching_2xx_provider_and_webui_and_reads_config_quickstart(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("QUICKSTART_URL", raising=False)
    cfg = configparser.ConfigParser()
    cfg.read_string("[UI]\nquickstart_url = /custom-start\n")
    monkeypatch.setattr("tldw_Server_API.app.core.config.load_comprehensive_config", lambda: cfg)

    responses = {
        "/health": httpx.Response(200, json={"status": "ok"}),
        "/ready": httpx.Response(200, json={"status": "ready"}),
        "/docs": httpx.Response(200, text='<html><div id="swagger-ui"></div></html>'),
        "/api/v1/config/quickstart": httpx.Response(307, headers={"location": "/custom-start"}),
        "/api/v1/auth/me": httpx.Response(200, json={"id": 1, "username": "example", "is_active": True}),
        "/api/v1/llm/providers": httpx.Response(200, json={"message": "unrelated"}),
        "/": httpx.Response(200, json={"message": "Welcome to the tldw API"}),
        "/api/v1/setup/first-run/state": httpx.Response(404),
    }

    real_client = profile_verify._verification_client
    monkeypatch.setattr(
        profile_verify,
        "_verification_client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(lambda req: responses[req.url.path]),
            **kwargs,
        ),
    )

    bad = profile_verify.run_profile_checks(
        profile=normalize_profile("docker-single-webui"),
        base_url="http://example.test",
        webui_url="http://webui.test",
        env_path=tmp_path / ".env",
        first_value=False,
        check_provider=True,
        timeout=1.0,
    )
    assert bad["status"] == "error"
    assert profile_verify._configured_provider_count({"total_configured": True}) == 0

    responses["/api/v1/llm/providers"] = httpx.Response(200, json={"providers": [], "total_configured": 0})
    responses["/"] = httpx.Response(
        200,
        headers={"content-type": "text/html; charset=utf-8"},
        text="<!doctype html><html><body>WebUI</body></html>",
    )
    good = profile_verify.run_profile_checks(
        profile=normalize_profile("docker-single-webui"),
        base_url="http://example.test",
        webui_url="http://webui.test",
        env_path=tmp_path / ".env",
        first_value=False,
        check_provider=True,
        timeout=1.0,
    )
    assert good["status"] == "ok"


# --- PR #5081 & #5078: wizard env scrubbing, missing env-file, raw Compose, user_id<=0, INI safety ---


def test_wizard_deployment_env_scrubs_ambient_secrets_and_verify_rejects_missing_env_file(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("JWT_SECRET_KEY", "leaked-shell-jwt")
    monkeypatch.setenv("DATABASE_URL", "postgresql://leaked:pw@host/db")
    env_path = tmp_path / ".env"
    env_path.write_text("AUTH_MODE=single_user\nSINGLE_USER_API_KEY=file-key\n", encoding="utf-8")

    child_env = wizard_cli._deployment_env(env_path)
    assert "JWT_SECRET_KEY" not in child_env
    assert "DATABASE_URL" not in child_env
    assert child_env["SINGLE_USER_API_KEY"] == "file-key"

    missing_env = tmp_path / "does-not-exist.env"
    res = runner.invoke(wizard_cli.app, ["verify", "--json", "--env-file", str(missing_env)])
    assert res.exit_code == 2
    assert '"status": "error"' in res.output


def test_wizard_structured_postgres_raw_hash_password_and_nonpositive_fixed_id(tmp_path: Path) -> None:
    env_path = tmp_path / ".env"
    env_path.write_text(
        "AUTH_MODE=multi_user\nPOSTGRES_USER=tldw\nPOSTGRES_PASSWORD=#secret123\nPOSTGRES_DB=tldw_auth\n",
        encoding="utf-8",
    )
    loaded, is_raw = wizard_cli._load_deployment_env(env_path)
    assert is_raw is True
    assert loaded["POSTGRES_PASSWORD"] == "#secret123"

    export_env = tmp_path / "export.env"
    export_env.write_text("export AUTH_MODE=single_user\n  SINGLE_USER_API_KEY = spaced-key\n", encoding="utf-8")
    loaded_std, is_raw_std = wizard_cli._load_deployment_env(export_env)
    assert is_raw_std is False
    assert loaded_std["AUTH_MODE"] == "single_user"
    assert loaded_std["SINGLE_USER_API_KEY"] == "spaced-key"

    bad_single = tmp_path / "single.env"
    bad_single.write_text(
        f"AUTH_MODE=single_user\nSINGLE_USER_FIXED_ID=0\nDATABASE_URL=sqlite:///{tmp_path / 'auth.db'}\n",
        encoding="utf-8",
    )
    res = runner.invoke(wizard_cli.app, ["db", "--json", "--env-file", str(bad_single)])
    assert res.exit_code == 2
    assert not (tmp_path / "auth.db").exists()


def test_wizard_init_install_dir_inside_repo_targets_install_dir(tmp_path: Path, monkeypatch) -> None:
    fake_repo = tmp_path / "repo"
    (fake_repo / "tldw_Server_API" / "Config_Files").mkdir(parents=True)
    (fake_repo / "pyproject.toml").write_text("[project]\nname='tldw'\n", encoding="utf-8")
    sub = fake_repo / "deploy-sub"
    sub.mkdir()
    monkeypatch.chdir(fake_repo)
    res = runner.invoke(wizard_cli.app, ["init", "--default", "--yes", "--json", "--install-dir", str(sub)])
    assert res.exit_code == 0, res.output
    assert (sub / ".env").is_file()
    assert (sub / ".gitignore").is_file()
    assert not (fake_repo / ".env").exists()
    assert not (fake_repo / ".gitignore").exists()


def test_wizard_ini_rejects_newlines_escapes_percent_and_reports_only_changed_keys() -> None:
    with pytest.raises(ValueError, match="newline"):
        wizard_cli._update_ini_section("[API]\n", "API", {"openai_api_key": "abc\n[Evil]\nx=1"})

    eof_inline, eof_changed, eof_keys = wizard_cli._update_ini_section(
        "[API]\nopenai_api_key = old # explanation",
        "API",
        {"openai_api_key": "new-key"},
    )
    assert eof_changed is True
    assert eof_keys == ["openai_api_key"]
    assert eof_inline == "[API]\n# explanation\nopenai_api_key = new-key"
    eof_parser = configparser.ConfigParser()
    eof_parser.read_string(eof_inline)
    assert eof_parser.get("API", "openai_api_key") == "new-key"

    updated, changed, changed_keys = wizard_cli._update_ini_section(
        "[API]\nopenai_api_key = same\nanthropic_api_key = old\n",
        "API",
        {"openai_api_key": "same", "anthropic_api_key": "tok%20en"},
    )
    assert changed is True
    assert changed_keys == ["anthropic_api_key"]
    parser = configparser.ConfigParser()
    parser.read_string(updated)
    assert parser.get("API", "anthropic_api_key") == "tok%20en"
    assert parser.get("API", "openai_api_key") == "same"
    assert wizard_cli._update_ini_section(
        updated, "API", {"openai_api_key": "same", "anthropic_api_key": "tok%20en"}
    ) == (updated, False, [])
