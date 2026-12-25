import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from mcp_unified.lsp import (
    LspLocationsResult,
    LspPosition,
    LspRange,
    LspRuntimeConfig,
    LspToolError,
    filter_lsp_result_paths,
)
from mcp_unified.lsp.backends import (
    CodeActionsRequest,
    DiagnosticsRequest,
    DocumentSymbolsRequest,
    FormatPreviewRequest,
    PositionRequest,
)
from mcp_unified.lsp.executables import LspExecutableResolver
from mcp_unified.lsp.pylsp import (
    PylspLspBackend,
    _locations,
    _read_workspace_text,
    _relative_path_from_uri,
    _uri_for_path,
    _workspace_symbols,
)
from mcp_unified.lsp.ruff import RuffLspBackend

pytestmark = pytest.mark.integration

FAKE_SERVER = Path(__file__).parent / "fixtures" / "fake_lsp_stdio_server.py"


def _write_executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_resolver_prefers_explicit_backend_command(tmp_path: Path):
    ruff = _write_executable(tmp_path / "ruff")
    resolver = LspExecutableResolver(workspace_root=tmp_path, explicit_commands={"ruff": [str(ruff), "server"]})

    resolved = resolver.resolve("ruff")

    assert resolved.available is True
    assert resolved.source == "explicit"
    assert resolved.argv == (str(ruff), "server")


def test_resolver_appends_ruff_server_subcommand_for_single_executable_override(tmp_path: Path):
    ruff = _write_executable(tmp_path / "ruff")
    resolver = LspExecutableResolver(workspace_root=tmp_path, explicit_commands={"ruff": [str(ruff)]})

    resolved = resolver.resolve("ruff")

    assert resolved.available is True
    assert resolved.source == "explicit"
    assert resolved.argv == (str(ruff), "server")


def test_resolver_discovers_project_virtualenv_executable(tmp_path: Path):
    bin_dir = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    bin_dir.mkdir(parents=True)
    pylsp = _write_executable(bin_dir / "pylsp")
    resolver = LspExecutableResolver(workspace_root=tmp_path, path_env="")

    resolved = resolver.resolve("pylsp")

    assert resolved.available is True
    assert resolved.source == "venv"
    assert resolved.argv == (str(pylsp),)


def test_resolver_discovers_path_executable(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Windows only finds names on PATH that have an executable extension.
    ruff = _write_executable(bin_dir / ("ruff.exe" if os.name == "nt" else "ruff"))
    resolver = LspExecutableResolver(workspace_root=tmp_path, path_env=str(bin_dir))

    resolved = resolver.resolve("ruff")

    assert resolved.available is True
    assert resolved.source == "path"
    # As paths, because Windows returns the extension in the case PATHEXT uses.
    assert Path(resolved.argv[0]) == ruff
    assert resolved.argv[1:] == ("server",)


def test_resolver_reports_missing_backend_without_raising(tmp_path: Path):
    resolver = LspExecutableResolver(workspace_root=tmp_path, path_env="")

    resolved = resolver.resolve("ruff")

    assert resolved.available is False
    assert resolved.reason_code == "backend_missing"
    assert "pip install" in resolved.install_hint


@pytest.mark.parametrize(
    "command",
    [
        "ruff server",
        ["npx", "ruff"],
        ["docker", "exec", "ruff"],
        ["devbox", "run", "ruff"],
    ],
)
def test_resolver_rejects_shell_strings_and_wrappers(tmp_path: Path, command: object):
    resolver = LspExecutableResolver(workspace_root=tmp_path, explicit_commands={"ruff": command})

    with pytest.raises(LspToolError) as exc:
        resolver.resolve("ruff")

    assert exc.value.reason_code == "config_error"


def test_resolver_rejects_non_executable_paths(tmp_path: Path):
    ruff = tmp_path / "ruff"
    if os.name != "nt":  # Windows has no execute bit, so there only a missing file is not executable.
        ruff.write_text("#!/bin/sh\n", encoding="utf-8")
    resolver = LspExecutableResolver(workspace_root=tmp_path, explicit_commands={"ruff": [str(ruff), "server"]})

    with pytest.raises(LspToolError) as exc:
        resolver.resolve("ruff")

    assert exc.value.reason_code == "config_error"


def test_lsp_workspace_file_read_rejects_path_escape(tmp_path: Path):
    outside = tmp_path.parent / "outside.py"
    outside.write_text("SECRET = True\n", encoding="utf-8")

    with pytest.raises(LspToolError) as exc:
        _read_workspace_text(tmp_path, "../outside.py")

    assert exc.value.reason_code == "invalid_path"


def test_lsp_workspace_uri_rejects_absolute_path_escape(tmp_path: Path):
    outside = tmp_path.parent / "outside.py"
    outside.write_text("SECRET = True\n", encoding="utf-8")

    with pytest.raises(LspToolError) as exc:
        _uri_for_path(tmp_path, str(outside))

    assert exc.value.reason_code == "invalid_path"


def test_relative_path_from_uri_rejects_out_of_workspace_and_non_file_schemes(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    inside = workspace / "pkg" / "my app.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = True\n", encoding="utf-8")

    assert _relative_path_from_uri(inside.as_uri(), workspace) == "pkg/my app.py"
    assert _relative_path_from_uri(outside.as_uri(), workspace) is None
    assert _relative_path_from_uri("http://example.com/pkg/app.py", workspace) is None
    assert _relative_path_from_uri("untitled:Untitled-1", workspace) is None
    assert _relative_path_from_uri("file://evil.example/etc/passwd", workspace) is None


def test_locations_and_workspace_symbols_drop_out_of_workspace_uris_and_count_filtered(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    inside = workspace / "src" / "app.py"
    inside.parent.mkdir(parents=True)
    inside.write_text("def target(): pass\n", encoding="utf-8")
    outside = tmp_path / "secret.py"
    outside.write_text("TOKEN = 'x'\n", encoding="utf-8")
    sample_range = {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 5}}

    locations, dropped = _locations(
        [
            {"uri": inside.as_uri(), "range": sample_range},
            {"uri": outside.as_uri(), "range": sample_range},
            {"uri": "http://example.com/secret.py", "range": sample_range},
        ],
        workspace,
    )
    assert [loc.path for loc in locations] == ["src/app.py"]
    assert dropped == 2

    filtered = filter_lsp_result_paths(
        LspLocationsResult(locations=tuple(locations), filtered_count=dropped),
        is_path_allowed=lambda path: path == "src/other.py",
    )
    assert isinstance(filtered, LspLocationsResult)
    assert filtered.locations == ()
    assert filtered.filtered_count == 3

    symbols, sym_dropped = _workspace_symbols(
        [
            {"name": "target", "kind": 12, "location": {"uri": inside.as_uri(), "range": sample_range}},
            {"name": "TOKEN", "kind": 14, "location": {"uri": outside.as_uri(), "range": sample_range}},
        ],
        workspace,
    )
    assert [sym.name for sym in symbols] == ["target"]
    assert sym_dropped == 1


async def test_ruff_diagnostics_ignores_stale_cross_file_and_old_version_notifications(tmp_path: Path):
    (tmp_path / "a.py").write_text("x=1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y=2\n", encoding="utf-8")
    backend = RuffLspBackend(
        workspace_root=tmp_path,
        argv=(sys.executable, str(FAKE_SERVER)),
    )
    try:
        # format_preview("a.py") causes fake server to emit publishDiagnostics for a.py
        await backend.format_preview(FormatPreviewRequest(file_path="a.py"))
        b_diags = await backend.diagnostics(DiagnosticsRequest(file_path="b.py"))
        a_diags = await backend.diagnostics(DiagnosticsRequest(file_path="a.py"))
    finally:
        await backend.close()

    assert len(b_diags.diagnostics) == 1
    assert b_diags.diagnostics[0].path == "b.py"
    assert "b.py" in b_diags.diagnostics[0].message
    assert "a.py" not in b_diags.diagnostics[0].message

    # Second open of a.py emits a stale v1 diagnostic before v2; backend must return v2 only.
    assert len(a_diags.diagnostics) == 1
    assert a_diags.diagnostics[0].code == "F401"
    assert "v2" in a_diags.diagnostics[0].message


async def test_ruff_code_actions_honors_include_text_edits_and_max_preview_bytes(tmp_path: Path):
    (tmp_path / "action.py").write_text("import os\nprint('ok')\n", encoding="utf-8")
    backend = RuffLspBackend(
        workspace_root=tmp_path,
        argv=(sys.executable, str(FAKE_SERVER)),
    )
    bounded_backend = RuffLspBackend(
        workspace_root=tmp_path,
        argv=(sys.executable, str(FAKE_SERVER)),
        config=LspRuntimeConfig(max_preview_bytes=12),
    )
    try:
        without_edits = await backend.code_actions(CodeActionsRequest(file_path="action.py", include_text_edits=False))
        with_edits = await backend.code_actions(CodeActionsRequest(file_path="action.py", include_text_edits=True))
        bounded = await bounded_backend.code_actions(CodeActionsRequest(file_path="action.py", include_text_edits=True))
    finally:
        await backend.close()
        await bounded_backend.close()

    assert len(without_edits.actions) == 1
    assert without_edits.actions[0].edits == ()
    assert "--- action.py" in str(without_edits.actions[0].data.get("preview", ""))
    assert without_edits.truncated is False

    assert len(with_edits.actions) == 1
    assert len(with_edits.actions[0].edits) == 1
    assert with_edits.actions[0].edits[0].new_text == "# cleaned\n"

    assert bounded.truncated is True
    assert len(str(bounded.actions[0].data.get("preview", "")).encode("utf-8")) <= 12


async def test_backends_close_client_on_initialize_failure_and_detect_crash_in_status(tmp_path: Path):
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    failing_ruff = RuffLspBackend(
        workspace_root=tmp_path,
        argv=(sys.executable, str(FAKE_SERVER), str(tmp_path / "trace.json"), "--fail-initialize"),
    )
    with pytest.raises(LspToolError) as exc:
        await failing_ruff.format_preview(FormatPreviewRequest(file_path="app.py"))
    assert exc.value.reason_code == "backend_unhealthy"
    assert failing_ruff._client is None
    assert failing_ruff._initialized is False

    crashing_pylsp = PylspLspBackend(
        workspace_root=tmp_path,
        argv=(sys.executable, str(FAKE_SERVER)),
    )
    try:
        await crashing_pylsp._ensure_initialized()
        with pytest.raises(LspToolError):
            await crashing_pylsp._request("test/crash")
        status = await crashing_pylsp.status()
    finally:
        await crashing_pylsp.close()

    assert status.healthy is False
    assert crashing_pylsp._initialized is False


def _real_backend_argv(backend_id: str, tmp_path: Path) -> tuple[str, ...]:
    if os.getenv("TLDW_MCP_LSP_REAL_BACKENDS") != "1":
        pytest.skip("set TLDW_MCP_LSP_REAL_BACKENDS=1 to run real LSP backend tests")
    resolved = LspExecutableResolver(workspace_root=tmp_path).resolve(backend_id)
    if not resolved.available:
        pytest.skip(f"{backend_id} executable is not available")
    return resolved.argv


async def test_real_ruff_diagnostics_detects_lint_issue(tmp_path: Path):
    argv = _real_backend_argv("ruff", tmp_path)
    source = tmp_path / "bad.py"
    source.write_text("import os\n\nprint('x')\n", encoding="utf-8")
    backend = RuffLspBackend(workspace_root=tmp_path, argv=argv)
    try:
        result = await backend.diagnostics(DiagnosticsRequest(file_path="bad.py"))
    finally:
        await backend.close()

    assert any(diagnostic.code in {"F401", "unused-import"} for diagnostic in result.diagnostics)


async def test_real_ruff_format_preview_returns_unified_diff_without_default_text_edits(tmp_path: Path):
    argv = _real_backend_argv("ruff", tmp_path)
    source = tmp_path / "format_me.py"
    source.write_text("x=1\n", encoding="utf-8")
    backend = RuffLspBackend(workspace_root=tmp_path, argv=argv)
    try:
        result = await backend.format_preview(FormatPreviewRequest(file_path="format_me.py"))
        with_edits = await backend.format_preview(
            FormatPreviewRequest(file_path="format_me.py", include_text_edits=True)
        )
    finally:
        await backend.close()

    assert result.preview and "--- format_me.py" in result.preview
    assert result.text_edits == ()
    assert with_edits.text_edits


async def test_real_ruff_code_actions_reject_opaque_command_actions(tmp_path: Path):
    argv = _real_backend_argv("ruff", tmp_path)
    source = tmp_path / "action.py"
    source.write_text("import os\n", encoding="utf-8")
    backend = RuffLspBackend(workspace_root=tmp_path, argv=argv)
    try:
        try:
            result = await backend.code_actions(
                CodeActionsRequest(
                    file_path="action.py",
                    range=LspRange(start=LspPosition(0, 0), end=LspPosition(0, 9)),
                )
            )
        except LspToolError as exc:
            assert exc.reason_code == "unsupported_action_shape"
        else:
            assert result.actions
    finally:
        await backend.close()


async def test_real_pylsp_document_symbols_returns_python_symbols(tmp_path: Path):
    if shutil.which("pylsp") is None:
        pytest.skip("pylsp executable is not available")
    argv = _real_backend_argv("pylsp", tmp_path)
    source = tmp_path / "symbols.py"
    source.write_text("class Widget:\n    pass\n\ndef build():\n    return Widget()\n", encoding="utf-8")
    backend = PylspLspBackend(workspace_root=tmp_path, argv=argv)
    try:
        result = await backend.document_symbols(DocumentSymbolsRequest(file_path="symbols.py"))
    finally:
        await backend.close()

    assert {symbol.name for symbol in result.symbols} >= {"Widget", "build"}


async def test_real_pylsp_definition_resolves_local_function(tmp_path: Path):
    if shutil.which("pylsp") is None:
        pytest.skip("pylsp executable is not available")
    argv = _real_backend_argv("pylsp", tmp_path)
    source = tmp_path / "defs.py"
    source.write_text("def target():\n    return 1\n\nvalue = target()\n", encoding="utf-8")
    backend = PylspLspBackend(workspace_root=tmp_path, argv=argv)
    try:
        result = await backend.definition(PositionRequest(file_path="defs.py", position=LspPosition(3, 9)))
    finally:
        await backend.close()

    assert any(location.path == "defs.py" for location in result.locations)
