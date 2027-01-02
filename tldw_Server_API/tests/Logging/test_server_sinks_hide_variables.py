"""Tracebacks in server logs must not print variable values: they can hold a database password."""
import ast
import subprocess
import sys
from pathlib import Path

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_database_runtime_selection import _runtime_env

pytestmark = pytest.mark.unit
APP = Path(__file__).resolve().parents[2] / "app"


@pytest.mark.parametrize(
    "source",
    [
        "main.py",
        "core/AuthNZ/initialize.py",
        "core/MCP_unified/config.py",
        "core/Ingestion_Media_Processing/MediaWiki/Media_Wiki.py",
    ],
)
def test_every_server_log_sink_turns_variable_values_off(source):
    # Loguru prints the value of every variable on a traceback line unless diagnose=False is passed.
    sinks = [
        call
        for call in ast.walk(ast.parse((APP / source).read_text(encoding="utf-8")))
        if isinstance(call, ast.Call) and ast.unparse(call.func) in {"logger.add", "_ROOT_LOGGER.add", "_base_logger.add"}
    ]

    assert sinks
    assert [
        call.lineno
        for call in sinks
        if not any(kw.arg == "diagnose" and ast.unparse(kw.value) == "False" for kw in call.keywords)
    ] == []


@pytest.mark.parametrize("scheme", ["postgresql", "mysql"])
def test_a_failed_owner_command_does_not_print_the_database_password(tmp_path, scheme):
    env = _runtime_env(tmp_path, f"{scheme}://u:hidden-pw@127.0.0.1:9/x", mode="multi_user")
    result = subprocess.run(
        [sys.executable, "-m", "tldw_Server_API.app.core.AuthNZ.initialize", "--non-interactive"],
        cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 1
    assert "Database setup failed" in output
    assert "Traceback" in output  # The reason stays in the log, without the variable values.
    assert output.count("hidden-pw") == 0
    assert ("neither a SQLite file nor a PostgreSQL URL" in output) == (scheme == "mysql")
    assert [path for path in tmp_path.rglob("*") if "hidden-pw" in str(path)] == []
