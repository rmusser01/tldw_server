"""Tracebacks in server logs must not print variable values: they can hold a database password."""
import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
APP = Path(__file__).resolve().parents[2] / "app"


@pytest.mark.parametrize(
    "source",
    [
        "main.py",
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
