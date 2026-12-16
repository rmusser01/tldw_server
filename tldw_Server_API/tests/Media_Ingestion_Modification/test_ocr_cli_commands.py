"""Bound local page OCR commands and exercise the actual Dots discovery path."""

from __future__ import annotations

import json
import os
import shlex
import subprocess  # nosec B404 - exercise command timeout handling
import sys
import time
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import cli, registry
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.backends import (
    chatllm_ocr,
    dots_ocr,
    tesseract_cli,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def no_dots(monkeypatch):
    monkeypatch.delenv("DOTS_VLLM_URL", raising=False)
    monkeypatch.delenv("DOTS_OCR_CMD", raising=False)
    find_spec = dots_ocr.importlib.util.find_spec
    monkeypatch.setattr(
        dots_ocr.importlib.util,
        "find_spec",
        lambda name, *a, **kw: None if name == "dots_ocr" else find_spec(name, *a, **kw),
    )


def test_external_dots_cli_is_discoverable_and_receives_one_page_argument(no_dots, tmp_path, monkeypatch):
    script = tmp_path / "fixture provider.py"
    script.write_text(
        "import json, sys, pathlib\n"
        "page = pathlib.Path(sys.argv[2])\n"
        "print('fixture log')\n"
        "print(json.dumps({'text': sys.argv[1] + ' ' + page.read_text()}))\n"
    )
    argument = "two words & literal"
    monkeypatch.setenv("DOTS_OCR_CMD", shlex.join([sys.executable, str(script), argument]))
    assert registry.list_backends()["dots"]["available"]
    backend = registry.get_backend("dots")
    assert backend.ocr_image(b"page bytes") == argument + " page bytes"


@pytest.mark.parametrize("override", ["", "   ", "'unfinished", "missing-ocr-command-404 --foo", "''"])
def test_malformed_or_unavailable_override_does_not_run(no_dots, monkeypatch, override):
    monkeypatch.setenv("DOTS_OCR_CMD", override)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: pytest.fail("unexpected command"))
    assert registry.get_backend("dots") is None
    assert dots_ocr.DotsOCRBackend().ocr_image(b"x") == ""


def test_remote_wins_and_invalid_override_falls_back_to_installed_parser(no_dots, monkeypatch):
    monkeypatch.setenv("DOTS_OCR_CMD", "'broken")
    monkeypatch.setenv("DOTS_VLLM_URL", "http://localhost:1")
    monkeypatch.setattr(dots_ocr, "_ocr_via_vllm", lambda *_: "remote")
    assert registry.get_backend("dots").ocr_image(b"x") == "remote"
    monkeypatch.delenv("DOTS_VLLM_URL")
    monkeypatch.setattr(dots_ocr.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setenv("DOTS_OCR_PROMPT", "fixture prompt")
    backend = registry.get_backend("dots")
    expected = [sys.executable, "-m", "dots_ocr.parser", "page", "--prompt", "fixture prompt"]
    assert backend._build_command("page") == expected
    monkeypatch.delenv("DOTS_OCR_CMD")
    assert registry.get_backend("dots")._build_command("page") == expected


def _configure(monkeypatch, name):
    if name == "tesseract":
        return tesseract_cli.TesseractCLIBackend()
    if name == "dots":
        monkeypatch.setenv("DOTS_OCR_CMD", shlex.join([sys.executable, "two words"]))
        return dots_ocr.DotsOCRBackend()
    monkeypatch.setenv("CHATLLM_OCR_MODE", "cli")
    monkeypatch.setenv("CHATLLM_OCR_CLI_BINARY", "chatllm")
    monkeypatch.setenv("CHATLLM_OCR_CLI_ARGS_JSON", json.dumps(["ocr", "{image_path}"]))
    return chatllm_ocr.ChatLLMOCRBackend()


@pytest.mark.parametrize("name", ["tesseract", "dots", "chatllm"])
def test_page_timeout_is_sanitized_cleans_up_and_next_page_succeeds(no_dots, monkeypatch, name):
    backend = _configure(monkeypatch, name)
    monkeypatch.setenv(f"{name.upper()}_OCR_TIMEOUT_SEC", "2.5")
    pages = []

    class Command:
        returncode = 0

        def __init__(self, argv, **opts):
            self.args = argv
            assert not opts.get("shell")
            if name == "tesseract":
                assert argv[0] == name and argv[2:] == ["stdout", "-l", "fra"]
                page = Path(argv[1])
            else:
                expected = [sys.executable, "two words"] if name == "dots" else ["chatllm", "ocr"]
                assert argv[:-1] == expected
                page = Path(argv[-1])
            assert page.read_bytes() == b"image"
            pages.append(page)

        def communicate(self, *, timeout):
            assert timeout == 2.5
            if len(pages) == 1:
                raise subprocess.TimeoutExpired(["private argument"], timeout, output=b"private output")
            return "ok", ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(subprocess, "Popen", Command)
    terminated = []
    monkeypatch.setattr(cli, "_kill_command", terminated.append)
    result = backend.ocr_image_structured(b"image", lang="fra")
    assert not result.text
    assert len(terminated) == 1
    [warning] = result.warnings
    assert name in warning.lower() and "timed out" in warning and "private" not in warning
    assert not pages[0].exists()
    assert backend.ocr_image(b"image", lang="fra") == "ok"
    assert not pages[1].exists()


@pytest.mark.parametrize("invalid", ["0", "-1", "nan", "inf", "1e500", "bad", " "])
def test_invalid_cli_deadlines_stay_bounded(invalid):
    from tldw_Server_API.app.core.config_sections.ocr import ocr_cli_timeout

    assert ocr_cli_timeout("tesseract", {"TESSERACT_OCR_TIMEOUT_SEC": invalid}) == 60


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
def test_dots_timeout_stops_descendant_and_removes_page(no_dots, tmp_path, monkeypatch):
    import psutil

    script = tmp_path / "parent.py"
    report = tmp_path / "report"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid) + '\\n' + sys.argv[2])\n"
        "time.sleep(10)\n"
    )
    monkeypatch.setenv("DOTS_OCR_CMD", shlex.join([sys.executable, str(script), str(report)]))
    monkeypatch.setenv("DOTS_OCR_TIMEOUT_SEC", "1")
    started = time.monotonic()
    assert dots_ocr.DotsOCRBackend().ocr_image(b"x") == ""
    assert time.monotonic() - started < 5
    pid, page = report.read_text().splitlines()
    assert not Path(page).exists()
    try:
        assert psutil.Process(int(pid)).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable fixture")
def test_executable_outside_path_is_selected_without_remote_or_package(no_dots, monkeypatch, tmp_path):
    script = tmp_path / "my external ocr"
    script.write_text('#!/bin/sh\ncat "$1"\n')
    script.chmod(0o700)
    monkeypatch.setenv("DOTS_OCR_CMD", shlex.quote(str(script)))
    backend = registry.get_backend("dots")
    assert backend is not None
    assert backend.ocr_image(b"external fixture") == "external fixture"
    script.chmod(0o600)
    assert registry.get_backend("dots") is None


def test_pdf_preserves_other_pages_and_reports_which_page_timed_out(tmp_path, monkeypatch):
    import pymupdf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import _ocr_pdf_pages

    path = tmp_path / "document.pdf"
    with pymupdf.open() as doc:
        doc.new_page()
        doc.new_page()
        doc.save(path)
    tries = iter([True, False])

    def run(cmd, *, timeout):
        if next(tries):
            raise subprocess.TimeoutExpired(cmd, timeout)
        return subprocess.CompletedProcess(cmd, 0, stdout="second page")

    monkeypatch.setattr(tesseract_cli, "run_ocr_command", run)
    text, total, recognized, pages = _ocr_pdf_pages(
        str(path), "eng", 72, tesseract_cli.TesseractCLIBackend(), per_page_check=False, output_format="json"
    )
    assert (total, recognized) == (2, 1)
    assert "second page" in text
    assert "timed out" in pages[0]["warnings"][0]
    assert "json" in pages[1]["warnings"][0] and "timed out" not in pages[1]["warnings"][0]


def test_failed_remote_uses_override_before_installed_module(no_dots, monkeypatch):
    def offline(*args):
        raise ConnectionError("fixture offline")

    monkeypatch.setenv("DOTS_VLLM_URL", "http://localhost:1")
    monkeypatch.setenv("DOTS_OCR_CMD", shlex.join([sys.executable, "-m", "dots_ocr.parser"]))
    monkeypatch.setattr(dots_ocr, "_ocr_via_vllm", offline)
    monkeypatch.setattr(dots_ocr.importlib.util, "find_spec", lambda name: object())

    def run(cmd, *, timeout):
        assert cmd[:-1] == [sys.executable, "-m", "dots_ocr.parser"]
        assert Path(cmd[-1]).read_bytes() == b"page"
        return subprocess.CompletedProcess(cmd, 0, stdout='{"text":"override"}')

    monkeypatch.setattr(dots_ocr, "run_ocr_command", run)
    assert registry.get_backend("dots").ocr_image(b"page") == "override"


@pytest.mark.asyncio
@pytest.mark.parametrize("output_format", ["text", "json"])
async def test_workflow_can_report_a_command_timeout_without_private_output(
    monkeypatch, tmp_path, output_format
):
    from tldw_Server_API.app.core.Workflows.adapters import run_ocr_adapter

    monkeypatch.delenv("TEST_MODE", raising=False)
    monkeypatch.delenv("TLDW_TEST_MODE", raising=False)
    monkeypatch.setenv("WORKFLOWS_FILE_BASE_DIR", str(tmp_path))
    monkeypatch.setattr(tesseract_cli.shutil, "which", lambda _: sys.executable)
    image = tmp_path / "private.png"
    image.write_bytes(b"page")

    def expire(cmd, *, timeout):
        raise subprocess.TimeoutExpired(cmd, timeout, output=b"private output")

    monkeypatch.setattr(tesseract_cli, "run_ocr_command", expire)
    result = await run_ocr_adapter(
        {"image_uri": image.as_uri(), "backend": "tesseract", "output_format": output_format}, {}
    )
    [warning] = result["warnings"]
    assert not result["text"]
    assert "timed out" in warning and "private" not in warning
