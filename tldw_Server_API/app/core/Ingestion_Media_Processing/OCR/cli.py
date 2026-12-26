"""Deadline and failure handling for local, shell-free OCR commands."""

from __future__ import annotations

import os
import signal
import subprocess  # nosec B404 - local OCR providers require a process boundary
from abc import abstractmethod
from contextlib import suppress

from loguru import logger

from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.base import OCRBackend
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.types import OCRResult


def _kill_command(process: subprocess.Popen[str]) -> None:
    """Stop the dedicated session, including children that inherited the capture pipes."""
    if os.name == "posix":
        # If the leader was already reaped (e.g. during KeyboardInterrupt handling in
        # Popen.communicate()), guard against PID reuse before signalling process.pid.
        if getattr(process, "returncode", None) is not None:
            try:
                os.getpgid(process.pid)
            except ProcessLookupError:
                pass
            except OSError:
                return
            else:
                return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError as exc:
            if not isinstance(exc, ProcessLookupError):
                logger.warning("Failed to kill OCR process group ({})", type(exc).__name__)
            if getattr(process, "returncode", None) is None:
                with suppress(OSError):
                    process.kill()
    else:
        if getattr(process, "returncode", None) is not None:
            return
        import psutil

        try:
            with suppress(psutil.Error, OSError):
                for child in psutil.Process(process.pid).children(recursive=True):
                    with suppress(psutil.Error, OSError):
                        child.kill()
        finally:
            with suppress(OSError):
                process.kill()


def run_ocr_command(argv: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
    """Collect the page result, killing the command tree on failure before the page is removed."""
    with subprocess.Popen(  # nosec B603 - provider argv, no shell interpolation
        argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=os.name == "posix"
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except BaseException:
            _kill_command(process)
            raise
        return subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)


def timed_out_page(provider: str, seconds: float, **metadata: str | None) -> OCRResult:
    """Distinguish a timed-out page from blank text without exposing argv or partial output."""
    warning = f"{provider} CLI OCR timed out after {seconds:g}s"
    logger.warning(warning)
    return OCRResult(warnings=[warning], meta={"backend": provider, **metadata})


class TextCommandBackend(OCRBackend):
    """Expose command timeouts as per-page warnings and retain the plain text adapter."""

    @abstractmethod
    def _recognize_page(self, image_bytes: bytes, lang: str | None) -> str:
        """Recognize one page or propagate a command timeout."""

    def ocr_image(self, image_bytes: bytes, lang: str | None = None) -> str:
        return self.ocr_image_structured(image_bytes, lang=lang).text

    def ocr_image_structured(
        self,
        image_bytes: bytes,
        lang: str | None = None,
        output_format: str | None = None,
        prompt_preset: str | None = None,
    ) -> OCRResult:
        try:
            text = self._recognize_page(image_bytes, lang)
        except subprocess.TimeoutExpired as exc:
            return timed_out_page(self.name, exc.timeout, output_format=output_format, prompt_preset=prompt_preset)
        return self._text_result(text, output_format, prompt_preset)
