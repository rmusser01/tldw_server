from __future__ import annotations

import shutil
import tempfile

from tldw_Server_API.app.core.config_sections.ocr import ocr_cli_timeout
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.cli import TextCommandBackend, run_ocr_command


class TesseractCLIBackend(TextCommandBackend):
    """
    OCR backend that shells out to the `tesseract` CLI if installed.

    Pros: no heavy Python deps; uses system-installed Tesseract.
    Cons: requires `tesseract` binary to be present on PATH.
    """

    name = "tesseract"

    @classmethod
    def available(cls) -> bool:
        return shutil.which("tesseract") is not None

    def _recognize_page(self, image_bytes: bytes, lang: str | None = None) -> str:
        lang = lang or "eng"
        # Write bytes to a temp PNG and call: tesseract input.png stdout -l <lang>
        with tempfile.NamedTemporaryFile(suffix=".png", delete_on_close=False) as img_tmp:
            img_tmp.write(image_bytes)
            img_tmp.close()

            cmd = ["tesseract", img_tmp.name, "stdout", "-l", lang]
            # Tesseract can emit useful stdout even on a non-zero exit.
            proc = run_ocr_command(cmd, timeout=ocr_cli_timeout("tesseract"))
            return proc.stdout or ""
