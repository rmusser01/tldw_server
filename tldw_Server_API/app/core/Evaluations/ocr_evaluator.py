from __future__ import annotations

import asyncio as _asyncio
import os
from dataclasses import dataclass
from threading import Event
from typing import Any

from loguru import logger


def _levenshtein(seq_a: list[str], seq_b: list[str]) -> int:
    """Compute Levenshtein edit distance between two token sequences."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    # initialize matrix
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    # compute distances
    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            bj = seq_b[j - 1]
            cost = 0 if ai == bj else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )
    return dp[n][m]


def char_error_rate(hyp: str, ref: str) -> float:
    """Character Error Rate (CER) using Levenshtein distance over characters."""
    hyp_chars = list(hyp or "")
    ref_chars = list(ref or "")
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    dist = _levenshtein(hyp_chars, ref_chars)
    return dist / max(1, len(ref_chars))


def word_error_rate(hyp: str, ref: str) -> float:
    """Word Error Rate (WER) using Levenshtein distance over whitespace tokens."""
    hyp_toks = (hyp or "").split()
    ref_toks = (ref or "").split()
    if not ref_toks:
        return 0.0 if not hyp_toks else 1.0
    dist = _levenshtein(hyp_toks, ref_toks)
    return dist / max(1, len(ref_toks))


@dataclass
class OCREvalItem:
    id: str
    # Source can be a PDF path or bytes, or pre-extracted text for offline testing
    pdf_path: str | None = None
    pdf_bytes: bytes | None = None
    extracted_text: str | None = None
    ground_truth_text: str | None = None


def _build_process_pdf_kwargs(
    *,
    item: OCREvalItem,
    lang: str,
    dpi: int,
    output_format: str | None,
    prompt_preset: str | None,
    ocr_options: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble consistent ``process_pdf`` kwargs for evaluator fallback paths."""
    return {
        "file_input": item.pdf_bytes if item.pdf_bytes is not None else item.pdf_path,
        "filename": item.id + (".pdf" if not str(item.id).endswith(".pdf") else ""),
        "parser": "pymupdf4llm",
        "enable_ocr": True,
        "ocr_backend": (ocr_options or {}).get("ocr_backend"),
        "ocr_lang": lang,
        "ocr_dpi": dpi,
        "ocr_mode": (ocr_options or {}).get("ocr_mode", "fallback"),
        "ocr_min_page_text_chars": int((ocr_options or {}).get("ocr_min_page_text_chars", 40)),
        "ocr_output_format": output_format,
        "ocr_prompt_preset": prompt_preset,
        "perform_chunking": False,
        "perform_analysis": False,
        "keywords": [],
    }


async def _run_process_pdf_fallback(
    *,
    process_pdf: Any,
    item: OCREvalItem,
    lang: str,
    dpi: int,
    output_format: str | None,
    prompt_preset: str | None,
    ocr_options: dict[str, Any] | None,
    require_page_slices: bool = False,
) -> tuple[str, dict[str, Any], list[str]]:
    """Run ``process_pdf`` off-thread and normalize OCR details for evaluation."""
    out = await _asyncio.to_thread(
        process_pdf,
        **_build_process_pdf_kwargs(
            item=item,
            lang=lang,
            dpi=dpi,
            output_format=output_format,
            prompt_preset=prompt_preset,
            ocr_options=ocr_options,
        ),
    )
    hyp_text = str((out or {}).get("content") or "")
    ocr_details = (out or {}).get("analysis_details", {}).get("ocr") or {}
    normalized_ocr_details = dict(ocr_details) if isinstance(ocr_details, dict) else {}
    page_texts: list[str] = []
    structured = normalized_ocr_details.get("structured")
    pages = structured.get("pages") if isinstance(structured, dict) else None

    if isinstance(pages, list) and pages:
        page_texts = [
            str(page.get("text") or "")
            for page in pages
            if isinstance(page, dict)
        ]
    elif require_page_slices:
        normalized_ocr_details["supports_per_page_metrics"] = False
        warnings = list(normalized_ocr_details.get("warnings") or [])
        warnings.append("MinerU output did not include page slices")
        normalized_ocr_details["warnings"] = warnings

    return hyp_text, normalized_ocr_details, page_texts


def _evaluate_direct_pdf(
    item: OCREvalItem,
    backend: Any,
    lang: str,
    dpi: int,
    output_format: str | None,
    prompt_preset: str | None,
    cancelled: Event,
) -> tuple[str, dict[str, Any], list[str]]:
    """Read, rasterize and recognize a document on a background thread."""
    import pymupdf

    from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.page_ocr import process_ocr_pages

    def checkpoint() -> None:
        if cancelled.is_set():
            raise _asyncio.CancelledError

    def recognize(image: bytes) -> Any:
        if output_format or prompt_preset:
            try:
                return backend.ocr_image_structured(image, lang, output_format, prompt_preset)
            except TypeError:
                checkpoint()
                return backend.ocr_image_structured(image, lang)
        return backend.ocr_image(image, lang)

    def record(page_number: int, result: Any) -> None:
        if output_format or prompt_preset:
            text = getattr(result, "text", None)
            if text is None and isinstance(result, dict):
                text = result.get("text")
            if text is None and isinstance(result, tuple) and len(result) == 2:
                text = result[0]
            if text is not None:
                result = text
        page_texts[page_number - 1] = result or ""

    try:
        concurrency = max(1, int(os.getenv("OCR_PAGE_CONCURRENCY") or "1"))
    except ValueError:
        concurrency = 1
    if item.pdf_bytes is not None:
        doc = pymupdf.open(stream=item.pdf_bytes, filetype="pdf")
    else:
        doc = pymupdf.open(item.pdf_path)
    with doc as document:
        page_texts = [""] * len(document)
        process_ocr_pages(
            document, dpi=dpi, concurrency=concurrency, recognize=recognize, record=record, checkpoint=checkpoint,
        )
    details = {
        "backend": getattr(backend, "name", type(backend).__name__),
        "dpi": dpi,
        "lang": lang,
        "total_pages": len(page_texts),
        "ocr_pages": sum(bool(text.strip()) for text in page_texts),
        "page_concurrency": concurrency,
    }
    try:
        if callable(getattr(backend, "describe", None)):
            extra = backend.describe()
            if isinstance(extra, dict):
                details.update(extra)
    except Exception as exc:
        logger.debug("OCR evaluator backend describe() failed; continuing", exc_info=exc)
    return "\n".join(page_texts), details, page_texts


class OCREvaluator:
    """
    Evaluate OCR effectiveness by comparing extracted text to ground-truth.

    Supports:
      - CER (character error rate)
      - WER (word error rate)
      - Coverage (|hyp| / |ref|)
      - Page coverage (when available from PDF processing)
    """

    def __init__(self) -> None:
        # Ensure a default event loop exists for environments where tests call
        # asyncio.get_event_loop().run_until_complete without prior loop setup (e.g., Python 3.13)
        # Prefer get_running_loop (Py3.7+) to avoid deprecation warnings
        try:
            _asyncio.get_running_loop()
        except RuntimeError:
            loop = _asyncio.new_event_loop()
            _asyncio.set_event_loop(loop)

    async def evaluate(
        self,
        items: list[dict[str, Any]],
        metrics: list[str] | None = None,
        ocr_options: dict[str, Any] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """
        Evaluate OCR performance for a batch of items.

        Each item may include:
          - id: str
          - pdf_path: str | pdf_bytes: bytes | extracted_text: str
          - ground_truth_text: str (required for CER/WER/coverage)

        ocr_options forwarded to PDF processing when pdf_path/bytes provided:
          enable_ocr (bool), ocr_backend, ocr_lang, ocr_dpi, ocr_mode, ocr_min_page_text_chars
        """
        want = {m.lower() for m in (metrics or ["cer", "wer", "coverage", "page_coverage"])}

        results: list[dict[str, Any]] = []
        macro = {
            "cer": [],
            "wer": [],
            "coverage": [],
            "page_coverage": [],
        }

        # Lazy import to avoid heavy imports when unused

        from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.registry import get_backend as get_ocr_backend
        from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import process_pdf

        for raw in items:
            item = OCREvalItem(
                id=str(raw.get("id", raw.get("name", len(results)))),
                pdf_path=raw.get("pdf_path"),
                pdf_bytes=raw.get("pdf_bytes"),
                extracted_text=raw.get("extracted_text"),
                ground_truth_text=raw.get("ground_truth_text"),
            )

            per: dict[str, Any] = {"id": item.id}
            ocr_info: dict[str, Any] = {}

            # Determine hypothesis text
            hyp_text: str = item.extracted_text or ""
            page_texts: list[str] = []
            if not hyp_text:
                if item.pdf_path or item.pdf_bytes:
                    try:
                        # Prefer direct per-page OCR for detailed metrics
                        lang = (ocr_options or {}).get("ocr_lang", "eng")
                        dpi = int((ocr_options or {}).get("ocr_dpi", 300))
                        output_format = (ocr_options or {}).get("ocr_output_format")
                        prompt_preset = (ocr_options or {}).get("ocr_prompt_preset")
                        requested_backend = str((ocr_options or {}).get("ocr_backend") or "").strip().lower()
                        if requested_backend == "mineru":
                            hyp_text, ocr_details, page_texts = await _run_process_pdf_fallback(
                                process_pdf=process_pdf,
                                item=item,
                                lang=lang,
                                dpi=dpi,
                                output_format=output_format,
                                prompt_preset=prompt_preset,
                                ocr_options=ocr_options,
                                require_page_slices=True,
                            )
                            if ocr_details:
                                ocr_info.update(ocr_details)
                        else:
                            backend = get_ocr_backend((ocr_options or {}).get("ocr_backend"))
                            if backend is None:
                                logger.warning("No OCR backend available; falling back to PDF processor content")
                                hyp_text, ocr_details, _ = await _run_process_pdf_fallback(
                                    process_pdf=process_pdf,
                                    item=item,
                                    lang=lang,
                                    dpi=dpi,
                                    output_format=output_format,
                                    prompt_preset=prompt_preset,
                                    ocr_options=ocr_options,
                                )
                                if ocr_details:
                                    ocr_info.update(ocr_details)
                            else:
                                cancelled = Event()
                                try:
                                    hyp_text, ocr_info, page_texts = await _asyncio.to_thread(
                                        _evaluate_direct_pdf, item, backend, lang, dpi,
                                        output_format, prompt_preset, cancelled,
                                    )
                                finally:
                                    # Running provider calls can finish, but a cancelled evaluation must stop rendering.
                                    cancelled.set()
                    except Exception as e:
                        logger.error(f"OCR eval PDF per-page processing failed for {item.id}: {e}")
                        hyp_text = ""

            ref_text = item.ground_truth_text or ""

            # Normalize whitespace for fair comparison
            norm_hyp = " ".join(hyp_text.split())
            norm_ref = " ".join(ref_text.split())

            if "cer" in want:
                cer_v = char_error_rate(norm_hyp, norm_ref)
                per["cer"] = cer_v
                macro["cer"].append(cer_v)

            if "wer" in want:
                wer_v = word_error_rate(norm_hyp, norm_ref)
                per["wer"] = wer_v
                macro["wer"].append(wer_v)

            if "coverage" in want:
                cov = (len(norm_hyp) / max(1, len(norm_ref))) if norm_ref else (1.0 if norm_hyp == "" else 0.0)
                per["coverage"] = min(1.0, cov)
                macro["coverage"].append(per["coverage"])

            if "page_coverage" in want:
                # Use analysis_details if available
                if ocr_info and "total_pages" in ocr_info:
                    tp = max(1, int(ocr_info.get("total_pages") or 1))
                    op = int(ocr_info.get("ocr_pages") or 0)
                    pc = max(0.0, min(1.0, op / tp))
                    per["page_coverage"] = pc
                    macro["page_coverage"].append(pc)
                else:
                    per["page_coverage"] = None

            # Per-page metrics if we have page_texts and ground_truth_pages
            gt_pages = raw.get("ground_truth_pages")
            if isinstance(gt_pages, list) and page_texts:
                per_page_metrics = []
                for idx, ptext in enumerate(page_texts[:len(gt_pages)]):
                    hyp_p = " ".join((ptext or "").split())
                    ref_p = " ".join((gt_pages[idx] or "").split())
                    cer_p = char_error_rate(hyp_p, ref_p)
                    wer_p = word_error_rate(hyp_p, ref_p)
                    cov_p = (len(hyp_p) / max(1, len(ref_p))) if ref_p else (1.0 if hyp_p == "" else 0.0)
                    page_entry = {
                        "page": idx + 1,
                        "cer": cer_p,
                        "wer": wer_p,
                        "coverage": cov_p,
                        "hyp_len": len(hyp_p),
                        "gt_len": len(ref_p),
                    }
                    # Page-level thresholds
                    if thresholds:
                        pf = []
                        if "max_cer" in thresholds and cer_p is not None and cer_p > float(thresholds["max_cer"]):
                            pf.append(f"cer>{thresholds['max_cer']}")
                        if "max_wer" in thresholds and wer_p is not None and wer_p > float(thresholds["max_wer"]):
                            pf.append(f"wer>{thresholds['max_wer']}")
                        if "min_coverage" in thresholds and cov_p is not None and cov_p < float(thresholds["min_coverage"]):
                            pf.append(f"coverage<{thresholds['min_coverage']}")
                        page_entry["passed"] = len(pf) == 0
                        if pf:
                            page_entry["failed_reasons"] = pf
                    per_page_metrics.append(page_entry)
                per["per_page_metrics"] = per_page_metrics
                # Aggregate page-level pass rate
                if thresholds:
                    total_pages_scored = len(per_page_metrics)
                    if total_pages_scored:
                        per["per_page_pass_rate"] = sum(1 for m in per_page_metrics if m.get("passed") is True) / total_pages_scored

            if ocr_info:
                per["ocr_details"] = ocr_info

            # Threshold-based pass/fail
            passed = None
            failed_reasons: list[str] = []
            if thresholds:
                if "max_cer" in thresholds and "cer" in per and per["cer"] is not None:
                    if per["cer"] > float(thresholds["max_cer"]):
                        failed_reasons.append(f"cer>{thresholds['max_cer']}")
                if "max_wer" in thresholds and "wer" in per and per["wer"] is not None:
                    if per["wer"] > float(thresholds["max_wer"]):
                        failed_reasons.append(f"wer>{thresholds['max_wer']}")
                if "min_coverage" in thresholds and "coverage" in per and per["coverage"] is not None:
                    if per["coverage"] < float(thresholds["min_coverage"]):
                        failed_reasons.append(f"coverage<{thresholds['min_coverage']}")
                if "min_page_coverage" in thresholds and "page_coverage" in per and per["page_coverage"] is not None:
                    if per["page_coverage"] < float(thresholds["min_page_coverage"]):
                        failed_reasons.append(f"page_coverage<{thresholds['min_page_coverage']}")
                passed = len(failed_reasons) == 0
                per["passed"] = passed
                if failed_reasons:
                    per["failed_reasons"] = failed_reasons

            results.append(per)

        # Summaries
        def _avg(xs: list[float]) -> float | None:
            return round(sum(xs) / len(xs), 6) if xs else None

        total = len(results)
        passed_count = sum(1 for r in results if r.get("passed") is True)
        summary = {
            "avg_cer": _avg(macro["cer"]),
            "avg_wer": _avg(macro["wer"]),
            "avg_coverage": _avg(macro["coverage"]),
            "avg_page_coverage": _avg(macro["page_coverage"]),
            "count": total,
            "pass_rate": (passed_count / total) if total else None,
        }
        # Optional aggregate page pass rate if available
        page_pass_vals = [r.get("per_page_pass_rate") for r in results if r.get("per_page_pass_rate") is not None]
        if page_pass_vals:
            summary["avg_per_page_pass_rate"] = round(sum(page_pass_vals) / len(page_pass_vals), 6)

        return {"summary": summary, "results": results}
