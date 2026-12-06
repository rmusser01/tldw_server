from __future__ import annotations

import asyncio as _asyncio
from dataclasses import dataclass
from typing import Any

from loguru import logger

from tldw_Server_API.app.core.exceptions import OCRThresholdError

from .ocr_metrics import char_error_rate as char_error_rate
from .ocr_metrics import word_error_rate as word_error_rate

_THRESHOLD_METRICS = {
    "max_cer": "cer", "max_wer": "wer",
    "min_coverage": "coverage", "min_page_coverage": "page_coverage",
}


def _validated_thresholds(thresholds: dict[str, float] | None, want: set[str]) -> dict[str, float]:
    """Validate threshold names, metric selection and finite limits before running OCR."""
    from math import isfinite

    if thresholds is None:
        return {}
    if not isinstance(thresholds, dict):
        raise OCRThresholdError("OCR thresholds must be an object")
    limits = {}
    for key, value in thresholds.items():
        metric = _THRESHOLD_METRICS.get(key)
        if metric is None:
            raise OCRThresholdError(f"Unknown OCR threshold: {key}")
        if metric not in want:
            raise OCRThresholdError(f"OCR threshold {key} requires the {metric} metric")
        try:
            limit = float(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise OCRThresholdError(f"OCR threshold {key} requires a finite number") from exc
        if not isfinite(limit) or limit < 0 or (key.startswith("min_") and limit > 1):
            raise OCRThresholdError(f"OCR threshold {key} is outside its valid range")
        limits[key] = limit
    return limits


def _apply_thresholds(scores: dict[str, Any], limits: dict[str, float]) -> None:
    """Record a verdict only when each configured threshold has a measurement."""
    if not limits:
        return
    unavailable = []
    failed = []
    for key, limit in limits.items():
        metric = _THRESHOLD_METRICS[key]
        score = scores.get(metric)
        if score is None:
            unavailable.append(metric)
        elif key.startswith("max_") and score > limit:
            failed.append(f"{metric}>{limit}")
        elif key.startswith("min_") and score < limit:
            failed.append(f"{metric}<{limit}")
    scores["passed"] = None if unavailable else not failed
    if unavailable:
        scores["unavailable_metrics"] = unavailable
    if failed:
        scores["failed_reasons"] = failed


def _text_scores(hyp: str | None, ref: str | None, want: set[str]) -> dict[str, Any]:
    """Calculate requested metrics for normalized text, preserving absent inputs."""
    if hyp is None or ref is None:
        return {metric: None for metric in want if metric in {"cer", "wer", "coverage"}}
    scores = {}
    if "cer" in want:
        scores["cer"] = char_error_rate(hyp, ref)
    if "wer" in want:
        scores["wer"] = word_error_rate(hyp, ref)
    if "coverage" in want:
        scores["coverage"] = len(hyp) / len(ref) if ref else float(not hyp)
    return scores


def _page_coverage(info: dict[str, Any]) -> float | None:
    """A page coverage ratio requires both a real total and an observed count."""
    try:
        total = int(str(info["total_pages"]))
        recognized = int(str(info["ocr_pages"]))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    return recognized / total if total > 0 and 0 <= recognized <= total else None


def _score_item(
    hyp_text: str | None, ref_text: str | None, ocr_info: dict[str, Any],
    page_texts: list[str | None] | list[str], gt_pages: list[str] | None, want: set[str], limits: dict[str, float],
) -> dict[str, Any]:
    """Score one document and its aligned pages in a worker thread."""
    norm_hyp = " ".join(hyp_text.split()) if hyp_text is not None else None
    norm_ref = " ".join(ref_text.split()) if ref_text is not None else None
    scores = _text_scores(norm_hyp, norm_ref, want)
    # Document coverage is capped. Each page retains its raw text length ratio.
    if scores.get("coverage") is not None:
        scores["coverage"] = min(1.0, scores["coverage"])
    if "page_coverage" in want:
        scores["page_coverage"] = _page_coverage(ocr_info)
    _apply_thresholds(scores, limits)

    if isinstance(gt_pages, list) and page_texts:
        pages = []
        page_limits = {key: limit for key, limit in limits.items() if key != "min_page_coverage"}
        for index, (text, truth) in enumerate(zip(page_texts, gt_pages), 1):
            hyp = " ".join(text.split()) if text is not None else None
            ref = " ".join(truth.split()) if truth is not None else None
            page = _text_scores(hyp, ref, {"cer", "wer", "coverage"})
            page.update(page=index, hyp_len=len(hyp) if hyp is not None else None, gt_len=len(ref) if ref is not None else None)
            _apply_thresholds(page, page_limits)
            pages.append(page)
        scores["per_page_metrics"] = pages
        if limits:
            assessed = [p["passed"] for p in pages if p.get("passed") is not None]
            scores["per_page_assessed_count"] = len(assessed)
            scores["per_page_pass_rate"] = sum(assessed) / len(assessed) if assessed else None
    return scores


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
) -> tuple[str | None, dict[str, Any], list[str | None]]:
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
    content = (out or {}).get("content")
    hyp_text = str(content) if content is not None else None
    ocr_details = (out or {}).get("analysis_details", {}).get("ocr") or {}
    normalized_ocr_details = dict(ocr_details) if isinstance(ocr_details, dict) else {}
    page_texts: list[str | None] = []
    structured = normalized_ocr_details.get("structured")
    pages = structured.get("pages") if isinstance(structured, dict) else None

    if isinstance(pages, list) and pages:
        page_texts = [
            str(page["text"]) if isinstance(page, dict) and page.get("text") is not None else None
            for page in pages
        ]
    elif require_page_slices:
        normalized_ocr_details["supports_per_page_metrics"] = False
        warnings = list(normalized_ocr_details.get("warnings") or [])
        warnings.append("MinerU output did not include page slices")
        normalized_ocr_details["warnings"] = warnings

    return hyp_text, normalized_ocr_details, page_texts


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

        limits = _validated_thresholds(thresholds, want)
        results: list[dict[str, Any]] = []
        macro = {
            "cer": [],
            "wer": [],
            "coverage": [],
            "page_coverage": [],
        }

        # Lazy import to avoid heavy imports when unused

        import pymupdf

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
            hyp_text = item.extracted_text
            page_texts: list[str] = []
            structured_pages: list[str | None] = []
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
                            hyp_text, ocr_details, structured_pages = await _run_process_pdf_fallback(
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
                                scale = max(dpi, 72) / 72.0
                                # Open PDF
                                doc = None
                                if item.pdf_bytes is not None:
                                    doc = pymupdf.open(stream=item.pdf_bytes, filetype="pdf")
                                else:
                                    doc = pymupdf.open(item.pdf_path)
                                with doc:
                                    total_pages = len(doc)
                                    ocr_pages = 0
                                    # Small concurrency
                                    import os as _os
                                    from concurrent.futures import ThreadPoolExecutor, as_completed
                                    try:
                                        concurrency_env = int(_os.getenv("OCR_PAGE_CONCURRENCY") or "1")
                                    except Exception:
                                        concurrency_env = 1
                                    futures = []
                                    idx_map = {}
                                    with ThreadPoolExecutor(max_workers=max(1, concurrency_env)) as pool:
                                        for i, page in enumerate(doc, start=1):
                                            mat = pymupdf.Matrix(scale, scale)
                                            pix = page.get_pixmap(matrix=mat, alpha=False)
                                            img_bytes = pix.tobytes("png")
                                            if output_format or prompt_preset:
                                                def _call_structured(b: bytes, _backend=backend, _lang=lang, _output_format=output_format, _prompt_preset=prompt_preset) -> Any:
                                                    try:
                                                        return _backend.ocr_image_structured(b, _lang, _output_format, _prompt_preset)
                                                    except TypeError:
                                                        return _backend.ocr_image_structured(b, _lang)

                                                fut = pool.submit(_call_structured, img_bytes)
                                            else:
                                                fut = pool.submit(backend.ocr_image, img_bytes, lang)
                                            futures.append(fut)
                                            idx_map[fut] = i
                                        ordered = [""] * total_pages
                                        for fut in as_completed(futures):
                                            res = fut.result()
                                            if output_format or prompt_preset:
                                                try:
                                                    text = getattr(res, "text", None) if res is not None else None
                                                    if text is None and isinstance(res, dict):
                                                        text = res.get("text")
                                                    if text is None and isinstance(res, tuple) and len(res) == 2:
                                                        text = res[0]
                                                    if text is None:
                                                        text = res or ""
                                                except Exception:
                                                    text = res or ""
                                            else:
                                                text = res or ""
                                            i = idx_map[fut]
                                            if text.strip():
                                                ocr_pages += 1
                                            ordered[i - 1] = text
                                    page_texts.extend(ordered)
                                    hyp_text = "\n".join(page_texts)
                                    details = {
                                        "backend": getattr(backend, "name", type(backend).__name__),
                                        "dpi": dpi,
                                        "lang": lang,
                                        "total_pages": total_pages,
                                        "ocr_pages": ocr_pages,
                                        "page_concurrency": max(1, concurrency_env),
                                    }
                                    try:
                                        if hasattr(backend, "describe") and callable(backend.describe):
                                            extra = backend.describe() or {}
                                            if isinstance(extra, dict):
                                                details.update(extra)
                                    except Exception as backend_describe_error:
                                        logger.debug("OCR evaluator backend describe() failed; continuing", exc_info=backend_describe_error)
                                    ocr_info.update(details)
                    except Exception as e:
                        logger.error(f"OCR eval PDF per-page processing failed for {item.id}: {e}")
                        hyp_text = None

            per.update(await _asyncio.to_thread(
                _score_item, hyp_text, item.ground_truth_text, ocr_info,
                structured_pages or page_texts, raw.get("ground_truth_pages"), want, limits,
            ))
            if ocr_info:
                per["ocr_details"] = ocr_info
            for metric, values in macro.items():
                if per.get(metric) is not None:
                    values.append(per[metric])
            results.append(per)

        # Summaries
        def _avg(xs: list[float]) -> float | None:
            return round(sum(xs) / len(xs), 6) if xs else None

        total = len(results)
        assessed = [row["passed"] for row in results if row.get("passed") is not None]
        summary = {
            "avg_cer": _avg(macro["cer"]),
            "avg_wer": _avg(macro["wer"]),
            "avg_coverage": _avg(macro["coverage"]),
            "avg_page_coverage": _avg(macro["page_coverage"]),
            "count": total,
            "assessed_count": len(assessed),
            "pass_rate": sum(assessed) / len(assessed) if assessed else None,
        }
        # Optional aggregate page pass rate if available
        page_pass_vals = [r.get("per_page_pass_rate") for r in results if r.get("per_page_pass_rate") is not None]
        if page_pass_vals:
            summary["avg_per_page_pass_rate"] = round(sum(page_pass_vals) / len(page_pass_vals), 6)

        return {"summary": summary, "results": results}
