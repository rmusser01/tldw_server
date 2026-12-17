"""Document processing adapters.

This module includes adapters for document operations:
- pdf_extract: Extract content from PDF files
- ocr: Optical character recognition on images
- document_table_extract: Extract tables from documents
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from loguru import logger

from tldw_Server_API.app.core.exceptions import AdapterError
from tldw_Server_API.app.core.testing import is_test_mode
from tldw_Server_API.app.core.Workflows.adapters._common import (
    extract_openai_content,
    resolve_artifacts_dir,
    resolve_workflow_file_path,
    resolve_workflow_file_uri,
)
from tldw_Server_API.app.core.Workflows.adapters._registry import registry
from tldw_Server_API.app.core.Workflows.adapters.media import _ocr_execution
from tldw_Server_API.app.core.Workflows.adapters.media._config import (
    DocumentTableExtractConfig,
    OCRConfig,
    PDFExtractConfig,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.base import OCRBackend

_DOCUMENT_PATH_RESOLUTION_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    RuntimeError,
    AttributeError,
    KeyError,
)

_DOCUMENT_FILE_IO_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
)

_DOCUMENT_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ImportError,
    ConnectionError,
    TimeoutError,
)


@registry.register(
    "pdf_extract",
    category="media",
    description="Extract content from PDF",
    parallelizable=True,
    tags=["media", "document"],
    config_model=PDFExtractConfig,
)
async def run_pdf_extract_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Extract text and metadata from a PDF file.

    Config:
      - pdf_uri: str (templated, file:// path - required)
      - parser: Literal["pymupdf4llm", "pymupdf", "docling"] (default: "pymupdf4llm")
      - title: str (optional, templated - title override)
      - author: str (optional, templated - author override)
      - keywords: List[str] (optional)
      - perform_chunking: bool (default: True)
      - chunk_method: str (default: "sentences")
      - max_chunk_size: int (default: 500)
      - chunk_overlap: int (default: 100)
      - enable_ocr: bool (default: False)
      - ocr_backend: str (optional)
      - ocr_lang: str (default: "eng")
      - ocr_mode: Literal["fallback", "always"] (default: "fallback")
      - enable_vlm: bool (default: False)
      - vlm_backend: str (optional)
      - vlm_detect_tables_only: bool (default: True)
    Output:
      - {status, content, text, metadata, chunks, keywords, page_count, warnings}
    """
    # Check cancellation
    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    # Get and template pdf_uri
    if (config.get("extract_images") or config.get("extract_tables") or
            config.get("page_range") is not None or config.get("output_format", "text") != "text"):
        return {"error": "unsupported_pdf_option", "status": "Error", "content": "", "text": ""}
    pdf_uri_t = config.get("file_uri") or config.get("pdf_uri")
    if not pdf_uri_t:
        return {"error": "missing_pdf_uri", "status": "Error", "content": "", "text": ""}

    pdf_uri = _tmpl(str(pdf_uri_t), context) or str(pdf_uri_t)
    pdf_uri = pdf_uri.strip()

    if not pdf_uri:
        return {"error": "missing_pdf_uri", "status": "Error", "content": "", "text": ""}

    # Get other config options with templating where needed
    parser = str(config.get("parser") or "pymupdf4llm").strip()
    if parser not in ("pymupdf4llm", "pymupdf", "docling"):
        parser = "pymupdf4llm"

    title_t = config.get("title")
    title_override = _tmpl(str(title_t), context) if title_t else None

    author_t = config.get("author")
    author_override = _tmpl(str(author_t), context) if author_t else None

    keywords = config.get("keywords")
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()]
    elif not isinstance(keywords, list):
        keywords = None

    perform_chunking = config.get("perform_chunking")
    perform_chunking = True if perform_chunking is None else bool(perform_chunking)

    chunk_method = str(config.get("chunk_method") or "sentences").strip()
    max_chunk_size = int(config.get("max_chunk_size") or 500)
    chunk_overlap = int(config.get("chunk_overlap") or 100)

    # OCR options
    enable_ocr = bool(config.get("ocr_enabled", config.get("enable_ocr")))
    ocr_backend = config.get("ocr_backend")
    ocr_lang = str(config.get("ocr_lang") or "eng")
    ocr_mode = str(config.get("ocr_mode") or "fallback")
    if ocr_mode not in ("fallback", "always"):
        ocr_mode = "fallback"

    # VLM options
    enable_vlm = bool(config.get("enable_vlm"))
    vlm_backend = config.get("vlm_backend")
    vlm_detect_tables_only = config.get("vlm_detect_tables_only")
    vlm_detect_tables_only = True if vlm_detect_tables_only is None else bool(vlm_detect_tables_only)

    # Test mode simulation
    if is_test_mode():
        simulated_content = f"[TEST_MODE PDF] Simulated text extraction from {pdf_uri}"
        simulated_chunks = [
            {"text": f"Chunk 1 from {pdf_uri}", "index": 0},
            {"text": f"Chunk 2 from {pdf_uri}", "index": 1},
        ] if perform_chunking else []

        return {
            "status": "Success",
            "content": simulated_content,
            "text": simulated_content,  # Alias for chaining
            "metadata": {
                "title": title_override or "Simulated Document",
                "author": author_override or "Unknown",
                "page_count": 5,
                "parser_used": parser,
            },
            "chunks": simulated_chunks,
            "keywords": keywords or [],
            "page_count": 5,
            "warnings": [],
            "simulated": True,
        }

    # Resolve file URI to local path
    try:
        if pdf_uri.startswith("file://"):
            file_uri = unquote(pdf_uri) if config.get("file_uri") else pdf_uri
            local_path = resolve_workflow_file_uri(file_uri, context, config)
        else:
            local_path = resolve_workflow_file_path(pdf_uri, context, config)
    except AdapterError:
        return {"error": "invalid_pdf_path", "status": "Error", "content": "", "text": ""}
    except _DOCUMENT_PATH_RESOLUTION_EXCEPTIONS:
        logger.debug("PDF extract adapter: failed to resolve path")
        return {"error": "invalid_pdf_path", "status": "Error", "content": "", "text": ""}

    if not local_path.exists():
        return {"error": "pdf_not_found", "status": "Error", "content": "", "text": ""}

    # Read PDF bytes
    try:
        pdf_bytes = local_path.read_bytes()
    except _DOCUMENT_FILE_IO_EXCEPTIONS:
        logger.exception("PDF extract adapter: failed to read PDF")
        return {"error": "pdf_read_error", "status": "Error", "content": "", "text": ""}

    # Process PDF
    try:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.PDF.PDF_Processing_Lib import process_pdf

        # Build chunk options if chunking is enabled
        chunk_options = None
        if perform_chunking:
            chunk_options = {
                "method": chunk_method,
                "max_size": max_chunk_size,
                "overlap": chunk_overlap,
            }

        # Call process_pdf (sync function, wrap with asyncio.to_thread)
        result = await asyncio.to_thread(
            process_pdf,
            file_input=pdf_bytes,
            filename=str(local_path.name),
            parser=parser,
            title_override=title_override,
            author_override=author_override,
            keywords=keywords,
            perform_chunking=perform_chunking,
            chunk_options=chunk_options,
            perform_analysis=False,  # Don't do LLM analysis in workflow step
            enable_ocr=enable_ocr,
            ocr_backend=ocr_backend,
            ocr_lang=ocr_lang,
            ocr_mode=ocr_mode,
            enable_vlm=enable_vlm,
            vlm_backend=vlm_backend,
            vlm_detect_tables_only=vlm_detect_tables_only,
        )

        if result is None:
            return {"error": "pdf_processing_failed", "status": "Error", "content": "", "text": ""}

        # Extract page count from metadata
        page_count = 0
        if isinstance(result.get("metadata"), dict):
            page_count = result["metadata"].get("page_count", 0) or result["metadata"].get("raw", {}).get("page_count", 0)

        content = result.get("content") or ""

        # Optional artifact persistence
        try:
            if bool(config.get("save_artifact")) and callable(context.get("add_artifact")):
                step_run_id = str(context.get("step_run_id") or "")
                art_dir = resolve_artifacts_dir(step_run_id or f"pdf_{int(time.time()*1000)}")
                art_dir.mkdir(parents=True, exist_ok=True)
                fpath = art_dir / "pdf_content.txt"
                fpath.write_text(content, encoding="utf-8")
                context["add_artifact"](
                    type="pdf_text",
                    uri=f"file://{fpath}",
                    size_bytes=len(content.encode("utf-8")),
                    mime_type="text/plain",
                    metadata={"parser": parser, "page_count": page_count},
                )
        except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
            logger.debug("PDF extract adapter: failed to persist artifact")

        return {
            "status": result.get("status") or "Success",
            "content": content,
            "text": content,  # Alias for chaining
            "metadata": result.get("metadata") or {},
            "chunks": result.get("chunks") or [],
            "keywords": result.get("keywords") or [],
            "page_count": page_count,
            "warnings": result.get("warnings") or [],
        }

    except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
        logger.exception("PDF extract adapter error")
        return {"error": "pdf_extract_error", "status": "Error", "content": "", "text": ""}


@registry.register(
    "ocr",
    category="media",
    description="Optical character recognition",
    parallelizable=True,
    tags=["media", "ocr"],
    config_model=OCRConfig,
)
async def run_ocr_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Run OCR on an image to extract text.

    Config:
      - image_uri: str (templated, file:// path or artifact URI - required)
      - backend: str (optional: "auto", "tesseract", "deepseek", "nemotron_parse", etc.)
      - language: str (default: "eng")
      - output_format: Literal["text", "markdown", "html", "json"] (default: "text")
      - prompt_preset: str (optional, backend-specific)
    Output:
      - {text, format, blocks, tables, meta, warnings}
    """
    # WorkflowEngine supplies a synchronous database read for cancellation.
    check = context.get("is_cancelled")

    def is_cancelled() -> bool:
        return callable(check) and check()

    if callable(check) and await asyncio.to_thread(is_cancelled):
        return {"__status__": "cancelled"}

    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    # Get and template image_uri
    if config.get("preprocess"):
        return {"error": "unsupported_ocr_preprocessing", "text": ""}
    image_uri_t = config.get("file_uri") or config.get("image_uri")
    if not image_uri_t:
        return {"error": "missing_image_uri", "text": ""}

    image_uri = _tmpl(str(image_uri_t), context) or str(image_uri_t)
    image_uri = image_uri.strip()

    if not image_uri:
        return {"error": "missing_image_uri", "text": ""}

    # Get other config options
    backend_name = config.get("engine") or config.get("backend") or ("tesseract" if config.get("file_uri") else None)
    language = str(config.get("language") or "eng").strip()
    output_format = str(config.get("output_format") or "text").strip().lower()
    if output_format not in ("text", "markdown", "html", "json"):
        if config.get("file_uri"):
            return {"error": "unsupported_ocr_format", "text": ""}
        output_format = "text"
    prompt_preset = config.get("prompt_preset")

    # Test mode simulation
    if is_test_mode():
        return {
            "text": f"[TEST_MODE OCR] Simulated text extraction from {image_uri}",
            "format": output_format,
            "blocks": [{"text": "Simulated block 1", "bbox": [0, 0, 100, 50], "block_type": "paragraph"}],
            "tables": [],
            "meta": {"backend": backend_name or "tesseract", "language": language},
            "warnings": [],
            "simulated": True,
        }

    operation = partial(
        _process_image,
        image_uri=image_uri,
        context=context,
        config=config,
        backend_name=backend_name,
        language=language,
        output_format=output_format,
        prompt_preset=prompt_preset,
    )
    output = await _ocr_execution.run_bounded(operation, is_cancelled)
    if callable(check) and await asyncio.to_thread(is_cancelled):
        return {"__status__": "cancelled"}
    if "error" in output or "__status__" in output:
        return output

    if bool(config.get("save_artifact")) and callable(context.get("add_artifact")):
        try:
            await _persist_ocr_artifact(output, output_format, context, is_cancelled)
        except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
            logger.debug("OCR adapter: failed to persist artifact")
        if callable(check) and await asyncio.to_thread(is_cancelled):
            return {"__status__": "cancelled"}
    return output


def _stage_ocr_text(step_id: str, text: str) -> tuple[TemporaryDirectory[str], int]:
    """Write privately beside the final artifact without replacing a previous attempt."""
    destination = resolve_artifacts_dir(step_id)
    destination.mkdir(parents=True, exist_ok=True)
    pending = TemporaryDirectory(prefix=".ocr-", dir=destination)
    try:
        path = Path(pending.name) / "ocr_result.txt"
        path.write_text(text, encoding="utf-8")
        return pending, path.stat().st_size
    except BaseException:
        pending.cleanup()
        raise


def _discard_ocr_text(future: asyncio.Future[tuple[TemporaryDirectory[str], int]]) -> None:
    """Observe late failures and remove any staging directory left after cancellation."""
    if not future.cancelled() and future.exception() is None:
        pending, _ = future.result()
        try:
            pending.cleanup()
        except OSError:
            logger.debug("OCR adapter: failed to remove pending artifact")


async def _persist_ocr_artifact(
    output: dict[str, Any],
    output_format: str,
    context: dict[str, Any],
    cancelled: Callable[[], bool],
) -> None:
    """Keep publication and the workflow-owned registration callback on the calling loop."""
    step_id = str(context.get("step_run_id") or f"ocr_{int(time.time() * 1000)}")
    work = asyncio.get_running_loop().run_in_executor(None, _stage_ocr_text, step_id, output.get("text") or "")
    try:
        pending, size = await asyncio.shield(work)
    except asyncio.CancelledError:
        work.add_done_callback(_discard_ocr_text)
        raise
    with pending as directory:
        if await asyncio.to_thread(cancelled):
            return
        source = Path(directory) / "ocr_result.txt"
        path = source.replace(source.parent.parent / source.name)
        context["add_artifact"](
            type="ocr_text",
            uri=f"file://{path}",
            size_bytes=size,
            mime_type="text/plain",
            metadata={
                "backend": (output.get("meta") or {}).get("backend"),
                "format": output.get("format") or output_format,
            },
        )


def _process_image(
    cancelled: Callable[[], bool],
    *,
    image_uri: str,
    context: dict[str, Any],
    config: dict[str, Any],
    backend_name: str | None,
    language: str,
    output_format: str,
    prompt_preset: str | None,
) -> dict[str, Any]:
    """Authorize and read the input on the same worker that invokes the synchronous backend."""
    # Resolve file URI to local path
    try:
        if image_uri.startswith("file://"):
            file_uri = unquote(image_uri) if config.get("file_uri") else image_uri
            local_path = resolve_workflow_file_uri(file_uri, context, config)
        else:
            local_path = resolve_workflow_file_path(image_uri, context, config)
    except AdapterError:
        return {"error": "invalid_image_path", "text": ""}
    except _DOCUMENT_PATH_RESOLUTION_EXCEPTIONS:
        logger.debug("OCR adapter: failed to resolve image path")
        return {"error": "invalid_image_path", "text": ""}

    if not local_path.exists():
        return {"error": "image_not_found", "text": ""}

    # Read image bytes
    try:
        image_bytes = local_path.read_bytes()
    except _DOCUMENT_FILE_IO_EXCEPTIONS:
        logger.debug("OCR adapter: failed to read image")
        return {"error": "image_read_error", "text": ""}

    if cancelled():
        return {"__status__": "cancelled"}

    # Get OCR backend
    try:
        from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR.registry import get_backend

        backend = get_backend(backend_name)
        if backend is None:
            return {"error": "ocr_backend_unavailable", "text": ""}

        return _ocr_execution.infer(
            backend,
            cancelled,
            partial(_recognize, backend, image_bytes, language, output_format, prompt_preset),
        )
    except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
        logger.debug("OCR adapter error")
        return {"error": "ocr_error", "text": ""}


def _recognize(
    backend: OCRBackend,
    image_bytes: bytes,
    language: str,
    output_format: str,
    prompt_preset: str | None,
) -> dict[str, Any]:
    """Pass through structured results or wrap the plain-text result for workflow consumers."""
    if callable(getattr(backend, "ocr_image_structured", None)):
        output = backend.ocr_image_structured(
            image_bytes,
            lang=language,
            output_format=output_format,
            prompt_preset=prompt_preset,
        ).as_dict()
        if output_format == "text" and not prompt_preset:
            meta = dict(output.get("meta") or {})
            meta.setdefault("backend", getattr(backend, "name", "unknown"))
            meta.setdefault("language", language)
            output["meta"] = meta
        return output
    text = backend.ocr_image(image_bytes, lang=language)
    return {
        "text": text or "",
        "format": "text",
        "blocks": [],
        "tables": [],
        "meta": {"backend": getattr(backend, "name", "unknown"), "language": language},
        "warnings": [],
    }


@registry.register(
    "document_table_extract",
    category="media",
    description="Extract tables from documents",
    parallelizable=False,
    tags=["media", "document"],
    config_model=DocumentTableExtractConfig,
)
async def run_document_table_extract_adapter(config: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Extract tables from documents as structured JSON/CSV.

    Config:
      - file_path: str - Path to document (PDF, image, etc.)
      - file_uri: str - Alternative: file:// URI
      - output_format: str - "json" or "csv" (default: "json")
      - table_index: int - Specific table index to extract (default: all)
      - provider: str - Extraction provider: "docling", "llm" (default: "docling")
    Output:
      - tables: list[dict] - Extracted tables
      - count: int
      - format: str
    """
    from tldw_Server_API.app.core.Utils.template_render import apply_template_to_string as _tmpl

    if callable(context.get("is_cancelled")) and context["is_cancelled"]():
        return {"__status__": "cancelled"}

    file_path = config.get("file_path")
    file_uri = config.get("file_uri")

    if file_uri:
        try:
            file_path = resolve_workflow_file_uri(file_uri, context, config)
        except AdapterError:
            return {"error": "invalid_file_uri", "tables": [], "count": 0}
        except _DOCUMENT_PATH_RESOLUTION_EXCEPTIONS:
            return {"error": "invalid_file_uri", "tables": [], "count": 0}
    elif file_path:
        if isinstance(file_path, str):
            file_path = _tmpl(file_path, context) or file_path
        try:
            file_path = resolve_workflow_file_path(file_path, context, config)
        except AdapterError:
            return {"error": "file_access_denied", "tables": [], "count": 0}
        except _DOCUMENT_PATH_RESOLUTION_EXCEPTIONS:
            return {"error": "file_access_denied", "tables": [], "count": 0}
    else:
        return {"error": "missing_file_path", "tables": [], "count": 0}

    output_format = str(config.get("output_format", "json")).lower()
    table_index = config.get("table_index")
    provider = str(config.get("provider", "docling")).lower()

    tables = []

    try:
        if provider == "docling":
            # Use docling for table extraction
            try:
                from docling.document_converter import DocumentConverter

                converter = DocumentConverter()
                result = converter.convert(str(file_path))

                for i, table in enumerate(result.document.tables):
                    if table_index is not None and i != table_index:
                        continue

                    table_data = {
                        "index": i,
                        "rows": [],
                        "headers": [],
                    }

                    # Extract table data
                    if hasattr(table, "export_to_dataframe"):
                        df = table.export_to_dataframe()
                        table_data["headers"] = list(df.columns)
                        table_data["rows"] = df.values.tolist()
                    elif hasattr(table, "data"):
                        table_data["rows"] = table.data

                    tables.append(table_data)

            except ImportError:
                logger.warning("Docling not available, falling back to LLM extraction")
                provider = "llm"

        if provider == "llm" or not tables:
            # Fallback to LLM-based extraction
            # Read file content
            content = ""
            if str(file_path).lower().endswith(".pdf"):
                try:
                    import pymupdf
                    doc = pymupdf.open(str(file_path))
                    for page in doc:
                        content += page.get_text()
                    doc.close()
                except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
                    logger.debug("PDF read error")
            else:
                with contextlib.suppress(_DOCUMENT_FILE_IO_EXCEPTIONS):
                    content = Path(file_path).read_text(encoding="utf-8", errors="ignore")

            if content:
                from tldw_Server_API.app.core.Chat.chat_service import perform_chat_api_call_async

                system_prompt = """Extract all tables from the document content.
Return a JSON array of tables, each with "headers" (array of column names) and "rows" (array of row arrays).
Example: [{"headers": ["Name", "Value"], "rows": [["A", "1"], ["B", "2"]]}]"""

                messages = [{"role": "user", "content": f"Extract tables from:\n\n{content[:10000]}"}]
                response = await perform_chat_api_call_async(
                    llm_surface="workflows.step",
                    messages=messages,
                    system_message=system_prompt,
                    max_tokens=4000,
                    temperature=0.3,
                )

                text = extract_openai_content(response) or "[]"
                try:
                    json_match = re.search(r'\[[\s\S]*\]', text)
                    if json_match:
                        tables = json.loads(json_match.group())
                except (ValueError, TypeError):
                    pass

        # Convert to CSV if requested
        if output_format == "csv":
            for table in tables:
                headers = table.get("headers", [])
                rows = table.get("rows", [])
                csv_lines = []
                if headers:
                    csv_lines.append(",".join(str(h) for h in headers))
                for row in rows:
                    csv_lines.append(",".join(str(c) for c in row))
                table["csv"] = "\n".join(csv_lines)

        return {
            "tables": tables,
            "count": len(tables),
            "format": output_format,
        }

    except _DOCUMENT_NONCRITICAL_EXCEPTIONS:
        logger.exception("Document table extract error")
        return {"error": "table_extract_error", "tables": [], "count": 0}
