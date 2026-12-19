# Plaintext_Files.py
# Description: This file contains functions for reading and writing plaintext files.
#
# Import necessary libraries
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import html2text

#
# External Imports
from bs4 import BeautifulSoup, Comment, Tag
from docx2txt import docx2txt
from pypandoc import convert_file

try:
    from defusedxml import ElementTree as DET  # type: ignore
    from defusedxml.common import DefusedXmlException  # type: ignore
    _DEFUSED_AVAILABLE = True
except ImportError:  # pragma: no cover - defusedxml optional dependency
    DET = None  # type: ignore
    _DEFUSED_AVAILABLE = False
    DefusedXmlException = Exception  # type: ignore
#
# Local Imports
import contextlib

from tldw_Server_API.app.core.exceptions import LLMPolicyRefusal
from tldw_Server_API.app.core.Chunking import improved_chunking_process
from tldw_Server_API.app.core.Ingestion_Media_Processing.path_utils import (
    open_safe_local_path,
    resolve_safe_local_path,
)
from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import analyze
from tldw_Server_API.app.core.Metrics.metrics_logger import log_counter, log_histogram
from tldw_Server_API.app.core.Utils.Utils import logging

#
#######################################################################################################################
#
# Function Definitions

class PandocMissing(Exception): # Custom exception for Pandoc not found
    pass


_PLAINTEXT_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    UnicodeError,
    ValueError,
    json.JSONDecodeError,
    LLMPolicyRefusal,  # a blocked analysis is recorded on the item like any failed analysis, never retried
)


def _ensure_secure_xml_support() -> None:
    """Ensure defusedxml is available for safe XML handling."""
    if not _DEFUSED_AVAILABLE:
        raise ValueError(
            "Secure XML conversion requires the 'defusedxml' package. "
            "Install defusedxml to enable XML ingestion."
        )


def _read_text(path: Path, base_dir: Optional[Path] = None) -> str:
    """Read file content as UTF-8, fallback to latin-1 if needed."""
    base_dir_for_open = base_dir or path.parent
    handle = open_safe_local_path(path, base_dir_for_open, mode="rb")
    if handle is None:
        raise ValueError(f"Path rejected outside allowed base directory: {path}")
    try:
        with handle:
            data = handle.read()
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            logging.warning(f"UTF-8 decode failed for {path}, trying latin-1.")
            return data.decode("latin-1")
    except Exception as e:
        logging.error(f"Failed to read text file {path}: {e}")
        raise


def convert_to_plain_text(file_path: Path, base_dir: Optional[Path] = None) -> str:
    """
    Converts various document formats (.docx, .rtf) to plain text.
    Returns original content for .txt/.md/.markdown.
    Raises ValueError for unsupported types.
    """
    if base_dir is not None:
        safe_path = resolve_safe_local_path(file_path, base_dir)
        if safe_path is None:
            raise ValueError("Document path rejected outside allowed base directory.")
        file_path = safe_path
    extension = file_path.suffix.lower()
    content = ""
    try:
        if extension == '.docx':
            content = docx2txt.process(str(file_path))
            log_counter("docx_conversion_success", labels={"file_path": str(file_path)})
        elif extension == '.rtf': # Corrected extension from .rtccf
            try:
                content = convert_file(str(file_path), 'plain', format='rtf')
                log_counter("rtf_conversion_success", labels={"file_path": str(file_path)})
            except FileNotFoundError as e_fnf: # Specifically catch if pandoc is not found
                if 'pandoc' in str(e_fnf).lower():
                    logging.error(f"Pandoc binary not found for RTF conversion: {e_fnf}")
                    raise PandocMissing(f"Pandoc binary not found. Cannot convert {extension}") from e_fnf
                else: # Re-raise if it's a different FileNotFoundError
                    raise
            except Exception as e_rtf: # Catch other pandoc errors
                logging.error(f"Pandoc conversion error for {file_path}: {e_rtf}")
                raise ValueError(f"Failed to convert {extension} with Pandoc: {e_rtf}") from e_rtf
        elif extension in ['.txt', '.md', '.markdown']:
            content = _read_text(file_path, base_dir) # Use robust reader
        else:
            raise ValueError(f"Unsupported file type for plain text conversion: {extension}")
    except ImportError as ie:
         # Handle missing optional dependency like pypandoc
         logging.error(f"Missing dependency for {extension} conversion: {ie}")
         raise ValueError(f"Cannot convert {extension}: Missing library ({ie})") from ie
    except Exception as e:
        logging.error(f"Error converting {file_path} to plain text: {e}", exc_info=True)
        log_counter(f"{extension.strip('.')}_conversion_error", labels={"file_path": str(file_path), "error": str(e)})
        raise ValueError(f"Failed to convert {extension}: {e}") from e

    return content


def _xml_to_text_simple(element):
    parts: list[str] = []
    if element.text:
        parts.append(element.text.strip())
    for child in element:
        parts.append(' ' + _xml_to_text_simple(child))
    if element.tail:
        parts.append(' ' + element.tail.strip())
    return "".join(parts).strip()

# ───────────────────────────  Conversion Function ───────────────────────────

def _convert_html_document(html_content: str) -> tuple[str, str | None, str]:
    """Read metadata before filtering the body for Markdown, using one HTML parse."""
    from tldw_Server_API.app.core.Ingestion_Media_Processing.Upload_Sink import get_default_file_validator

    validator = get_default_file_validator()
    config = validator.get_media_config("html") or {}
    title, author = None, "Unknown"
    try:
        soup = BeautifulSoup(html_content, "html.parser")
        for tag in soup.find_all(["script", "style", "noscript"]):
            tag.decompose()
        for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
            with contextlib.suppress(AttributeError, TypeError, ValueError):
                comment.extract()
    except (AttributeError, RuntimeError, TypeError, ValueError):
        # Keep the validator's block-stripping fallback when a parse fails.
        markup = validator.sanitize_html_content(html_content, config) if config.get("sanitize") else html_content
    else:
        title_tag = soup.find("title")
        if isinstance(title_tag, Tag) and title_tag.string:
            title = title_tag.string.strip()
        author_tag = soup.find("meta", attrs={"name": "author"})
        author_content = author_tag.get("content") if isinstance(author_tag, Tag) else None
        if isinstance(author_content, str) and author_content:
            author = author_content.strip()
        if soup.head:
            soup.head.decompose()
        elif title_tag:
            title_tag.decompose()
        markup = str(soup.body or soup)
        if config.get("sanitize"):
            markup = validator.clean_html_fragment(markup, config)

    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.body_width = 0
    return converter.handle(markup), title, author


def convert_document_to_text(
    file_path: Path,
    base_dir: Optional[Path] = None,
) -> tuple[str, str, dict[str, Any]]:
    """
    Converts various document formats to plain text and extracts basic metadata.

    Supported input formats: .txt, .md, .markdown, .html, .htm, .xhtml, .xml, .json, .docx, .rtf
    Output format: Plain text (Markdown for HTML/XML for structure).

    Returns:
        - Tuple[str, str, Dict[str, Any]]: (extracted_text, source_format_used, raw_metadata)
          Returns empty string and raises ValueError on critical failure.
          raw_metadata might contain format-specific info like original title.
    """
    if base_dir is not None:
        safe_path = resolve_safe_local_path(file_path, base_dir)
        if safe_path is None:
            raise ValueError("Document path rejected outside allowed base directory.")
        file_path = safe_path
    extension = file_path.suffix.lower()
    content = ""
    source_format_used = extension.lstrip('.')
    raw_metadata = {}
    extracted_title = None
    extracted_author = "Unknown"

    try:
        logging.info(f"Attempting conversion for {file_path} (type: {extension})")
        if extension == '.docx':
            content = docx2txt.process(str(file_path))
            log_counter("docx_conversion_success", labels={"file_path": str(file_path)})
        elif extension == '.rtf':
            try:
                content = convert_file(str(file_path), 'plain', format='rtf')
                log_counter("rtf_conversion_success", labels={"file_path": str(file_path)})
            except FileNotFoundError as e_fnf:
                # pypandoc may raise FileNotFoundError when pandoc is missing on PATH
                if 'pandoc' in str(e_fnf).lower():
                    logging.error(f"Pandoc binary not found for RTF conversion: {e_fnf}")
                    raise PandocMissing("Pandoc binary not found. Cannot convert .rtf") from e_fnf
                logging.error(f"File not found during RTF conversion: {e_fnf}")
                raise ValueError(f"Cannot convert {extension}: File not found.") from e_fnf
            except OSError as e_os:
                # Common pypandoc message: "No pandoc was found"
                if 'pandoc' in str(e_os).lower() or 'no pandoc' in str(e_os).lower():
                    logging.error(f"Pandoc binary not found for RTF conversion: {e_os}")
                    raise PandocMissing("Pandoc binary not found. Cannot convert .rtf") from e_os
                logging.error(f"OS error during RTF conversion: {e_os}")
                raise ValueError(f"RTF conversion failed: {e_os}") from e_os
            except Exception as e_rtf:
                # Now check the type of the caught exception 'e_rtf'
                if isinstance(e_rtf, PandocMissing):  # Use the imported PandocMissing here
                    logging.error(f"Pandoc dependency missing for RTF conversion: {e_rtf}")
                    raise ValueError(f"Cannot convert {extension}: Pandoc dependency missing.") from e_rtf
                elif isinstance(e_rtf, FileNotFoundError):
                    logging.error(f"File not found during RTF conversion: {e_rtf}")
                    raise ValueError(f"Cannot convert {extension}: File not found.") from e_rtf
                elif isinstance(e_rtf, ValueError):  # Catch the specific mock error by type check
                    logging.error(f"Pandoc conversion failed (ValueError) for RTF {file_path}: {e_rtf}", exc_info=False)
                    # Raise a NEW, clean ValueError containing the mock message
                    raise ValueError(f"RTF conversion failed: {str(e_rtf)}") from e_rtf
                else:  # Catch other unexpected errors during RTF conversion
                    logging.error(f"Unexpected Pandoc conversion error for RTF {file_path}: {e_rtf}", exc_info=True)
                    raise ValueError(f"Unexpected RTF conversion error: {str(e_rtf)}") from e_rtf
        elif extension in ['.txt', '.md', '.markdown']:
            content = _read_text(file_path, base_dir) # Use robust reader
        elif extension == '.json':
            source_format_used = 'json'
            raw_text = _read_text(file_path, base_dir)
            try:
                obj = json.loads(raw_text)
                content = json.dumps(obj, ensure_ascii=False, indent=2)
                # Basic JSON metadata summary
                top_type = 'object' if isinstance(obj, dict) else ('array' if isinstance(obj, list) else type(obj).__name__)
                top_keys = list(obj.keys())[:50] if isinstance(obj, dict) else None
                raw_metadata = {'json_top_type': top_type}
                if top_keys is not None:
                    raw_metadata['json_top_keys_preview'] = top_keys
                log_counter("json_conversion_success", labels={"file_path": str(file_path)})
            except json.JSONDecodeError as e_json:
                # Fall back to raw content while marking parse error
                content = raw_text
                raw_metadata = {'json_parse_error': str(e_json)}
                log_counter("json_conversion_error", labels={"file_path": str(file_path), "error": "JSONDecodeError"})
        elif extension in ['.html', '.htm', '.xhtml']:
            source_format_used = 'html'
            content, extracted_title, extracted_author = _convert_html_document(_read_text(file_path, base_dir))
            raw_metadata = {'html_title': extracted_title, 'html_author': extracted_author}
            log_counter("html_conversion_success", labels={"file_path": str(file_path)})
        elif extension == '.xml':
            # Simple text extraction from XML - may need refinement based on XML structure
            try:
                _ensure_secure_xml_support()
                handle = open_safe_local_path(
                    file_path,
                    base_dir or file_path.parent,
                    mode="rb",
                )
                if handle is None:
                    raise ValueError(
                        "XML path rejected outside allowed base directory.",
                    )
                with handle:
                    tree = DET.parse(handle)  # type: ignore[union-attr]
                root = tree.getroot()
                # Basic text concatenation - consider xml_to_markdown if structure is important
                content = _xml_to_text_simple(root)
                # Try finding common title elements
                title_elem_candidate1 = root.find('.//title')
                title_elem = None
                if title_elem_candidate1 is not None and title_elem_candidate1.text and title_elem_candidate1.text.strip():
                    title_elem = title_elem_candidate1
                else:
                    title_elem_candidate2 = root.find('.//Title') # Case-sensitive common alternative
                    if title_elem_candidate2 is not None and title_elem_candidate2.text and title_elem_candidate2.text.strip():
                        title_elem = title_elem_candidate2
                    else:
                        title_elem = None  # Or handle as appropriate if neither is found or both are empty
                extracted_title = title_elem.text.strip() if title_elem is not None and title_elem.text else None
                raw_metadata = {'xml_root_tag': root.tag, 'xml_title': extracted_title}
                log_counter("xml_conversion_success", labels={"file_path": str(file_path)})
            except (DefusedXmlException, OSError) as xml_err:
                raise ValueError(f"Failed to parse XML file {file_path}: {xml_err}") from xml_err
        # Add other formats like OPML if needed, similar to XML/HTML handling
        # elif extension == '.opml': ...
        else:
            # Attempt reading as plain text as a last resort? Or fail? Let's fail for now.
            raise ValueError(f"Unsupported document file type: {extension}")

        # Only normalize extracted text. Whitespace in JSON keys, values and Markdown is significant.
        if source_format_used in {"docx", "rtf", "html", "xml"}:
            content = re.sub(r"[ \t]+", " ", content)  # Collapse multiple spaces/tabs
            content = re.sub(r"\n\s*\n+", "\n\n", content)  # Collapse multiple blank lines
            content = content.strip()

        if not content:
             logging.warning(f"Conversion resulted in empty content for {file_path}")
             # Don't raise error here, let _process handle empty content if needed

        raw_metadata['extracted_title'] = extracted_title
        raw_metadata['extracted_author'] = extracted_author

        return content, source_format_used, raw_metadata

    except (ValueError, ImportError, PandocMissing) as specific_error:
        logging.error(f"Conversion error for {file_path}: {specific_error}", exc_info=False)
        log_counter(f"{source_format_used}_conversion_error", labels={"file_path": str(file_path), "error": type(specific_error).__name__})
        # Re-raise the specific error caught to be handled by process_document_content
        raise

    except Exception as unexpected_error:
        logging.exception(f"Unexpected error converting {file_path} to text: {unexpected_error}")
        log_counter(f"{source_format_used}_conversion_error", labels={"file_path": str(file_path), "error": "UnexpectedError"})
        # Wrap in a consistent ValueError for process_document_content
        raise ValueError(f"Unexpected failure converting {extension} file '{file_path.name}': {unexpected_error}") from unexpected_error


# ───────────────────────────  Main Processing Function ───────────────────────────
def process_document_content( # Renamed from _process_single_document for clarity
    doc_path: Path,
    perform_chunking: bool,
    chunk_options: Optional[dict[str, Any]],
    perform_analysis: bool,
    summarize_recursively: bool,
    api_name: Optional[str],
    api_key: Optional[str],
    custom_prompt: Optional[str],
    system_prompt: Optional[str],
    title_override: Optional[str] = None,
    author_override: Optional[str] = None,
    keywords: Optional[list[str]] = None,
    base_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Reads/converts various document formats, chunks (optional), analyses (optional).
    Handles .txt, .md, .markdown, .html, .htm, .xhtml, .xml, .json, .docx, .rtf (requires pandoc).
    Returns a result dictionary aligned with MediaItemProcessResponse.
    *No DB interaction.*

    When base_dir is provided, doc_path must resolve within it.

    Returns: Dict aligned with MediaItemProcessResponse structure.
    """
    start_time_func = time.perf_counter()
    doc_path_obj = Path(doc_path)
    if base_dir is not None:
        safe_path = resolve_safe_local_path(doc_path_obj, base_dir)
        if safe_path is None:
            err_msg = "Document path rejected outside allowed base directory."
            return {
                "status": "Error",
                "input_ref": str(doc_path_obj),
                "processing_source": str(doc_path_obj),
                "media_type": "document",
                "source_format": None,
                "content": None,
                "metadata": {},
                "segments": None,
                "chunks": None,
                "analysis": None,
                "analysis_details": {
                    "analysis_model": None,
                    "custom_prompt_used": None,
                    "system_prompt_used": None,
                    "summarized_recursively": summarize_recursively if perform_analysis else False,
                    "parser_used": None,
                },
                "keywords": keywords or [],
                "error": err_msg,
                "warnings": [err_msg],
                "db_id": None,
                "db_message": None,
            }
        doc_path_obj = safe_path
    result: dict[str, Any] = {
        "status": "Pending",
        "input_ref": str(doc_path_obj), # Will be overwritten by endpoint with original ref
        "processing_source": str(doc_path_obj), # Actual file processed
        "media_type": "document",
        "source_format": None, # Will be set after conversion
        "content": None, # Renamed from text_content
        "metadata": {}, # Initialize as dict
        "segments": None, # Add for compatibility, usually None for docs
        "chunks": None,
        "analysis": None, # Renamed from summary
        "analysis_details": { # Initialize analysis details
            "analysis_model": None, # Will be set if analysis happens
            "custom_prompt_used": None,
            "system_prompt_used": None,
            "summarized_recursively": summarize_recursively if perform_analysis else False, # Store user's intent
            "parser_used": None,
        },
        "keywords": keywords or [],
        "error": None,
        "warnings": [],
        "db_id": None,
        "db_message": None,
    }
    log_counter("document_processing_attempt", labels={"file_path": str(doc_path_obj)})

    try:
        # 1. Read/Convert Content & Get Initial Metadata
        text_content, source_format_used, raw_metadata = convert_document_to_text(
            doc_path_obj,
            base_dir,
        )
        result["content"] = text_content
        result["source_format"] = source_format_used
        result["analysis_details"]["parser_used"] = source_format_used

        # Handle empty content after conversion
        if not text_content or not text_content.strip():
            # Don't error immediately, but log a warning. Analysis/chunking will skip.
             logging.warning(f"Document {doc_path} resulted in empty content after conversion.")
             result["warnings"].append("Content is empty after conversion.")
             # Set status to Warning if otherwise successful
             result["status"] = "Warning"
             # No further processing for empty content
             end_time_func_empty = time.perf_counter()
             log_histogram("document_processing_duration", end_time_func_empty - start_time_func, labels={"file_path": str(doc_path), "status": result["status"]})
             return result


        # 2. Prepare Final Metadata
        extracted_title = raw_metadata.get('extracted_title')
        extracted_author = raw_metadata.get('extracted_author', 'Unknown')
        final_title = title_override or extracted_title or doc_path.stem
        final_author = author_override or extracted_author
        result["metadata"] = {
            "title": final_title,
            "author": final_author,
            "source_filename": doc_path.name,
            "raw": raw_metadata
        }
        logging.debug(f"Document metadata - Title: {final_title}, Author: {final_author}")


        # 3. Chunking
        processed_chunks = None
        if perform_chunking and text_content:
            # Ensure chunk_options is a dict, provide defaults if None
            effective_chunk_options = chunk_options or {}
            # Sensible defaults for documents
            effective_chunk_options.setdefault('method', 'recursive')
            effective_chunk_options.setdefault('max_size', 1000)
            effective_chunk_options.setdefault('overlap', 200)

            logging.info(f"Chunking document content {doc_path} with options: {effective_chunk_options}")
            try:
                # Use the generic chunking process
                processed_chunks = improved_chunking_process(text_content, effective_chunk_options)

                if not processed_chunks:
                     logging.warning(f"Chunking produced no chunks for {doc_path}. Using full text.")
                     result["warnings"].append("Chunking yielded no results; using full text as one chunk.")
                     processed_chunks = [{'text': text_content, 'metadata': {'chunk_index': 0, 'total_chunks': 1}}] # Match chunk structure
                else:
                     logging.info(f"Total chunks created: {len(processed_chunks)}")
                     log_histogram("document_chunks_created", len(processed_chunks), labels={"file_path": str(doc_path)})

            except _PLAINTEXT_NONCRITICAL_EXCEPTIONS as chunk_err:
                logging.error(f"Chunking failed for {doc_path}: {chunk_err}", exc_info=True)
                result["warnings"].append(f"Chunking failed: {chunk_err}")
                processed_chunks = [{'text': text_content, 'metadata': {'chunk_index': 0, 'total_chunks': 1, 'error': f"Chunking failed: {chunk_err}"}}]
            result["chunks"] = processed_chunks

        elif text_content:
             processed_chunks = [{'text': text_content, 'metadata': {'chunk_index': 0, 'total_chunks': 1}}]
             result["chunks"] = processed_chunks
             logging.info("Chunking disabled. Using full text as one chunk.")
        else:
             # Content was empty or None (should have been handled earlier)
             logging.warning("Chunking skipped: No text content available.")


        # 4. Summarization / Analysis
        final_analysis_text = None
        # Allow analysis to proceed without explicit api_key (server-side config handles credentials)
        if perform_analysis and api_name and processed_chunks:
            logging.info(f"Analysis enabled for {len(processed_chunks)} chunks of {doc_path}.")
            log_counter("document_analysis_attempt", value=len(processed_chunks), labels={"file_path": str(doc_path), "api_name": api_name})

            result["analysis_details"]["analysis_model"] = api_name
            result["analysis_details"]["custom_prompt_used"] = custom_prompt
            result["analysis_details"]["system_prompt_used"] = system_prompt

            chunk_summaries: list[str] = []
            # Re-initialize or update result["chunks"] if chunk metadata needs to be updated
            analyzed_chunks_for_result = []

            for i, chunk_data in enumerate(processed_chunks):
                chunk_text_to_analyze = chunk_data.get('text', '')
                current_chunk_metadata = chunk_data.get('metadata', {}) # Keep existing metadata

                if chunk_text_to_analyze:
                    try:
                        analysis_text_for_chunk = analyze(
                            api_name=api_name,
                            input_data=chunk_text_to_analyze,
                            input_is_literal_text=True,
                            custom_prompt_arg=custom_prompt,
                            api_key=None,
                            system_message=system_prompt,
                            temp=None,
                            recursive_summarization=False,
                        )
                        if isinstance(analysis_text_for_chunk, str) and analysis_text_for_chunk.strip().lower().startswith("error:"):
                            raise ValueError(analysis_text_for_chunk.strip().split(":", 1)[1].strip())
                        if analysis_text_for_chunk and isinstance(analysis_text_for_chunk, str) and analysis_text_for_chunk.strip():
                            chunk_summaries.append(analysis_text_for_chunk)
                            current_chunk_metadata['analysis'] = analysis_text_for_chunk # Store analysis in chunk metadata
                        else:
                            current_chunk_metadata['analysis'] = None
                            result["warnings"].append(f"Analysis failed for chunk {i+1}: provider returned no analysis.")
                            logging.debug(f"Analysis yielded empty result for chunk {i+1}/{len(processed_chunks)} of {doc_path}.")
                    except _PLAINTEXT_NONCRITICAL_EXCEPTIONS as summ_err:
                        logging.warning(f"Analysis failed for chunk {i+1}/{len(processed_chunks)} of {doc_path}: {summ_err}", exc_info=False)
                        current_chunk_metadata['analysis'] = None
                        result["warnings"].append(f"Analysis failed for chunk {i+1}: {str(summ_err)}")

                # Create a new chunk dict with updated metadata to avoid modifying list while iterating if not careful
                updated_chunk_data = {'text': chunk_text_to_analyze, 'metadata': current_chunk_metadata}
                analyzed_chunks_for_result.append(updated_chunk_data)

            result["chunks"] = analyzed_chunks_for_result # Update with chunks that may now have analysis in metadata

            # Combine summaries if generated
            if chunk_summaries:
                if summarize_recursively and len(chunk_summaries) > 1:
                    logging.info(f"Performing recursive analysis on {len(chunk_summaries)} chunk summaries for {doc_path}.")
                    try:
                         final_analysis_text = analyze(
                             api_name=api_name,
                             input_data="\n\n---\n\n".join(chunk_summaries),
                             input_is_literal_text=True,
                             custom_prompt_arg=custom_prompt or "Provide a concise overall summary of the following text sections.",
                             api_key=None,
                             system_message=system_prompt,
                             temp=None,
                             recursive_summarization=False, # Final pass
                         )
                         if isinstance(final_analysis_text, str) and final_analysis_text.strip().lower().startswith("error:"):
                             raise ValueError(final_analysis_text.strip().split(":", 1)[1].strip())
                         if not final_analysis_text or not final_analysis_text.strip():
                            logging.warning(f"Recursive analysis for {doc_path} yielded empty result. Falling back to joined summaries.")
                            final_analysis_text = "\n\n---\n\n".join(chunk_summaries)
                            result["warnings"].append("Recursive analysis yielded empty result.")
                         else:
                             log_counter("document_recursive_analysis_success", labels={"file_path": str(doc_path)})

                    except _PLAINTEXT_NONCRITICAL_EXCEPTIONS as rec_summ_err:
                         logging.error(f"Recursive analysis failed for {doc_path}: {rec_summ_err}", exc_info=True)
                         final_analysis_text = "\n\n---\n\n".join(chunk_summaries)
                         result["warnings"].append(f"Recursive analysis failed: {str(rec_summ_err)}")
                         log_counter("document_recursive_analysis_error", labels={"file_path": str(doc_path), "error": str(rec_summ_err)})
                else:
                    final_analysis_text = "\n\n---\n\n".join(chunk_summaries)
                    if len(chunk_summaries) > 1:
                        logging.info(f"Combined {len(chunk_summaries)} chunk analyses (non-recursive).")
                    else:
                        logging.info("Using single chunk analysis as final analysis.")

            result["analysis"] = final_analysis_text
            log_counter("document_chunks_analyzed", value=len(chunk_summaries), labels={"file_path": str(doc_path)})
            logging.info(f"Analysis processing completed for document {doc_path}.")

        # Log skipped analysis reasons
        elif not perform_analysis:
            logging.info(f"Analysis disabled for {doc_path}.")
        elif not api_name:
            logging.warning(f"Analysis skipped for {doc_path}: API name missing.")
            result["warnings"].append("Analysis was not run: choose an analysis provider.")
        elif not processed_chunks:
            logging.warning(f"Analysis skipped for {doc_path}: No processable chunks available.")
            result["warnings"].append("Analysis was not run: no processable content is available.")
        else:
            logging.warning(f"Analysis skipped for {doc_path} due to unknown condition.")


        # Determine final status (Success or Warning)
        if not result["warnings"]:
            result["status"] = "Success"
        else:
            if result["status"] != "Warning": # Avoid overwriting if already Warning due to empty content
                 result["status"] = "Warning"

        log_counter(f"document_processing_{result['status'].lower()}", labels={"file_path": str(doc_path)})

    except ValueError as ve: # Catch specific conversion/empty file errors from convert_document_to_text
        logging.error(f"Processing error for {doc_path}: {ve}", exc_info=False) # Log less verbosely
        result["status"] = "Error"
        result["error"] = str(ve)
        log_counter("document_processing_error", labels={"file_path": str(doc_path), "error": "ValueError"})
    except PandocMissing as pm_err: # Catch PandocMissing specifically
        logging.error(f"Pandoc not found during processing for {doc_path}: {pm_err}", exc_info=False)
        result["status"] = "Error"
        result["error"] = str(pm_err) # Include specific message
        log_counter("document_processing_error", labels={"file_path": str(doc_path), "error": "PandocMissing"})
    except _PLAINTEXT_NONCRITICAL_EXCEPTIONS as e:
        logging.exception(f"Unexpected error processing document {doc_path}: {str(e)}")
        result["status"] = "Error"
        result["error"] = "Document processing failed"
        log_counter("document_processing_error", labels={"file_path": str(doc_path), "error": type(e).__name__})

    # Ensure warnings list is None if empty for cleaner JSON output
    if not result["warnings"]:
        result["warnings"] = None

    end_time_func = time.perf_counter()
    processing_time = end_time_func - start_time_func
    log_histogram("document_processing_duration", processing_time, labels={"file_path": str(doc_path), "status": result["status"]})

    logging.info(f"Document '{result.get('metadata',{}).get('title', doc_path.name)}' processed with status: {result['status']} in {processing_time:.2f}s")

    return result

#
# End of Plaintext_Files.py
#######################################################################################################################
