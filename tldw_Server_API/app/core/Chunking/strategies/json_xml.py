# strategies/json_xml.py
"""
JSON and XML chunking strategies.
Handles structured data formats while preserving structure and relationships.
"""

import json
import re
from collections.abc import Iterator
from typing import Any, NamedTuple

from loguru import logger

from ..base import BaseChunkingStrategy, ChunkMetadata, ChunkResult
from ..exceptions import InvalidInputError
from ..security_logger import get_security_logger
from ._xml_source import read_xml_source, xml_windows


# Local helpers to read optional configuration from config.txt / env
def _get_chunking_bool(key: str, default: bool) -> bool:
    try:
        import os
        from tldw_Server_API.app.core.testing import is_truthy
        v = os.getenv(key.upper())
        if v is None:
            from tldw_Server_API.app.core.config import load_comprehensive_config
            cp = load_comprehensive_config()
            if hasattr(cp, 'has_section') and cp.has_section('Chunking'):
                v = cp.get('Chunking', key, fallback=str(default))
        s = str(v).strip().lower() if v is not None else str(default).lower()
        return is_truthy(s)
    except (ImportError, AttributeError, KeyError, ValueError) as e:
        logger.debug(f"_get_chunking_bool: config lookup failed for '{key}', using default={default}: {e}")
        return default

def _get_chunking_str(key: str, default: str) -> str:
    try:
        import os
        v = os.getenv(key.upper())
        if v is None:
            from tldw_Server_API.app.core.config import load_comprehensive_config
            cp = load_comprehensive_config()
            if hasattr(cp, 'has_section') and cp.has_section('Chunking'):
                v = cp.get('Chunking', key, fallback=default)
        return str(v) if v is not None else default
    except (ImportError, AttributeError, KeyError, ValueError) as e:
        logger.debug(f"_get_chunking_str: config lookup failed for '{key}', using default='{default}': {e}")
        return default
# Precompiled XML security patterns (ASCII-only)
_DOCTYPE_SYSTEM_RE = re.compile(r'<!DOCTYPE\s+[^>]*\bSYSTEM\b', re.IGNORECASE)
_ENTITY_DECL_RE = re.compile(r'<!ENTITY\b', re.IGNORECASE)


def _contains_unsafe_xml_decls(text: str) -> bool:
    """Return True if XML text contains unsafe DOCTYPE SYSTEM or ENTITY declarations."""
    if not text:
        return False
    return bool(_DOCTYPE_SYSTEM_RE.search(text) or _ENTITY_DECL_RE.search(text))


class _JSONMember(NamedTuple):
    key: str | None
    start: int
    value_start: int
    end: int


_JSON_WHITESPACE = re.compile(r"\s*")


def _skip_json_whitespace(source: str, start: int = 0) -> int:
    match = _JSON_WHITESPACE.match(source, start)
    return match.end() if match is not None else start


def _json_members(source: str, start: int) -> Iterator[_JSONMember]:
    """Read member coordinates from one already validated JSON container."""
    decoder = json.JSONDecoder()
    is_object = source[start] == "{"
    cursor = _skip_json_whitespace(source, start + 1)
    while source[cursor] not in "]}":
        member_start = cursor
        key = None
        if is_object:
            key, after_key = decoder.raw_decode(source, cursor)
            colon = _skip_json_whitespace(source, after_key)
            cursor = _skip_json_whitespace(source, colon + 1)
        end = decoder.raw_decode(source, cursor)[1]
        yield _JSONMember(key, member_start, cursor, end)
        cursor = _skip_json_whitespace(source, end)
        if source[cursor] == ",":
            cursor = _skip_json_whitespace(source, cursor + 1)


class JSONChunkingStrategy(BaseChunkingStrategy):
    """
    Chunks JSON data while preserving structure.
    Supports both arrays and objects with configurable chunking keys.
    """

    MAX_JSON_SIZE = 50_000_000  # 50MB limit for security

    def __init__(self, language: str = 'en'):
        """
        Initialize JSON chunking strategy.

        Args:
            language: Language code (not used for JSON but kept for consistency)
        """
        super().__init__(language)
        logger.debug("JSONChunkingStrategy initialized")

    def chunk(self,
              text: str,
              max_size: int,
              overlap: int = 0,
              **options) -> list[str]:
        """
        Chunk JSON data.

        Args:
            text: JSON string to chunk
            max_size: Maximum items/keys per chunk
            overlap: Number of items/keys to overlap
            **options: Additional options:
                - chunkable_key: Key to chunk in dict (default: 'data')
                - preserve_metadata: Keep non-chunked keys in each chunk
                - output_format: 'json' or 'text'

        Returns:
            List of JSON strings or text representations
        """
        if not self.validate_parameters(text, max_size, overlap):
            return []

        # Security check
        if len(text) > self.MAX_JSON_SIZE:
            raise InvalidInputError(
                f"JSON text size ({len(text)} bytes) exceeds maximum "
                f"allowed size ({self.MAX_JSON_SIZE} bytes)"
            )

        # Quick, non-parsing nesting depth guard to avoid recursion bombs
        # Only counts braces/brackets outside of string literals
        def _estimate_nesting_depth(s: str, limit: int = 2000) -> None:
            in_str = False
            esc = False
            depth = 0
            for ch in s:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch in '{[':
                        depth += 1
                        if depth > limit:
                            raise InvalidInputError(f"JSON nesting depth exceeds safe limit ({limit})")
                    elif ch in '}]' and depth > 0:
                        depth -= 1

        try:
            _estimate_nesting_depth(text, limit=2000)
        except InvalidInputError:
            # Propagate as intended security validation error
            raise
        except (MemoryError, RecursionError) as e:
            # If our estimator runs out of memory or stack, the JSON is likely too deep
            logger.warning(f"JSON nesting depth check failed with {type(e).__name__}, continuing to parser")
        except (TypeError, ValueError) as e:
            # If our estimator fails for other reasons, continue to json.loads which will raise appropriately
            logger.debug(f"JSON nesting depth estimation failed: {e}")

        # Parse JSON
        try:
            json_data = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as e:
            # RecursionError can occur with extremely deep nesting; surface as InvalidInputError
            logger.error(f"Invalid or excessively nested JSON data: {e}")
            raise InvalidInputError(f"Invalid or excessively nested JSON data: {e}") from e

        # Get options
        output_format = options.get('output_format', 'json')

        # Chunk based on JSON type
        if isinstance(json_data, list):
            chunks = self._chunk_json_list(json_data, max_size, overlap, **options)
        elif isinstance(json_data, dict):
            chunks = self._chunk_json_dict(json_data, max_size, overlap, **options)
        else:
            raise InvalidInputError(
                "JSON must be a top-level array or object. "
                f"Got: {type(json_data).__name__}"
            )

        # Convert to requested format
        if output_format == 'json':
            return [json.dumps(chunk, indent=2) for chunk in chunks]
        else:
            return [self._json_to_text(chunk) for chunk in chunks]

    def chunk_with_metadata(self,
                            text: str,
                            max_size: int,
                            overlap: int = 0,
                            **options) -> list[ChunkResult]:
        """Chunk JSON and return metadata with source offsets aligned to the original text.

        Note: `output_format` affects metadata only. Chunk text is always sourced
        from the original JSON string slice for reliable offsets.
        """
        if not self.validate_parameters(text, max_size, overlap):
            return []

        if len(text) > self.MAX_JSON_SIZE:
            raise InvalidInputError(
                f"JSON text size ({len(text)} bytes) exceeds maximum "
                f"allowed size ({self.MAX_JSON_SIZE} bytes)"
            )

        def _estimate_nesting_depth(s: str, limit: int = 2000) -> None:
            in_str = False
            esc = False
            depth = 0
            for ch in s:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == '\\':
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch in '{[':
                        depth += 1
                        if depth > limit:
                            raise InvalidInputError(f"JSON nesting depth exceeds safe limit ({limit})")
                    elif ch in '}]' and depth > 0:
                        depth -= 1

        _estimate_nesting_depth(text, limit=2000)

        try:
            json_data = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as e:
            logger.error(f"Invalid or excessively nested JSON data: {e}")
            raise InvalidInputError(f"Invalid or excessively nested JSON data: {e}") from e

        output_format = options.get('output_format', 'json')
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        if overlap >= max_size:
            logger.warning(f"Overlap {overlap} >= max_size {max_size}. Setting to 0.")
            overlap = 0

        results: list[ChunkResult] = []

        def _emit_chunks(spans: list[tuple[int, int]], method_opts: dict[str, Any]) -> None:
            step = max(1, max_size - overlap)
            idx = 0
            for i in range(0, len(spans), step):
                window = spans[i:i + max_size]
                if not window:
                    continue
                start_char = window[0][0]
                end_char = window[-1][1]
                chunk_text = text[start_char:end_char]
                md = ChunkMetadata(
                    index=idx,
                    start_char=start_char,
                    end_char=end_char,
                    word_count=len(chunk_text.split()) if chunk_text else 0,
                    language=self.language,
                    overlap_with_previous=overlap if i > 0 else 0,
                    overlap_with_next=overlap if (i + step) < len(spans) else 0,
                    method='json',
                    options=method_opts,
                )
                results.append(ChunkResult(text=chunk_text, metadata=md))
                idx += 1

        if not isinstance(json_data, (list, dict)):
            raise InvalidInputError(
                "JSON must be a top-level array or object. "
                f"Got: {type(json_data).__name__}"
            )

        start = _skip_json_whitespace(text)
        members = list(_json_members(text, start))
        method_opts = {"output_format": output_format}
        if isinstance(json_data, dict):
            chunkable_key = options.get("chunkable_key", "data")
            method_opts["chunkable_key"] = chunkable_key
            target = json_data.get(chunkable_key)
            if isinstance(target, (list, dict)) and target:
                # json.loads resolves duplicate object keys to their last occurrence.
                selected = next(m for m in reversed(members) if m.key == chunkable_key)
                members = list(_json_members(text, selected.value_start))
            else:
                method_opts["preserve_metadata"] = options.get("preserve_metadata", True)

        _emit_chunks([(member.start, member.end) for member in members], method_opts)
        return results

    def _chunk_json_list(self,
                        json_list: list[Any],
                        max_size: int,
                        overlap: int,
                        **options) -> list[list[Any]]:
        """
        Chunk a JSON array.

        Args:
            json_list: List to chunk
            max_size: Maximum items per chunk
            overlap: Number of items to overlap
            **options: Additional options

        Returns:
            List of chunked arrays
        """
        if max_size <= 0:
            raise ValueError("max_size must be positive")

        if overlap >= max_size:
            logger.warning(f"Overlap {overlap} >= max_size {max_size}. Setting to 0.")
            overlap = 0

        chunks = []
        step = max(1, max_size - overlap)

        for i in range(0, len(json_list), step):
            chunk = json_list[i:i + max_size]
            chunks.append(chunk)

        return chunks

    def _chunk_json_dict(self,
                        json_dict: dict[str, Any],
                        max_size: int,
                        overlap: int,
                        **options) -> list[dict[str, Any]]:
        """
        Chunk a JSON object.

        Args:
            json_dict: Dictionary to chunk
            max_size: Maximum keys per chunk
            overlap: Number of keys to overlap
            **options: Additional options including 'chunkable_key'

        Returns:
            List of chunked dictionaries
        """
        chunkable_key = options.get('chunkable_key', 'data')
        preserve_metadata = options.get('preserve_metadata', True)
        # Global toggle to emit a single metadata reference instead of repeating
        single_ref = bool(options.get('single_metadata_reference', _get_chunking_bool('json_single_metadata_reference', False)))
        ref_key = str(options.get('metadata_reference_key', _get_chunking_str('json_metadata_reference_key', '__meta_ref__')))

        # Check if chunkable key exists and is dict or list
        if chunkable_key not in json_dict:
            # If no chunkable key, chunk the entire dict by keys
            return self._chunk_dict_by_keys(json_dict, max_size, overlap)

        chunkable_data = json_dict[chunkable_key]

        if isinstance(chunkable_data, list):
            # Chunk the list within the dict
            chunked_lists = self._chunk_json_list(chunkable_data, max_size, overlap)

            chunks = []
            meta_payload = {k: v for k, v in json_dict.items() if k != chunkable_key}
            meta_ref_id = None
            if preserve_metadata and single_ref and meta_payload:
                # Stable reference id based on metadata payload
                try:
                    import hashlib as _hash
                    meta_ref_id = _hash.sha1(
                        json.dumps(meta_payload, sort_keys=True).encode('utf-8'),
                        usedforsecurity=False,
                    ).hexdigest()[:12]
                except (TypeError, ValueError, json.JSONDecodeError) as e:
                    logger.debug(f"Failed to generate metadata reference hash: {e}")
                    meta_ref_id = 'meta'
                # Emit a leading metadata chunk
                chunks.append({ref_key: meta_ref_id, 'metadata': meta_payload})
            for chunk_list in chunked_lists:
                if preserve_metadata:
                    if single_ref and meta_ref_id is not None:
                        new_chunk = {chunkable_key: chunk_list, ref_key: meta_ref_id}
                    else:
                        # Keep other keys
                        new_chunk = json_dict.copy()
                        new_chunk[chunkable_key] = chunk_list
                else:
                    new_chunk = {chunkable_key: chunk_list}
                chunks.append(new_chunk)

            return chunks

        elif isinstance(chunkable_data, dict):
            # Chunk the nested dict
            chunked_dicts = self._chunk_dict_by_keys(chunkable_data, max_size, overlap)

            chunks = []
            meta_payload = {k: v for k, v in json_dict.items() if k != chunkable_key}
            meta_ref_id = None
            if preserve_metadata and single_ref and meta_payload:
                try:
                    import hashlib as _hash
                    meta_ref_id = _hash.sha1(
                        json.dumps(meta_payload, sort_keys=True).encode('utf-8'),
                        usedforsecurity=False,
                    ).hexdigest()[:12]
                except (TypeError, ValueError, json.JSONDecodeError) as e:
                    logger.debug(f"Failed to generate metadata reference hash: {e}")
                    meta_ref_id = 'meta'
                chunks.append({ref_key: meta_ref_id, 'metadata': meta_payload})
            for chunk_dict in chunked_dicts:
                if preserve_metadata:
                    if single_ref and meta_ref_id is not None:
                        new_chunk = {chunkable_key: chunk_dict, ref_key: meta_ref_id}
                    else:
                        new_chunk = json_dict.copy()
                        new_chunk[chunkable_key] = chunk_dict
                else:
                    new_chunk = {chunkable_key: chunk_dict}
                chunks.append(new_chunk)

            return chunks
        else:
            # Can't chunk this key's value
            logger.warning(f"Chunkable key '{chunkable_key}' is not a list or dict")
            return [json_dict]


    def _chunk_dict_by_keys(self,
                           data_dict: dict[str, Any],
                           max_size: int,
                           overlap: int) -> list[dict[str, Any]]:
        """
        Chunk a dictionary by its keys.

        Args:
            data_dict: Dictionary to chunk
            max_size: Maximum keys per chunk
            overlap: Number of keys to overlap

        Returns:
            List of chunked dictionaries
        """
        if max_size <= 0:
            raise ValueError("max_size must be positive")

        if overlap >= max_size:
            logger.warning(f"Overlap {overlap} >= max_size {max_size}. Setting to 0.")
            overlap = 0

        all_keys = list(data_dict.keys())
        chunks = []
        step = max(1, max_size - overlap)

        for i in range(0, len(all_keys), step):
            chunk_keys = all_keys[i:i + max_size]
            chunk_dict = {k: data_dict[k] for k in chunk_keys}
            chunks.append(chunk_dict)

        return chunks

    def _json_to_text(self, json_obj: Any) -> str:
        """
        Convert JSON object to human-readable text.

        Args:
            json_obj: JSON object to convert

        Returns:
            Text representation
        """
        if isinstance(json_obj, dict):
            lines = []
            for key, value in json_obj.items():
                if isinstance(value, (dict, list)):
                    lines.append(f"{key}: {json.dumps(value, indent=2)}")
                else:
                    lines.append(f"{key}: {value}")
            return '\n'.join(lines)
        elif isinstance(json_obj, list):
            return '\n'.join([str(item) for item in json_obj])
        else:
            return str(json_obj)


class XMLChunkingStrategy(BaseChunkingStrategy):
    """
    Chunks XML data while preserving structure and hierarchy.
    """

    MAX_XML_SIZE = 50_000_000  # 50MB limit for security

    def __init__(self, language: str = 'en'):
        """
        Initialize XML chunking strategy.

        Args:
            language: Language code for text content
        """
        super().__init__(language)
        self._security_logger = get_security_logger()
        logger.debug("XMLChunkingStrategy initialized")

    def chunk(self,
              text: str,
              max_size: int,
              overlap: int = 0,
              **options) -> list[str]:
        """
        Chunk XML data.

        Args:
            text: XML string to chunk
            max_size: Maximum words in content per chunk
            overlap: Number of XML elements to overlap
            **options: Additional options:
                - preserve_structure: Keep parent elements
                - output_format: 'xml' or 'text'
                - include_paths: Include element paths in output

        Returns:
            List of XML strings or text representations
        """
        return [result.text for result in self.chunk_with_metadata(text, max_size, overlap, **options)]

    def chunk_with_metadata(
        self, text: str, max_size: int, overlap: int = 0, **options
    ) -> list[ChunkResult]:
        """Return decoded text or valid XML fragments with lexical source ranges."""
        if not self.validate_parameters(text, max_size, overlap):
            return []
        if len(text) > self.MAX_XML_SIZE:
            raise InvalidInputError(
                f"XML text size ({len(text)} bytes) exceeds maximum "
                f"allowed size ({self.MAX_XML_SIZE} bytes)"
            )

        if _contains_unsafe_xml_decls(text):
            logger.error("XML contains unsafe DOCTYPE SYSTEM or ENTITY declaration")
            self._security_logger.log_xxe_attempt(text[:500], source="xml_chunk")
            raise InvalidInputError("XML contains unsafe DOCTYPE SYSTEM or ENTITY declaration which is not allowed for security reasons")
        try:
            from defusedxml import common as defused_common
            from defusedxml.ElementTree import ParseError
        except ImportError:
            raise InvalidInputError("Secure XML parsing requires the 'defusedxml' package.") from None

        try:
            document = read_xml_source(text)
        except defused_common.DefusedXmlException as e:
            logger.error(f"Blocked potential XXE attack: {e}")
            raise InvalidInputError(f"XML contains forbidden constructs (potential XXE attack): {e}") from None
        except ParseError as e:
            logger.error(f"Invalid XML data: {e}")
            raise InvalidInputError(f"Invalid XML data: {e}") from e

        output_format = options.get("output_format", "text")
        include_paths = options.get("include_paths", True)
        results = []
        for index, window in enumerate(xml_windows(document.contents, max_size, overlap)):
            if output_format == "xml":
                rendered = document.fragment(window)
            elif include_paths:
                rendered = "\n".join(f"[{document.path(entry)}]: {entry.text.strip()}" for entry in window)
            else:
                rendered = "\n".join(entry.text.strip() for entry in window)
            metadata = ChunkMetadata(
                index=index,
                start_char=window[0].start,
                end_char=window[-1].end,
                word_count=len(rendered.split()),
                language=self.language,
                method="xml",
                options={"output_format": output_format, "include_paths": include_paths},
            )
            results.append(ChunkResult(text=rendered, metadata=metadata))
        return results
