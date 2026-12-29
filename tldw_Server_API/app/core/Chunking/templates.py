# templates.py
"""
Template-based chunking system for flexible processing pipelines.
Provides a way to define reusable chunking strategies with preprocessing
and postprocessing stages.
"""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Literal, Optional, get_args

from loguru import logger

from tldw_Server_API.app.core.testing import is_truthy

# Pre-compiled regex patterns for common operations (performance optimization)
_RE_MULTI_SPACE = re.compile(r'[ \t]+')
_RE_CRLF = re.compile(r'\r\n')


@lru_cache(maxsize=16)
def _get_linebreak_pattern(max_breaks: int) -> re.Pattern:
    """Get compiled regex for limiting consecutive line breaks (cached)."""
    return re.compile(r'\n{' + str(max_breaks + 1) + ',}')


from .chunker import Chunker
from .exceptions import TemplateError
from .regex_safety import check_pattern as _rx_check
from .regex_safety import safe_finditer, safe_search, safe_sub

_TEMPLATE_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    re.error,
    json.JSONDecodeError,
)


def _coerce_bool_option(value: Any, default: bool = False) -> bool:
    """Normalize loose template options into stable booleans."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return is_truthy(value.strip().lower())
    return bool(value)


# These two stage vocabularies drive both API validation and processor registration.
PreprocessingOperation = Literal[
    "normalize_whitespace", "remove_headers", "extract_sections", "clean_markdown", "detect_language",
]
PostprocessingOperation = Literal["add_overlap", "filter_empty", "merge_small", "add_metadata", "format_chunks"]


def normalize_stage_operation(operation: Any) -> Any:
    """Resolve stored type/params and operation/config with the processor's original precedence."""
    if not isinstance(operation, dict):
        return operation
    normalized = operation.copy()
    legacy_name = normalized.pop("type", None)
    if legacy_name:
        normalized["operation"] = legacy_name
    legacy_params = normalized.pop("params", None)
    if legacy_params is not None:
        normalized["config"] = legacy_params
    elif normalized.get("config") is None:
        normalized["config"] = {}
    return normalized


@dataclass
class TemplateStage:
    """Represents a stage in the chunking pipeline."""
    name: str  # 'preprocess', 'chunk', 'postprocess'
    operations: list[dict[str, Any]] = field(default_factory=list)
    enabled: bool = True


@dataclass
class ChunkingTemplate:
    """Defines a complete chunking strategy template."""
    name: str
    description: str = ""
    base_method: str = "words"  # Default chunking method
    stages: list[TemplateStage] = field(default_factory=list)
    default_options: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


_OPTION_ALIASES: tuple[tuple[str, str], ...] = (
    ("json_chunkable_data_key", "chunkable_key"),
    ("semantic_similarity_threshold", "similarity_threshold"),
    ("tokenizer_name_or_path", "tokenizer_name"),
    ("proposition_min_proposition_length", "min_proposition_length"),
    ("proposition_aggressiveness", "aggressiveness"),
    ("proposition_engine", "engine"),
    ("proposition_prompt_profile", "prompt_profile"),
)
_WINDOW_OVERLAP_METHODS = frozenset(
    {"words", "sentences", "tokens", "paragraphs", "propositions", "json", "json_list", "fixed_size"}
)
_RESERVED_TEMPLATE_KWARGS = frozenset({"text", "template"})


def resolve_chunk_options(
    operation: dict[str, Any],
    overrides: dict[str, Any],
    *,
    method: str,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply explicit request values last, including zero and False."""
    layers = [
        {
            k: v
            for k, v in (layer or {}).items()
            if v is not None and k not in _RESERVED_TEMPLATE_KWARGS
        }
        for layer in (
            defaults,
            operation.get("config"),
            operation.get("params"),
            {k: v for k, v in operation.items() if k not in {"config", "params"}},
            overrides,
        )
    ]
    explicit = layers[-1]
    options: dict[str, Any] = {"method": method, "max_size": 400}
    # Synchronize public and strategy-native aliases per layer so later layers always win.
    for layer in layers:
        options.update(layer)
        for public, native in _OPTION_ALIASES:
            if public in layer:
                options[public] = options[native] = layer[public]
            elif native in layer:
                options[public] = options[native] = layer[native]
    raw_max = options["max_size"]
    raw_overlap = options.get("overlap", 50)
    if isinstance(raw_max, bool) or isinstance(raw_overlap, bool):
        raise ValueError("Invalid template size or overlap")
    # Preserve the chunker's clamp when the default overlap exceeds a small window.
    maximum = options["max_size"] = int(raw_max)
    overlap = int(raw_overlap)
    if maximum <= 0 or overlap < 0:
        raise ValueError("Invalid template size or overlap")
    if "overlap" not in options or ("max_size" in explicit and "overlap" not in explicit):
        overlap = min(overlap, maximum - 1)
    elif options.get("method") in _WINDOW_OVERLAP_METHODS and overlap >= maximum:
        raise ValueError(
            f"Overlap ({overlap}) must be less than max_size ({maximum}) for method '{options.get('method')}'."
        )
    options["overlap"] = overlap
    options["hierarchical"] = _coerce_bool_option(
        options.get("hierarchical"), default=bool(options.get("hierarchical_template"))
    )
    return options


def _transformed_chunk(text: str, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep original, ordered source metadata without claiming a contiguous output span."""
    if len(inputs) == 1 and text == inputs[0]["text"]:
        return inputs[0]
    if all(not row["metadata"] for row in inputs):
        return {"text": text, "metadata": {}}
    is_hierarchical = any(
        key in row["metadata"]
        for row in inputs
        for key in ("ancestry_titles", "section_path", "start_offset", "end_offset", "source_chunks")
    )
    if not is_hierarchical:
        # Rolling summaries map to source sentences even after one-to-one formatting.
        if len(inputs) == 1 and "start_index" in inputs[0]["metadata"]:
            return {"text": text, "metadata": inputs[0]["metadata"]}
        return {"text": text, "metadata": {"offsets_valid": False}}
    sources = {}
    for row in inputs:
        metadata = row["metadata"]
        for source in metadata.get("source_chunks", [metadata]):
            sources[id(source)] = source
    return {
        "text": text,
        "metadata": {
            "offsets_valid": False,
            "start_offset": None,
            "end_offset": None,
            "source_chunks": list(sources.values()),
        },
    }


class TemplateProcessor:
    """Processes text through template-defined chunking pipelines."""

    def __init__(self, chunker: Optional[Chunker] = None):
        """Initialize the template processor.

        Args:
            chunker: Optional preconfigured Chunker instance (e.g., with LLM hooks)
        """
        self._operations: dict[str, Callable] = {}
        self._register_builtin_operations()
        self._chunker = chunker

        logger.debug("TemplateProcessor initialized")

    def _get_chunker(self) -> Chunker:
        """Get a chunker instance (fresh per call unless one was provided)."""
        if self._chunker is not None:
            return self._chunker
        return Chunker()

    def _register_builtin_operations(self):
        """Register built-in preprocessing and postprocessing operations."""
        for name in (*get_args(PreprocessingOperation), *get_args(PostprocessingOperation)):
            self.register_operation(name, getattr(self, f"_{name}"))

    def register_operation(self, name: str, func: Callable):
        """
        Register a custom operation.

        Args:
            name: Operation name
            func: Function to execute (signature: func(data, options) -> data)
        """
        self._operations[name] = func
        logger.debug(f"Registered operation: {name}")

    def process_template(self,
                        text: str,
                        template: ChunkingTemplate,
                        **options) -> list[dict[str, Any]]:
        """
        Process text through a template pipeline.

        Args:
            text: Text to process
            template: Template defining the pipeline
            **options: Additional options overriding template defaults

        Returns:
            List of processed chunks
        """
        # Merge options with template defaults
        final_options = {**template.default_options, **options}

        # Initialize data that flows through pipeline
        data: dict[str, Any] = {"text": text, "chunks": [], "metadata": {}}

        # Process each stage
        for stage in template.stages:
            if not stage.enabled:
                continue

            logger.debug(f"Processing stage: {stage.name}")

            if stage.name == "preprocess":
                data = self._run_preprocess_stage(data, stage, final_options)
                data["source_changed"] = data["text"] != text
            elif stage.name == "chunk":
                data = self._run_chunk_stage(data, stage, options, template)
            elif stage.name == "postprocess":
                data = self._run_postprocess_stage(data, stage, final_options)
            else:
                logger.warning(f"Unknown stage: {stage.name}")

        # Section lists are document-wide. Emit them once even for very large hierarchies.
        document = data["metadata"]
        sections = document.pop("sections", None)
        if data["text"] != text:
            document["offset_reference"] = "preprocessed"
        chunks: list[dict[str, Any]] = data["chunks"]
        for index, row in enumerate(chunks):
            metadata = {**document, **row["metadata"]}
            if sections is not None:
                if index == 0:
                    metadata["sections"] = sections
                else:
                    metadata["sections_chunk_index"] = 0
            row["metadata"] = metadata
        return chunks

    def _run_preprocess_stage(self,
                             data: dict[str, Any],
                             stage: TemplateStage,
                             options: dict[str, Any]) -> dict[str, Any]:
        """Run preprocessing operations on text.

        Supports both {"type", "params"} and {"operation", "config"} schemas.
        """
        text = data["text"]

        for operation in stage.operations:
            operation = normalize_stage_operation(operation)
            op_name = operation.get("operation")
            op_options = {**options, **operation["config"]}

            if op_name in self._operations:
                logger.debug(f"Running preprocessing: {op_name}")
                result = self._operations[op_name](text, op_options)

                # Handle different return types
                if isinstance(result, str):
                    text = result
                elif isinstance(result, dict):
                    text = result.get("text", text)
                    data["metadata"].update(result.get("metadata", {}))
            else:
                logger.warning(f"Unknown operation: {op_name}")

        data["text"] = text
        return data

    def _run_chunk_stage(
        self,
        data: dict[str, Any],
        stage: TemplateStage,
        options: dict[str, Any],
        template: ChunkingTemplate,
    ) -> dict[str, Any]:
        """Run the selected strategy once with the same settings on either output path."""
        if len(stage.operations) > 1:
            logger.warning("Chunk stage defines multiple operations; only the first will be applied")
        settings = resolve_chunk_options(
            stage.operations[0] if stage.operations else {},
            options,
            method=template.base_method,
            defaults=template.default_options,
        )
        standard = {key: settings.pop(key, None) for key in ("method", "max_size", "overlap", "language")}
        hierarchy = settings.pop("hierarchical_template", None)
        hierarchical = settings.pop("hierarchical")
        # Provider hooks belong to the configured Chunker, never to persisted or client options.
        for key in ("classifier", "llm_config", "llm_call_func", "llm_options_for_internal_steps"):
            settings.pop(key, None)
        chunker = self._get_chunker()
        if hierarchical:
            chunks = chunker.chunk_text_hierarchical_flat(
                text=data["text"],
                **standard,
                template=hierarchy,
                method_options=settings,
            )
        elif standard["method"] == "rolling_summarize":
            summaries = chunker.chunk_text_with_metadata(text=data["text"], **standard, **settings)
            chunks = [
                {"text": item.text, "metadata": (
                    {"offsets_valid": False} if data.get("source_changed") else
                    {"start_index": item.metadata.start_char, "end_index": item.metadata.end_char}
                )}
                for item in summaries
            ]
        else:
            chunks = chunker.chunk_text(text=data["text"], **standard, **settings)
        data["chunks"] = [{"text": item, "metadata": {}} if isinstance(item, str) else item for item in chunks]
        return data

    def _run_postprocess_stage(
        self, data: dict[str, Any], stage: TemplateStage, options: dict[str, Any]
    ) -> dict[str, Any]:
        """Preserve records through filtering and retain input provenance on transformations."""
        rows = data["chunks"]
        for operation in stage.operations:
            operation = normalize_stage_operation(operation)
            name = operation.get("operation")
            process = self._operations.get(name)
            if process is None:
                logger.warning(f"Unknown operation: {name}")
                continue
            config = {**options, **operation["config"]}
            if process == self._filter_empty:
                rows = self._filter_empty(rows, config)
            elif process == self._merge_small:
                rows = [
                    _transformed_chunk(text, rows[start:stop])
                    for start, stop, text in self._merge_groups([row["text"] for row in rows], config)
                ]
            else:
                # Custom operations retain their original list-of-strings interface.
                texts = process([row["text"] for row in rows], config)
                if len(texts) != len(rows):
                    rows = [{"text": text, "metadata": {"offsets_valid": False}} for text in texts]
                    continue
                overlap = process == self._add_overlap and config.get("size", 50) > 0
                rows = [
                    _transformed_chunk(text, rows[i - 1 : i + 1] if overlap and i else [rows[i]])
                    for i, text in enumerate(texts)
                ]
        data["chunks"] = rows
        return data

    # Built-in preprocessing operations
    def _normalize_whitespace(self, text: str, options: dict[str, Any]) -> str:
        """Normalize whitespace in text."""
        # Replace multiple spaces with single space (using cached pattern)
        text = _RE_MULTI_SPACE.sub(' ', text)
        # Normalize line breaks (using cached pattern)
        text = _RE_CRLF.sub('\n', text)
        # Remove excessive line breaks (coerce provided value to int safely)
        try:
            max_breaks = int(options.get("max_line_breaks", 2))
        except (TypeError, ValueError):
            max_breaks = 2
        # Use cached compiled pattern for line break normalization
        linebreak_pattern = _get_linebreak_pattern(max_breaks)
        text = linebreak_pattern.sub('\n' * max_breaks, text)
        return text.strip()

    def _remove_headers(self, text: str, options: dict[str, Any]) -> str:
        """Remove headers/footers from text."""
        patterns = options.get("patterns", [])
        for pattern in patterns:
            try:
                # Validate and compile safely
                err = _rx_check(pattern, max_len=256)
                if err:
                    logger.warning("Skipping unsafe header pattern")
                    continue
                text = safe_sub(re.compile(pattern, re.MULTILINE), "", text)
            except _TEMPLATE_NONCRITICAL_EXCEPTIONS:
                logger.warning("Failed to apply header removal pattern, skipping")
        return text

    def _extract_sections(self, text: str, options: dict[str, Any]) -> dict[str, Any]:
        """Extract sections from text and store as metadata."""
        raw_pat = options.get("pattern", r'^#+\s+(.+)$')
        section_pattern = r'^#+\s+(.+)$'
        try:
            err = _rx_check(raw_pat, max_len=256)
            if not err:
                section_pattern = str(raw_pat)
            else:
                logger.warning("Unsafe section pattern provided, using default")
        except _TEMPLATE_NONCRITICAL_EXCEPTIONS:
            # Fall back to default
            pass
        sections = []

        try:
            for match in safe_finditer(re.compile(section_pattern, re.MULTILINE), text):
                try:
                    title = match.group(1)
                except (AttributeError, IndexError):
                    # If no capture group provided, use whole match
                    title = match.group(0)
                sections.append({
                    "title": title,
                    "position": match.start()
                })
        except _TEMPLATE_NONCRITICAL_EXCEPTIONS:
            sections.clear()
            logger.warning("Section extraction failed or timed out, returning empty sections")

        return {
            "text": text,
            "metadata": {"sections": sections}
        }

    def _clean_markdown(self, text: str, options: dict[str, Any]) -> str:
        """Clean markdown formatting from text."""
        if options.get("remove_links", False):
            # Remove markdown links but keep text
            text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

        if options.get("remove_images", False):
            # Remove markdown images
            text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', text)

        if options.get("remove_formatting", False):
            # Remove bold/italic
            text = re.sub(r'\*{1,2}([^\*]+)\*{1,2}', r'\1', text)
            text = re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', text)

        return text

    def _detect_language(self, text: str, options: dict[str, Any]) -> dict[str, Any]:
        """Detect text language and store as metadata."""
        # Simplified language detection based on character patterns
        language = "en"  # Default

        # Check for common non-English patterns
        if re.search(r'[\u4e00-\u9fff]', text):
            language = "zh"  # Chinese
        elif re.search(r'[\u3040-\u309f\u30a0-\u30ff]', text):
            language = "ja"  # Japanese
        elif re.search(r'[\uac00-\ud7af]', text):
            language = "ko"  # Korean
        elif re.search(r'[\u0600-\u06ff]', text):
            language = "ar"  # Arabic

        return {
            "text": text,
            "metadata": {"detected_language": language}
        }

    # Built-in postprocessing operations
    def _add_overlap(self, chunks: list[str], options: dict[str, Any]) -> list[str]:
        """Add overlap context between chunks."""
        overlap_size = options.get("size", 50)  # characters
        overlap_marker = options.get("marker", "")

        enhanced_chunks = []
        for i, chunk in enumerate(chunks):
            enhanced_chunk = chunk

            # Add end of previous chunk
            if i > 0 and overlap_size > 0:
                prev_end = chunks[i-1][-overlap_size:]
                if overlap_marker:
                    enhanced_chunk = f"{overlap_marker}\n{prev_end}\n{overlap_marker}\n{enhanced_chunk}"
                else:
                    enhanced_chunk = prev_end + enhanced_chunk

            enhanced_chunks.append(enhanced_chunk)

        return enhanced_chunks

    def _filter_empty(self, chunks: list[Any], options: dict[str, Any]) -> list[Any]:
        """Filter out empty or too-small chunks."""
        min_length = options.get("min_length", 10)
        return [row for row in chunks if len((row["text"] if isinstance(row, dict) else row).strip()) >= min_length]

    def _merge_groups(self, chunks: list[str], options: dict[str, Any]) -> Iterator[tuple[int, int, str]]:
        """Yield input ranges alongside the text assembled for each merge."""
        min_size = options.get("min_size", 100)
        separator = options.get("separator", "\n\n")
        start = 0
        size = 0
        for index, text in enumerate(chunks):
            if size and size >= min_size:
                yield start, index, separator.join(chunks[start:index])
                size = 0
            if not size:
                start = index
            size += len(text) + (len(separator) if size else 0)
        if size:
            yield start, len(chunks), separator.join(chunks[start:])

    def _merge_small(self, chunks: list[str], options: dict[str, Any]) -> list[str]:
        """Merge small chunks together."""
        return [text for _, _, text in self._merge_groups(chunks, options)]

    def _add_metadata(self, chunks: list[str], options: dict[str, Any]) -> list[str]:
        """Add metadata to chunks."""
        prefix = options.get("prefix", "")
        suffix = options.get("suffix", "")

        enhanced_chunks = []
        for i, chunk in enumerate(chunks):
            enhanced = chunk

            if prefix:
                enhanced = prefix.format(index=i, total=len(chunks)) + enhanced
            if suffix:
                enhanced = enhanced + suffix.format(index=i, total=len(chunks))

            enhanced_chunks.append(enhanced)

        return enhanced_chunks

    def _format_chunks(self, chunks: list[str], options: dict[str, Any]) -> list[str]:
        """Format chunks according to template."""
        template_str = options.get("template", "{chunk}")

        formatted_chunks = []
        for i, chunk in enumerate(chunks):
            formatted = template_str.format(
                chunk=chunk,
                index=i,
                total=len(chunks)
            )
            formatted_chunks.append(formatted)

        return formatted_chunks


class TemplateManager:
    """Manages loading and saving of chunking templates."""

    def __init__(self, templates_dir: Optional[Path] = None):
        """
        Initialize template manager.

        Args:
            templates_dir: Directory containing template files
        """
        self.templates_dir = templates_dir or Path(__file__).parent / "template_library"
        self.templates_dir.mkdir(parents=True, exist_ok=True)

        self._cache: dict[str, ChunkingTemplate] = {}
        self._processor = TemplateProcessor()

        # Load built-in templates
        self._load_builtin_templates()

        logger.info(f"TemplateManager initialized with dir: {self.templates_dir}")

    def _load_builtin_templates(self):
        """Load built-in template definitions."""
        # Academic paper template
        self.register_template(ChunkingTemplate(
            name="academic_paper",
            description="Template for processing academic papers",
            base_method="sentences",
            stages=[
                TemplateStage("preprocess", [
                    {"type": "normalize_whitespace", "params": {"max_line_breaks": 2}},
                    {"type": "extract_sections", "params": {"pattern": r"^#+\s+(.+)$"}},
                ]),
                TemplateStage("chunk", [
                    {"method": "sentences", "max_size": 5, "overlap": 1}
                ]),
                TemplateStage("postprocess", [
                    {"type": "filter_empty", "params": {"min_length": 20}},
                    {"type": "merge_small", "params": {"min_size": 200}},
                ])
            ],
            default_options={"max_size": 5, "overlap": 1}
        ))

        # Code documentation template
        self.register_template(ChunkingTemplate(
            name="code_documentation",
            description="Template for processing code documentation",
            base_method="structure_aware",
            stages=[
                TemplateStage("preprocess", [
                    {"type": "clean_markdown", "params": {"remove_images": True}},
                ]),
                TemplateStage("chunk", [
                    {"method": "structure_aware", "max_size": 500, "overlap": 50,
                     "params": {"preserve_code_blocks": True, "preserve_headers": True}}
                ]),
                TemplateStage("postprocess", [
                    {"type": "filter_empty", "params": {"min_length": 50}},
                ])
            ]
        ))

        # Chat conversation template
        self.register_template(ChunkingTemplate(
            name="chat_conversation",
            description="Template for processing chat conversations",
            base_method="sentences",
            stages=[
                TemplateStage("preprocess", [
                    {"type": "normalize_whitespace", "params": {"max_line_breaks": 1}},
                ]),
                TemplateStage("chunk", [
                    {"method": "sentences", "max_size": 10, "overlap": 2}
                ]),
                TemplateStage("postprocess", [
                    {"type": "add_overlap", "params": {"size": 100, "marker": "---"}},
                ])
            ]
        ))

    def register_template(self, template: ChunkingTemplate):
        """Register a template in the cache."""
        self._cache[template.name] = template
        logger.debug(f"Registered template: {template.name}")

    def get_template(self, name: str) -> Optional[ChunkingTemplate]:
        """Get a template by name."""
        # Check cache first
        if name in self._cache:
            return self._cache[name]

        # Try to load from file
        template_file = self.templates_dir / f"{name}.json"
        if template_file.exists():
            try:
                return self.load_template(template_file)
            except _TEMPLATE_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Failed to load template {name}: {e}")

        return None

    def load_template(self, path: Path) -> ChunkingTemplate:
        """Load a template from file.

        Supports both the stage-based schema and the simpler
        {preprocessing, chunking, postprocessing} schema used in the DB.
        """
        with open(path, encoding='utf-8') as f:
            data = json.load(f)

        stages: list[TemplateStage] = []

        if "stages" in data:
            # Stage-based schema
            for stage_data in data.get("stages", []):
                stages.append(TemplateStage(
                    name=stage_data["name"],
                    operations=stage_data.get("operations", []),
                    enabled=stage_data.get("enabled", True)
                ))
            base_method = data.get("base_method", "words")
            default_options = data.get("default_options", {})
        else:
            # DB/file schema with preprocessing/chunking/postprocessing
            if 'preprocessing' in data:
                stages.append(TemplateStage(
                    name='preprocess',
                    operations=data.get('preprocessing', []),
                    enabled=True
                ))

            chunk_op = data.get('chunking', {})
            stages.append(TemplateStage(
                name='chunk',
                operations=[chunk_op],
                enabled=True
            ))

            if 'postprocessing' in data:
                stages.append(TemplateStage(
                    name='postprocess',
                    operations=data.get('postprocessing', []),
                    enabled=True
                ))

            base_method = chunk_op.get('method', 'words')
            default_options = chunk_op.get('config', {}) or {}

        template = ChunkingTemplate(
            name=data.get("name", path.stem),
            description=data.get("description", ""),
            base_method=base_method,
            stages=stages,
            default_options=default_options,
            metadata=data.get("metadata", {"tags": data.get("tags", [])})
        )

        # Cache it
        self._cache[template.name] = template
        return template

    def save_template(self, template: ChunkingTemplate, path: Optional[Path] = None):
        """Save a template to file."""
        if path is None:
            path = self.templates_dir / f"{template.name}.json"

        # Convert to JSON-serializable format
        data = {
            "name": template.name,
            "description": template.description,
            "base_method": template.base_method,
            "stages": [
                {
                    "name": stage.name,
                    "operations": stage.operations,
                    "enabled": stage.enabled
                }
                for stage in template.stages
            ],
            "default_options": template.default_options,
            "metadata": template.metadata
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved template {template.name} to {path}")

    def list_templates(self) -> list[str]:
        """List available template names."""
        templates = set(self._cache.keys())

        # Add templates from files
        if self.templates_dir.exists():
            for path in self.templates_dir.glob("*.json"):
                templates.add(path.stem)

        return sorted(templates)

    def process(self, text: str, template_name: str, **options) -> list[str]:
        """
        Process text using a named template.

        Args:
            text: Text to process
            template_name: Name of template to use
            **options: Additional options

        Returns:
            List of processed chunks

        Raises:
            TemplateError: If template not found
        """
        template = self.get_template(template_name)
        if not template:
            raise TemplateError(f"Template not found: {template_name}")

        return self._processor.process_template(text, template, **options)


# ---------------- Classifier & Learner (simple heuristics) ----------------

class TemplateClassifier:
    """Simple metadata-based classifier for choosing a template."""

    @classmethod
    def score(cls, template_cfg: dict[str, Any], *, media_type: Optional[str], title: Optional[str],
              url: Optional[str], filename: Optional[str]) -> float:
        """Return the match score without the priority tie-breaker."""
        return cls.rank(template_cfg, media_type=media_type, title=title, url=url, filename=filename)[0]

    @staticmethod
    def rank(template_cfg: dict[str, Any], *, media_type: Optional[str], title: Optional[str],
             url: Optional[str], filename: Optional[str]) -> tuple[float, int]:
        """Score and rank using one classifier, preferring a nonempty top-level block."""
        if not isinstance(template_cfg, dict):
            return (0.0, 0)
        classifier = template_cfg.get("classifier")
        if not classifier:
            chunking = template_cfg.get("chunking")
            config = chunking.get("config") if isinstance(chunking, dict) else None
            classifier = config.get("classifier") if isinstance(config, dict) else None
        if not isinstance(classifier, dict):
            return (0.0, 0)
        priority = classifier.get("priority", 0)
        if not isinstance(priority, int):
            priority = 0
        score = 0.0
        weight_media, weight_regex = 0.5, 0.5
        # Media type match
        mts = classifier.get('media_types') or []
        if isinstance(mts, list) and media_type:
            score += weight_media if (media_type in mts) else 0.0
        # Regex matches
        regex_hits = 0
        for key, text in (('filename_regex', filename), ('title_regex', title), ('url_regex', url)):
            pat = classifier.get(key)
            if isinstance(pat, str) and pat and text:
                try:
                    # Light guardrails: ignore overlong/unsafe patterns
                    if len(pat) > 128 or _rx_check(pat, max_len=128):
                        continue
                    if safe_search(re.compile(pat, re.IGNORECASE), text):
                        regex_hits += 1
                except _TEMPLATE_NONCRITICAL_EXCEPTIONS:
                    pass
        score += weight_regex * (regex_hits / 3.0)
        # Clamp with min_score if provided
        try:
            min_score = float(classifier.get('min_score', 0.0))
        except (TypeError, ValueError):
            min_score = 0.0
        return (score if score >= min_score else 0.0, priority)


class TemplateLearner:
    """Learn a basic boundary rule-set from an example text."""

    @staticmethod
    def learn_boundaries(example_text: str) -> dict[str, Any]:
        if not isinstance(example_text, str) or not example_text.strip():
            return {"boundaries": []}
        patterns = []
        # Headings like: Chapter 1, Section 2.3, ABSTRACT, REFERENCES, etc.
        patterns.append({"kind": "chapter", "pattern": r"^\s*(Chapter\s+\d+\b)", "flags": "im"})
        patterns.append({"kind": "section", "pattern": r"^\s*(Section\s+\d+(?:\.\d+\b)*\b)", "flags": "im"})
        patterns.append({"kind": "abstract", "pattern": r"^\s*Abstract\b", "flags": "im"})
        patterns.append({"kind": "references", "pattern": r"^\s*References\b", "flags": "im"})
        patterns.append({"kind": "header_atx", "pattern": r"^\s*#{1,6}\s+.+$", "flags": "m"})
        # Reuse the parser's fence handling. Match our fixed candidates one line at a
        # time so whitespace in a heading cannot consume text from the next line.
        from .hierarchical.spans import compute_paragraph_spans

        seen: set[str] = set()
        matchers = {
            rule["kind"]: re.compile(rule["pattern"], re.IGNORECASE if "i" in rule["flags"] else 0)
            for rule in patterns
        }
        for start, end, kind in compute_paragraph_spans(example_text):
            if kind not in {"paragraph", "header_atx"}:
                continue
            for line in example_text[start:end].splitlines():
                for candidate, matcher in matchers.items():
                    if candidate not in seen and matcher.match(line.rstrip()):
                        seen.add(candidate)
                        break
                if len(seen) == len(patterns):
                    return {"boundaries": patterns}
        return {"boundaries": [rule for rule in patterns if rule["kind"] in seen]}
