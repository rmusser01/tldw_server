# Chunking Module - Developer README

This module provides robust, extensible text chunking for ingestion, RAG, embeddings, analytics, and downstream tasks. It includes a strategy registry, hierarchical chunking, and a template system that now supports learning rules from a “seed” document.

## 1. Current Feature Set

- Multi-method chunking: words, sentences, paragraphs, tokens, semantic, json, xml, ebook_chapters, propositions, rolling_summarize, structure_aware, code/code_ast
- Hierarchical chunking: section/block tree + flattening with ancestry preservation
- Template pipeline: preprocessing → chunking → postprocessing, plus classifier/auto-apply and seed-driven rule learning
- Streaming chunking helpers for large inputs with overlap semantics per method
- Language autodetection with script hints; explicit language override supported per call
- Exact span metadata: start/end offsets, indices, relative position; token mapping where available
- Ebook chapter chunking includes nonblank text before the first chapter as `Front matter` (chapter number 0). It uses the configured word limit and overlap. Detected chapters keep their original numbering starting at 1.
- Safe regex handling: compile guards and ambiguity warnings for user-provided patterns
- Metrics hooks and cache with tunable thresholds; graceful no-op when Metrics is unavailable

## 2. Technical Details of Features

### Overview
- Entry point: `Chunker` in `chunker.py` with unified APIs: `process_text`, `chunk_text`, `chunk_text_with_metadata`, `chunk_file_stream`, `chunk_text_hierarchical_tree`, `flatten_hierarchical`, `chunk_text_hierarchical_flat`. Built-in methods include: `words`, `sentences`, `paragraphs`, `tokens`, `semantic`, `json`, `xml`, `ebook_chapters`, `rolling_summarize`, `fixed_size`, `structure_aware`, `code` (Python AST or heuristic), and `code_ast` (explicit AST routing).
- Template pipeline: `TemplateProcessor` and `TemplateManager` in `templates.py`.
- Built-in templates: JSON files under `template_library/`, seeded into DB by `template_initialization.py`.
- Seed-driven templates: boundary rules learned from example (“seed/template”) documents via `TemplateLearner`.
- Where used: API endpoints (`api/v1/endpoints/chunking.py`, `api/v1/endpoints/chunking_templates.py`), media and scraping services (`app/services/document_processing_service.py`, `app/services/enhanced_web_scraping_service.py`, `app/services/xml_processing_service.py`), and RAG pipelines.

### Module Layout
- `base.py` - core types and interfaces (`ChunkingMethod`, `ChunkResult`, `ChunkerConfig`, `BaseChunkingStrategy`)
- `chunker.py` - orchestrator, strategy registry, hierarchical helpers
- `strategies/` - implementation of strategies (words, sentences, tokens, structure-aware, semantic, etc.)
- `templates.py` - `TemplateProcessor`, `TemplateManager`, `TemplateClassifier`, `TemplateLearner`
- `template_initialization.py` - seeds built-in templates to DB
- `template_library/` - built-in template JSONs (auto-loaded/seeded)

### Public API (Chunker)
- `process_text(text, options=None, *, tokenizer_name_or_path=None, llm_call_func=None, llm_config=None) -> List[Dict]`
  - End-to-end path. Returns list items `{"text": str, "metadata": dict}` with normalized fields such as `chunk_index`, `total_chunks`, `chunk_method`, `max_size`, `overlap`, `language`, `start_offset`, `end_offset`, `relative_position`, `paragraph_kind`, and optional `start_time`/`end_time` when `timecode_map` is supplied.
  - Supports `options` keys (see “Options” below). Handles adaptive sizing, hierarchical paragraph detection, timecode mapping, and content hashing.
- `chunk_text(text, method=None, max_size=None, overlap=None, language=None, **options) -> List[str]`
  - Thin wrapper around a single strategy. Returns plain strings.
  - Note: For some strategies (e.g., `words`), this path reconstructs output by joining tokens; spacing around punctuation may differ from the original source.
- `chunk_text_generator(...)` yields the same text windows from an in-memory document. Plain whitespace word chunking retains at most `max_size` words after input validation. Language-specific word tokenizers, sentence preservation and minimum-size merging can use the full document.
- `chunk_text_with_metadata(...) -> List[ChunkResult]`
  - Strategy-level chunking with `ChunkResult` metadata (indices/offsets, counts).
  - By default, the returned `text` is strategy-produced (e.g., structure-aware headers or JSON/XML formatting).
    To force text slices to match the original source spans, pass `align_text_to_source=True`.
- `chunk_text_hierarchical_tree(text, method=None, max_size=None, overlap=None, language=None, template=None) -> Dict`
  - Computes a section/block tree with paragraph kinds (`header_atx`, `code_fence`, `list_*`, `table_md`, `paragraph`, …) and attaches per-block chunks with offsets.
- `flatten_hierarchical(tree) -> List[Dict]`
  - Flattens a tree into `{text, metadata}` items, preserving ancestry (`ancestry_titles`, `section_path`).
- `chunk_text_hierarchical_flat(...) -> List[Dict]`
  - Convenience wrapper: `flatten_hierarchical(chunk_text_hierarchical_tree(...))`.
- `chunk_file_stream(file_path, method=None, max_size=None, overlap=None, language=None, buffer_size=8192, **options) -> Generator[str]`
  - Memory-efficient streaming for very large files.

Example:
```
from tldw_Server_API.app.core.Chunking import Chunker

ck = Chunker()
chunks = ck.process_text(
    text,
    options={
        "method": "sentences",
        "max_size": 8,
        "overlap": 2,
        "hierarchical": True,
        "hierarchical_template": {"boundaries": [{"kind": "header_atx", "pattern": "^\\s*#{1,6}\\s+.+$", "flags": "m"}]},
        "adaptive": True,
        "adaptive_overlap": True,
        "timecode_map": [{"start_offset": 0, "end_offset": 120, "start_time": 0.0, "end_time": 10.0}],
    },
)
```

## Using the Template System
Two supported template schemas:
1) Stage-based:
  {
    "name": "...",
    "base_method": "words",
    "stages": [
      { "name": "preprocess", "operations": [...] },
      { "name": "chunk", "operations": [{ "method": "sentences", "config": {...}}] },
      { "name": "postprocess", "operations": [...] }
    ],
    "default_options": { ... },
    "metadata": { ... }
  }
2) Simple (DB/file format) with explicit blocks:
  {
    "name": "...",
    "preprocessing": [ { "operation": "normalize_whitespace", "config": {...} } ],
    "chunking": { "method": "sentences", "config": { "max_size": 8, "overlap": 2 } },
    "postprocessing": [ { "operation": "filter_empty", "config": {...} } ]
  }

Both are supported by `TemplateManager.load_template(...)`.

## Hierarchical + Seed-Driven Templates
Hierarchical chunking segments a document into sections/blocks (headers, hrules, code fences, lists, etc.) and chunks the leaf blocks. You can steer segmentation with custom “boundary” rules:
- Enable hierarchical mode:
  "chunking": {
    "method": "sentences",
    "config": {
      "hierarchical": true,
      "hierarchical_template": {
        "boundaries": [
          { "kind": "header_atx", "pattern": "^\\s*#{1,6}\\s+.+$", "flags": "m" }
        ]
      }
    }
  }

### Learning from a seed (“template”) document
- Programmatic: `TemplateLearner.learn_boundaries(example_text)` returns:
  { "boundaries": [{ "kind": "...", "pattern": "...", "flags": "im" }, ...] }
- API: `POST /api/v1/chunking/templates/learn`
  Body:
  {
    "name": "my_seeded_template",
    "example_text": "Your sample content here...",
    "save": true,
    "classifier": { "media_types": ["document"], "title_regex": ".*MyCorpus.*" }
  }
  The API responds with a usable template config and optionally saves it.

Notes and limits:
- Keep boundary rules concise and safe. Validation caps boundaries to ≤ 20 and enforces pattern length.
- Prefer anchored, case-insensitive patterns for stable matching (e.g., `^\\s*Abstract\\b`, flags `im`).

## Classifying Templates (Optional)
Add a simple classifier (top-level or under `chunking.config`) for `/chunking/templates/match`:
  "classifier": {
    "media_types": ["document", "ebook"],
    "filename_regex": ".*\\.(pdf|epub)$",
    "title_regex": "(paper|thesis)",
    "min_score": 0.3,
    "priority": 1
  }

`TemplateClassifier` computes a simple score from media type + regex matches to help auto-select templates.

## Adding/Updating Built-in Templates
1) Add a JSON template under `template_library/` (see examples in this folder).
2) Set method + config, and optionally:
   - `hierarchical: true` + `hierarchical_template.boundaries` (if you want seeded/learned rules)
   - `classifier` for auto-matching
   - `tags`, `metadata.seed_source`, etc. for traceability
3) On startup, `ensure_templates_initialized()` seeds or updates the DB-wide built-ins.

## Integration Points
- HTTP APIs:
  - `tldw_Server_API/app/api/v1/endpoints/chunking.py` → chunk text (JSON/multipart); optional template path.
  - `tldw_Server_API/app/api/v1/endpoints/chunking_templates.py` → list/apply/match/learn templates.
- Services:
  - `tldw_Server_API/app/services/document_processing_service.py` → content ingestion + plaintext chunking helpers.
  - `tldw_Server_API/app/services/enhanced_web_scraping_service.py` and `web_scraping_service.py` → hierarchical flat chunking during scrape.
  - `tldw_Server_API/app/services/xml_processing_service.py` → XML chunking via improved process.

## Options (process_text)
- Core: `method`, `max_size`, `overlap`, `language` (defaults from `ChunkerConfig`: `words`, `400`, `200`, `en`).
- Sizing: `adaptive` (bool), `adaptive_overlap` (bool), `base_adaptive_chunk_size`, `min_adaptive_chunk_size`, `max_adaptive_chunk_size`, `base_overlap`, `max_adaptive_overlap`.
- Structure: `hierarchical` (bool), `hierarchical_template` (dict of `boundaries`), `multi_level` (paragraph-aware mode for words/sentences).
- Output: `align_text_to_source` (bool) to force `chunk_text_with_metadata` (and `process_text` multi_level) to return source-aligned slices; `sanitize_output` (bool, default `true`) to emit sanitized text for hierarchical outputs (set `false` for raw text fidelity).
- Code: `code_mode` (`auto|ast|heuristic`), `language` (e.g., `python`, `typescript`).
- Code chunks are source slices. With zero overlap, joining the strings from `chunk_text` or `chunk_text_generator` reconstructs the source after the chunker's standard input sanitization, including line endings, indentation and trailing spaces. For example, two adjacent JavaScript declarations `function f() {}\r\nfunction g() {}\r\n` with `max_size=18` occupy the ranges `[0, 17)` and `[17, 34)`. `chunk_text_with_metadata` returns those same slices. Whitespace-only input still produces an empty result.
- For code, `max_size` bounds the new characters contributed by each chunk. A nonzero `overlap` prepends up to that many characters from the preceding chunk's new content, so returned text can contain up to `max_size + overlap` characters. A symbol larger than the budget is split into bounded parts. Supported grapheme clusters stay together when they fit in a part.
- Semantic chunking applies `max_size` to each returned source slice, including any sentence overlap. It shortens overlap to fit and splits oversized sentences in the selected unit. Supported grapheme clusters stay together when they fit. If a token budget cannot hold a source character at the split, chunking raises a `ChunkingError`.
- Code metadata uses half-open character offsets and one-based inclusive line ranges. Each block describes the full declaration (including Python decorators), header or surrounding module code contributing new content. On partial chunks the declaration retains its original line range. The chunk's own line range includes any prefixed overlap.
- JSON/XML: method-specific knobs (see strategies files).
- Media: `timecode_map` → list of `{start_offset,end_offset,start_time,end_time}` to project times onto chunks.
- LLM: `tokenizer_name_or_path`, `llm_call_func`, `llm_config` (for strategies like `rolling_summarize`/`propositions`).
- Frontmatter: `enable_frontmatter_parsing` (defaults to `True`) and `frontmatter_sentinel_key` (defaults to `__tldw_frontmatter__`). JSON metadata is only stripped when the sentinel key is present with a truthy value; disable parsing to preserve all leading JSON.

## Return Shape and Metadata
- Each item: `{ "text": str, "metadata": { ... } }`
- Common metadata keys: `chunk_index`, `total_chunks`, `chunk_method`, `max_size`, `overlap`, `language`, `start_offset`, `end_offset`, `relative_position`, `paragraph_kind`, `ancestry_titles`, `section_path`, `adaptive_chunking_used`, `code_mode_used`, `chunk_content_hash`.
- Optional: `start_time`, `end_time` when `timecode_map` is provided; `initial_document_json_metadata` and `initial_document_header_text` when detected.

## Testing
- V2 unit suite: `tldw_Server_API/tests/Chunking/test_chunker_v2.py`
- Endpoint coverage: `tldw_Server_API/tests/Chunking/test_chunking_endpoint.py`
- Additional integration fixtures live alongside embeddings and ingestion tests

## Gotchas & Best Practices
- Do not exceed boundary/regex limits; prefer a few robust patterns over many fragile ones.
- Use `structure_aware` for code/docs when possible; otherwise seed headers/fences with `hierarchical_template`.
- Keep templates JSON-only; put operational notes in `metadata` (never secrets).

## Strategy Requirements
- Overlap re-clamp: Each strategy must re-clamp `overlap < max_size` to guarantee forward progress. The base `validate_parameters` helper does not mutate caller state; strategies should set `overlap = max(0, min(overlap, max_size - 1))` before windowing.
- Offsets: When returning `ChunkResult`, prefer exact `start_char`/`end_char` spans taken from the source text; avoid naïve `.find()` when feasible.
  - Paragraphs strategy uses paragraph separators to compute per-paragraph spans directly from the source; chunk windows union these spans to produce precise `start_char`/`end_char` values.
  - In hierarchical mode, the `tokens` method uses strategy metadata to map local spans to global offsets; if metadata is unavailable, a bounded fallback is used.
  - In hierarchical mode, rewrite-style methods (`semantic`, `propositions`, `json`, `xml`, `ebook_chapters`, `rolling_summarize`, `code`, `code_ast`) emit chunk text without reliable source spans; metadata sets `offsets_valid = false` and leaves `start_offset`/`end_offset` as `None`.
  - Grapheme safety: All strategies clamp `end_char` to a grapheme boundary. In non-strict mode, only non-visible trailing marks/selectors are absorbed. In strict mode (`strict_grapheme_end_expansion = true`), ZWJ sequences and emoji modifiers are also absorbed to preserve visual stability at chunk boundaries.

### Tokens Strategy Notes
- `TokenChunkingStrategy.chunk_with_metadata(...)` now emits precise character offsets when possible:
  - Transformers fast tokenizers: uses `offset_mapping` for exact spans.
  - tiktoken maps each token’s UTF-8 bytes to the source characters they touch. When a character spans token IDs, each intersecting window includes that whole character. The count records the token IDs in the window. Text and metadata use the same source slice, including the configured grapheme-end expansion.
  - The token and semantic strategies resolve the requested tiktoken model or encoding, then the named Transformers artifact. Semantic counting uses locally available Transformers files. When neither can resolve the name, word-based estimates are marked `approximate` in chunk metadata. Slow tokenizers that reproduce the input can recover shared UTF-8 spans from decoded token groups. When a decoder normalizes away source content, chunking returns flagged word estimates that preserve the source text and its whitespace.
  - Fallback tokenizer: approximates tokens via word windows, with precise char spans and approximate `token_count`.

### Streaming Overlap Semantics

The synchronous `Chunker.chunk_file_stream`, asynchronous `AsyncChunker.chunk_stream`, and `stream_chunks_from_file` use the same source windows. A file read or an async yield can end inside a word, a paragraph separator or a sentence.

- `fixed_size` emits exact character windows as soon as they fill. At zero overlap, joining the strings reproduces the decoded input, including whitespace and CRLF. At EOF, a partial window contains new characters beyond any retained overlap.
- Ordinary whitespace-delimited `words` and `paragraphs` emit when a full window of complete units is available. Words use a space between units. Paragraphs use two newlines. At EOF, they emit the same trailing overlap windows as their whole-input strategies. If Unicode normalization of a unit depends on the length of the rest of the input, the stream retains the undecided suffix until EOF.
- Sentence tokenizers, language-specific word tokenizers, word options such as `preserve_sentences` or `min_chunk_size`, and other document-dependent strategies receive the complete source once at EOF. Later text can change an earlier boundary, as happens in PySBD with numbered sentences.
- For incremental methods, memory scales with the current window and unfinished unit. The complete-context methods retain at most `ChunkerConfig.max_text_size` UTF-8 bytes per stream. An input that exceeds that limit raises `InvalidInputError` before any contextual results are emitted. The same limit protects an individual incremental window or unfinished unit. A stream of complete incremental windows can exceed the limit in total.

Closing the async stream closes its input iterator when the iterator supports `aclose`. For source offsets, use `chunk_text_with_metadata` or `process_text`.

### Language Autodetection

`process_text(..., options={"language": "auto"})` triggers lightweight script-based detection when the language is not supplied (also the default). Detected codes include:
- zh (CJK), ja (Hiragana/Katakana), th (Thai), hi (Devanagari/Hindi), ru (Cyrillic/Russian), ko (Hangul/Korean), ar (Arabic).

These hints choose sensible tokenizers/splitters for strategies. You can always set `language` explicitly per call.

Sentence chunking uses PyThaiNLP for Thai and PySBD when available for other languages. If the tokenizer is unavailable, fails, or returns sentences that cannot be matched to the complete source in order, the strategy splits on the configured punctuation and keeps those marks. In the fallback, `|` ends a Hindi sentence and stays inside an English sentence. Metadata offsets refer to the original source.

### Configuration (config.txt)
Add these optional keys under a new `[Chunking]` section. Environment variables with the same names in UPPERCASE override file values.

- max_streaming_flush_threshold_chars: Cap for individual reads processed by the streaming chunkers.
  - Default: no cap beyond internal heuristic; minimum enforced is 2048 chars.
  - Env: `CHUNKING_MAX_STREAMING_FLUSH_CHARS`
  - Example: `max_streaming_flush_threshold_chars = 1000000`

- json_single_metadata_reference: Emit a single metadata chunk and reference it from subsequent JSON chunks (avoids repeating metadata).
  - Default: `false`
  - Env: `JSON_SINGLE_METADATA_REFERENCE`

- json_metadata_reference_key: Key name used for the metadata reference in JSON chunks.
  - Default: `__meta_ref__`
  - Env: `JSON_METADATA_REFERENCE_KEY`

- strict_grapheme_end_expansion: Expand `end_char` to the next grapheme boundary, including ZWJ sequences and emoji skin-tone modifiers.
  - Default: `false` (non-strict mode only expands trailing combining marks, variation selectors, and zero-width non-joiners except ZWJ).
  - Env: `STRICT_GRAPHEME_END_EXPANSION`
  - Per-call override: pass `strict_grapheme_end_expansion=True` in strategy `**options`.

Behavior (JSON):
- With `json_single_metadata_reference = true` and `preserve_metadata = true`, JSON output begins with a metadata-only chunk:
  - `{ "__meta_ref__": "<id>", "metadata": { ... } }`
  - Subsequent chunks include `{ "data": [...], "__meta_ref__": "<id>" }` (for a list) or the analogous dict form.
  - When `output_format = 'text'`, these objects are rendered via `_json_to_text`.
- `JSONChunkingStrategy.chunk_with_metadata(...)` always returns chunk text sliced from the original JSON string to preserve offsets; `output_format` is recorded in metadata but does not change the returned chunk text.

XML text chunks contain decoded element text and tails in document order. The character offsets cover the lexical range from the first selected content through the last. For example, the text `A&B` in `<p>A&amp;B</p>` occupies the range `[3, 10)`. A range covering several elements can include intervening markup. `improved_chunking_process` returns decoded XML text without path labels by default. Pass `include_paths=True` for labels, `output_format="xml"` for a rooted XML fragment, or `align_text_to_source=True` for the exact source slice. Fragments retain original namespace bindings and the attributes of each selected element and its ancestors.

JSON and XML offsets index the Unicode string passed to the strategy. The `Chunker` facade and ingestion wrapper both apply the existing input sanitizer first. It uses NFC when normalization preserves total string length. Explicitly aligned text and its offsets use that same buffer, whose indices can differ from the uploaded text even when their total lengths agree.

### LLM chunk results

Rolling summarization returns one generated summary per sentence window. In JSON and file responses, `metadata.start_index` and `metadata.end_index` identify the half-open character range of the input segment. Use that range to read its source excerpt. The same sanitized Unicode buffer described above supplies the coordinates. A flat template that changes the text in preprocessing reports `offsets_valid: false` and omits original-source coordinates.

The ingestion helper and embedding index keep the generated summary as chunk text. A Python caller can explicitly set `align_text_to_source=True` in `improved_chunking_process` or `chunk_text_with_metadata` to return the source excerpt as text. Extractive methods such as `words` retain their source-slice defaults. Template filters and one-to-one formatting retain the source range. Postprocessing that combines summaries can mark the resulting offsets unavailable.

The JSON, file and saved-template routes resolve the provider and model on the server. Each rolling window and each explicitly requested LLM proposition window receives the selected model, temperature and output token limit. JSON and templates accept `llm_options_for_internal_steps.max_tokens_per_step` and `temperature`. Multipart uploads accept `llm_step_max_tokens` and `llm_step_temperature`. Select `proposition_engine="llm"` for generated propositions. A rewritten proposition has no exact source coordinates. Both named `chunk_text` requests and `/chunking/templates/apply` accept saved `chunking.config` and `chunking.params`. When both contain the same strategy option, `params` takes precedence. Explicit request options take precedence over saved options, including the `engine` and `proposition_engine` aliases. Per-request LLM suggestions can set temperature, system prompt and output budget.

Flat proposition chunks report `requested_engine`, effective `engine` and `offsets_valid`. Both `auto` and `spacy` try spaCy locally and fall back to heuristics if the pipeline is unavailable or produces no ranges. Neither mode contacts an LLM. Heuristics and spaCy preserve source slices, including repeated whitespace. Generated claims use null coordinates and `offsets_valid=false`. A template that preprocesses the input cannot claim original coordinates.

A missing rolling provider or an invalid provider response fails the operation. The HTTP routes also fail when an explicitly requested LLM proposition window fails. Direct proposition strategy callers can use their existing heuristic fallback if no generated claims are available. Metadata labels that engine as `heuristic`. Legacy analyzer callbacks retain their positional calling convention and receive additional model and limit keywords when their signatures support them.

### Strategies (Built-in)
- `words`, `sentences`, `paragraphs`, `fixed_size`, `tokens`, `semantic`, `json`, `xml`, `ebook_chapters`, `propositions`, `rolling_summarize`, `structure_aware`, `code` (Python AST / heuristic based on `code_mode`), `code_ast` (force AST).
  - See `strategies/` submodules for implementation and method-specific options.

### Caching and Metrics

## 3. Developer Guide for Contributors

### Chunking request options

`POST /api/v1/chunking/chunk_text` takes JSON with `text_content`, an optional `file_name` and an `options` object. `POST /api/v1/chunking/chunk_file` takes a UTF-8 `file` and individual multipart fields. Both routes use the same option validation for requests without a named template. Invalid ranges, incompatible sizes and overlaps, or invalid code modes return HTTP 422 before the handler reads the upload or starts provider work. Supply internal LLM settings in JSON under `llm_options_for_internal_steps`. The form fields `llm_step_temperature`, `llm_step_system_prompt` and `llm_step_max_tokens` map to `temperature`, `system_prompt_for_step` and `max_tokens_per_step`.

- Missing or null options use the defaults of `words`, `max_size=400`, `overlap=200` and `language=en`. Set a smaller overlap when reducing the word window to 200 or less. An explicit language takes precedence over a recognized filename extension. With `method=code` and `code_mode=auto`, a `.py` filename selects Python AST chunking when language is omitted.
- `multi_level=true` splits words or sentences within each paragraph and adds zero-based `paragraph_index` and `paragraph_kind` metadata. The public `index` runs across the document.
- `adaptive=true` uses `max_size` as the base window. The core heuristic grows the window by 20% per 10,000 characters of prepared text, rounding down and capping growth at 60%. A 10,000-character body with base 100 gets a window of 120. Both chunk metadata and `applied_options.max_size` report 120. Overlap stays fixed. Semantic, JSON, XML, ebook chapter and rolling summary strategies do not use adaptive sizing. Both adaptive and multilevel flags default to false and report false for unsupported methods.
- Frontmatter parsing defaults to enabled. A leading JSON object such as `{"__tldw_frontmatter__":true,"topic":"news"}` is removed from chunk text. The first chunk carries the remaining fields in `initial_document_json_metadata` and any extracted transcription header in `initial_document_header_text`. Set `frontmatter_sentinel_key` to choose a different truthy marker or `enable_frontmatter_parsing=false` to retain the object. Both are optional on either route. `start_index` and exclusive `end_index` remain character positions in the source, including the removed prefix.

### Related Endpoints
- Chunking API router (mounted under `/api/v1/chunking`):
  - `/chunk_text` JSON endpoint: tldw_Server_API/app/api/v1/endpoints/chunking.py:62
  - `/chunk_file` multipart endpoint: tldw_Server_API/app/api/v1/endpoints/chunking.py:401
  - `/capabilities` listing: tldw_Server_API/app/api/v1/endpoints/chunking.py:570
- Templates API router: `prefix="/chunking/templates"` (mounted under `/api/v1`):
  - Router declaration: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:34
  - Diagnostics: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:85
  - List: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:99
  - Get by name: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:137
  - Create: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:177
  - Update: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:270
  - Delete: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:318
  - Apply (process text): tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:647
  - Validate config: tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:769
  - Match (classifier-based): tldw_Server_API/app/api/v1/endpoints/chunking_templates.py:973

Note: Line numbers refer to the current repo state and may shift with refactors.

### Related Schemas
- Chunking requests/responses: tldw_Server_API/app/api/v1/schemas/chunking_schema.py:1
- Template payloads: tldw_Server_API/app/api/v1/schemas/chunking_templates_schemas.py:1

### Related Tests (selection)
- End-to-end embeddings with different chunking methods: tldw_Server_API/tests/e2e/test_embeddings_e2e.py:338
- Chunking worker and property-based invariants: tldw_Server_API/tests/Embeddings/test_chunking_property_based.py:1
- Embeddings orchestrator metrics snapshot includes chunking stage: tldw_Server_API/tests/Embeddings/test_orchestrator_summary_endpoint.py:101
- Media processing flows toggling perform_chunking: tldw_Server_API/tests/Media/test_json_document_processing.py:20
- Template endpoints lint guard: tldw_Server_API/tests/lint/test_no_dict_usage.py:10

### Extending Chunking
- Add a new strategy under `strategies/` implementing the `BaseChunkingStrategy` interface (see base.py). Register it via `Chunker.register_strategy` or in the registry map in `chunker.py`.
- Keep label cardinality and options minimal; document new options and include default values and validation.
- If strategy requires LLM calls, wire via `llm_call_func` with server-determined model/key; follow the `rolling_summarize` pattern in the endpoints (provider selection, limits).
- For templates, encode method config under `{"chunking": {"method": ..., "config": {...}}}` with optional `preprocessing`, `postprocessing`, and `classifier` blocks.

### Safety and Performance
- Regex safety: use `regex_safety` helpers for any user-provided patterns; keep length limits strict.
- Offsets/grapheme boundaries: ensure `start_offset`/`end_offset` reflect visually stable splits; prefer tokenizer `offset_mapping` when available.
- Streaming overlap: preserve method-specific deduplication logic at buffer boundaries; avoid fragmenting graphemes.
- Metrics: Emit counters/histograms via Metrics registry if available; never break execution when Metrics is unavailable.

- Config: `ChunkerConfig(enable_cache=True, cache_size=100, min_text_length_to_cache=0, max_text_length_to_cache=2_000_000)`.
- LRU cache keyed by text + parameters. Cache skips extremely short or very large texts based on thresholds.
- Metrics hooks are no-ops when Metrics module is unavailable; otherwise counters/histograms are emitted around processing and caching paths.

## Timecode Mapping for Media Transcripts

Attach approximate time bounds to chunks by supplying a `timecode_map` with character spans and times. The chunker projects `start_time`/`end_time` onto chunk metadata when spans overlap.

Example:

```
from tldw_Server_API.app.core.Chunking import Chunker

text = "[00:00] intro ... [00:10] content ..."
segments = [
    {"start_offset": 0, "end_offset": 120, "start_time": 0.0, "end_time": 10.0},
    {"start_offset": 120, "end_offset": 300, "start_time": 10.0, "end_time": 25.0},
]

ck = Chunker()
chunks = ck.process_text(
    text,
    options={
        "method": "sentences",
        "max_size": 3,
        "overlap": 1,
        "timecode_map": segments,
        "adaptive": True,
        "adaptive_overlap": True,
    },
)
for ch in chunks:
    md = ch["metadata"]
    print(md.get("start_time"), md.get("end_time"))
```

Notes:
- Mapping is best-effort: if a chunk overlaps a segment, the mapped times cover the overlapped portion proportionally.
- If multiple segments overlap a chunk, the first overlap is used.

## Config Settings (Regex Safety)
Configure regex safety for template rules and ebook chapters via `Config_Files/config.txt` under `[Chunking]`:

- `regex_timeout_seconds`
  - Set a positive number of seconds, for example 0.5, to enforce an active deadline
    on each template boundary or classifier search, header removal and section scan.
    A failed boundary is skipped for the rest of that document. Failed classifiers
    contribute no match, failed substitutions preserve the input, and incomplete
    section lists are discarded.
  - The shipped value 0 disables template deadlines. Only in that mode can optional
    RE2 handle searches without explicit flags. A missing or invalid setting uses
    two seconds. Ebook chapter detection retains its own two-second default at zero.

- `regex_disable_multiprocessing`
  - When `true`, disables process-based isolation fallback and uses thread-guarded execution only.
  - Default: `true` (safer cross-platform default).

- `regex_simple_only`
  - When `true`, restricts custom chapter regex to a safe subset.
  - Disallows grouping `()`, alternation `|`, wildcard `.`, `?`, `*`; allows literals, anchors `^`/`$`, character classes `[A-Z]`, escapes `\d`/`\w`, and `+` after safe atoms.
  - Default: `false`.

## Security Hardening (General)
- Input sanitization removes null bytes, suspicious control characters, and bidi overrides; Unicode is normalized.
- Hierarchical detection and template boundaries run under safety limits (pattern length, count, optional timeouts); dangerous patterns are rejected.
- Keep custom regex minimal; prefer boundary anchors and case-insensitive flags.
## Code Chunking (Python + JavaScript)

- Method: `code` with optional `code_mode` for routing.
  - `code_mode=auto` (default): If `language` starts with `py`, uses AST-based Python chunking; otherwise uses heuristic chunking.
  - `code_mode=ast`: Force AST-based Python chunking (for `.py`).
  - `code_mode=heuristic`: Force heuristic chunking (works across JS/TS, C-like languages, etc.).
  - Note: You can also specify `method='code_ast'` directly to route to the AST strategy regardless of `language` or `code_mode`.

- Python (AST-based) produces chunks aligned to import block, top-level classes, and top-level functions with accurate character offsets.
- JavaScript/TypeScript (heuristic) recognizes:
  - `export default class Name`, `class Name`
  - `export function name(...)`, `function name(...)`
  - `export const name = (...) => { ... }`, `const name = function (...)`
  - `export default function name(...)`, `export default function (...)`
  - `export default (...) => { ... }`
  - `export interface Name { ... }`, `export type Name = ...`

Example:
  chunker.process_text(code, options={"method": "code", "language": "python", "code_mode": "ast", "max_size": 800})

## Extending the Module
- New strategy:
  - Implement `BaseChunkingStrategy` in `strategies/<name>.py` with `chunk()` (and optionally `chunk_with_metadata()`).
  - Add an entry in `Chunker._register_strategy_factories()` to wire it by method name.
  - If it’s a first-class method, extend `ChunkingMethod` enum in `base.py`.
  - Add unit tests and brief docs here with method-specific options.
- New template features:
  - Extend `templates.py` processors or learners conservatively and update validators/safety in `regex_safety.py` as needed.
- Performance:
  - Avoid expensive regex or O(n^2) scans inside hot paths; prefer precomputed spans and streaming.
  - Keep cache-friendly behavior (stable options, deterministic output).

## Backwards Compatibility
- `Chunking.improved_chunking_process(...)` shims to `Chunker.process_text(...)`. Prefer direct `Chunker` usage and migrate call sites over time.
