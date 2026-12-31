# strategies/semantic.py
"""
Semantic chunking strategy.
Groups text based on semantic similarity using TF-IDF vectors and cosine similarity.
"""

import importlib
import re
import threading
from collections.abc import Callable, Generator, Iterator

from loguru import logger

from ..base import BaseChunkingStrategy, ChunkMetadata, ChunkResult
from ..exceptions import ChunkingError, TokenizerError
from .tokens import FallbackTokenizer, TokenizerProtocol, resolve_tokenizer


class SemanticChunkingStrategy(BaseChunkingStrategy):
    """
    Chunks text based on semantic similarity between sentences.
    Uses TF-IDF vectorization and cosine similarity to identify
    natural semantic boundaries in the text.
    """

    def __init__(self,
                 language: str = 'en',
                 similarity_threshold: float = 0.3):
        """
        Initialize semantic chunking strategy.

        Args:
            language: Language code for text processing
            similarity_threshold: Threshold for semantic similarity (0-1)
        """
        super().__init__(language)
        self.similarity_threshold = similarity_threshold
        self._vectorizer = None
        self._sklearn_available = None
        self._nltk_available = None
        self._tokenizer: TokenizerProtocol | None = None
        self._tokenizer_name: str | None = None
        self._tokenizer_lock = threading.Lock()

        # Check dependencies
        self._check_dependencies()

        logger.debug(f"SemanticChunkingStrategy initialized with threshold: {similarity_threshold}")

    def _check_dependencies(self):
        """Check if required dependencies are available."""
        # Check scikit-learn
        try:
            importlib.import_module("sklearn.feature_extraction.text")
            importlib.import_module("sklearn.metrics.pairwise")
            self._sklearn_available = True
        except ImportError:
            self._sklearn_available = False
            logger.warning(
                "scikit-learn not available. Semantic chunking will not be available. "
                "Install with: pip install scikit-learn"
            )

        # Check NLTK
        try:
            import nltk
            self._nltk_available = True
            # Verify punkt presence but do not auto-download; fall back later if missing
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                logger.info(
                    "NLTK punkt tokenizer not found; will use simple fallback sentence splitting."
                )
        except ImportError:
            self._nltk_available = False
            logger.warning(
                "NLTK not available. Will use simple sentence splitting. "
                "Install with: pip install nltk"
            )

    def chunk(self,
              text: str,
              max_size: int,
              overlap: int = 0,
              **options) -> list[str]:
        """
        Chunk text based on semantic similarity.

        Args:
            text: Text to chunk
            max_size: Maximum size per chunk (in units specified by 'unit' option)
            overlap: Number of sentences to overlap between chunks
            **options: Additional options:
                - unit: Unit for max_size ('words', 'tokens', 'characters')
                - similarity_threshold: Override default similarity threshold
                - min_chunk_size: Minimum chunk size before breaking on similarity

        Returns:
            List of text chunks grouped by semantic similarity
        """
        chunk_spans = self._chunk_text_with_spans(text, max_size, overlap, **options)
        return [chunk for chunk, _start, _end in chunk_spans]

    def _chunk_text_with_spans(
        self,
        text: str,
        max_size: int,
        overlap: int = 0,
        **options,
    ) -> list[tuple[str, int, int]]:
        """Return chunks with exact source spans for semantic splitting."""
        if not self.validate_parameters(text, max_size, overlap):
            return []

        # Check dependencies
        if not self._sklearn_available:
            raise ChunkingError(
                "scikit-learn not installed. Cannot use semantic chunking. "
                "Install with: pip install scikit-learn"
            )

        # Import here to avoid import errors if not available
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        unit = options.get('unit', 'words')
        if unit not in ('words', 'characters', 'tokens'):
            logger.warning("Unknown unit type '{}'. Using word count.", unit)
            unit = 'words'
        tokenizer_name = options.get('tokenizer_name') or options.get('tokenizer_name_or_path') or 'gpt2'
        similarity_threshold = options.get('similarity_threshold', self.similarity_threshold)
        min_chunk_size = options.get('min_chunk_size', max_size // 2)
        overlap = min(overlap, max_size - 1)

        sentences = self._split_sentences_with_spans(text)
        if not sentences:
            return []

        sentence_vectors = None
        if len(sentences) > 1:
            try:
                sentence_vectors = TfidfVectorizer().fit_transform(
                    [sentence for sentence, _, _ in sentences]
                )
            except ValueError as exc:
                logger.warning("TF-IDF vectorization failed, using size limits alone: {}", exc)

        def size_of(start: int, end: int) -> int:
            if unit == 'characters':
                return end - start
            return self._count_units(text[start:end], unit, tokenizer_name)

        chunks: list[tuple[str, int, int]] = []
        pending: list[tuple[int, int]] = []
        topic_break = False

        def emit(start: int, end: int) -> None:
            part = text[start:end]
            if part.strip():
                chunks.append((part, start, end))

        for index, (_, start, end) in enumerate(sentences):
            sentence_size = size_of(start, end)
            if sentence_size > max_size:
                if pending:
                    emit(pending[0][0], pending[-1][1])
                    pending.clear()
                for part_start, part_end in self._split_oversized_span(
                    text, start, end, max_size, unit, size_of, options
                ):
                    emit(part_start, part_end)
                topic_break = False
                continue

            # Measure the original slice, including separators between sentences.
            size = size_of(pending[0][0], end) if pending else sentence_size
            if pending and (topic_break or size > max_size):
                emit(pending[0][0], pending[-1][1])
                first = max(1, len(pending) - overlap)
                size = sentence_size
                while first < len(pending):
                    candidate_size = size_of(pending[first][0], end)
                    if candidate_size <= max_size:
                        size = candidate_size
                        break
                    first += 1
                pending = pending[first:]
            pending.append((start, end))

            topic_break = False
            if sentence_vectors is not None and size >= min_chunk_size and index + 1 < len(sentences):
                try:
                    similarity = cosine_similarity(
                        sentence_vectors[index:index + 1], sentence_vectors[index + 1:index + 2]
                    )[0, 0]
                    topic_break = similarity < similarity_threshold
                except (IndexError, ValueError) as exc:
                    logger.warning("Could not compute similarity at index {}: {}", index, exc)

        if pending:
            emit(pending[0][0], pending[-1][1])
        return chunks

    def _split_oversized_span(
        self,
        text: str,
        start: int,
        stop: int,
        max_size: int,
        unit: str,
        size_of: Callable[[int, int], int],
        options: dict,
    ) -> Iterator[tuple[int, int]]:
        """Split an oversized sentence at original word or character offsets."""
        if unit == 'words':
            part_end = start
            for index, match in enumerate(re.compile(r"\S+").finditer(text, start, stop)):
                if index % max_size == 0:
                    if part_end > start:
                        yield start, part_end
                    start = match.start()
                part_end = match.end()
            if part_end > start:
                yield start, part_end
            return

        ascii_span = text[start:stop].isascii()
        strict_graphemes = not ascii_span and self._strict_grapheme_mode(options)
        grapheme_options = {'strict_grapheme_end_expansion': strict_graphemes}
        expanded_from = expanded_to = start

        def boundary(end: int) -> int:
            nonlocal expanded_from, expanded_to
            if ascii_span or end == stop:
                return end
            if expanded_from <= end < expanded_to:
                return expanded_to
            # A checked prefix can end immediately after a joiner.
            probe = end - 1 if strict_graphemes and text[end - 1] == '\u200d' else end
            expanded = min(stop, self._expand_end_to_grapheme_boundary(text, probe, options=grapheme_options))
            if expanded > probe:
                expanded_from, expanded_to = probe, expanded
            return expanded

        while start < stop:
            width = min(max_size, stop - start)
            end = boundary(start + width)
            size = size_of(start, end)
            # A token count depends on the exact substring, so check each candidate.
            while size > max_size and width > 1:
                width //= 2
                end = boundary(start + width)
                size = size_of(start, end)
            if size > max_size:
                # The leading grapheme exceeds the budget. Try one source character.
                end = start + 1
                size = size_of(start, end)
                if size > max_size:
                    raise ChunkingError(f"Cannot split source at character {start} within max_size={max_size} tokens")

            while unit == 'tokens' and size < max_size and end < stop:
                candidate = boundary(min(stop, start + 2 * (end - start)))
                candidate_size = size_of(start, candidate)
                if candidate_size > max_size:
                    break
                end, size = candidate, candidate_size
            yield start, end
            start = end

    def _split_sentences(self, text: str) -> list[str]:
        """
        Split text into sentences.

        Args:
            text: Text to split

        Returns:
            List of sentences
        """
        spans = self._split_sentences_with_spans(text)
        if spans:
            return [s for s, _start, _end in spans]
        return []

    def _split_sentences_with_spans(self, text: str) -> list[tuple[str, int, int]]:
        """Split sentences and return (sentence, start, end) spans."""
        if not text:
            return []

        if self._nltk_available:
            import nltk

            # Language mapping for NLTK
            nltk_lang_map = {
                'en': 'english',
                'es': 'spanish',
                'fr': 'french',
                'de': 'german',
                'it': 'italian',
                'pt': 'portuguese',
                'nl': 'dutch',
                'pl': 'polish',
                'ru': 'russian',
                'tr': 'turkish'
            }

            nltk_language = nltk_lang_map.get(self.language, 'english')

            try:
                tokenizer = nltk.data.load(f'tokenizers/punkt/{nltk_language}.pickle')
                spans = list(tokenizer.span_tokenize(text))
                results = []
                for start, end in spans:
                    if end <= start:
                        continue
                    sent = text[start:end]
                    if sent.strip():
                        results.append((sent, start, end))
                if results:
                    return results
            except LookupError:
                logger.warning(
                    f"NLTK punkt tokenizer for '{nltk_language}' not found. "
                    "Using fallback sentence splitting."
                )
            except Exception as e:
                logger.error(f"NLTK sentence tokenization failed: {e}")

        # Fallback: regex-based sentence splitting with spans
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        spans: list[tuple[str, int, int]] = []
        pos = 0
        for match in re.finditer(sentence_pattern, text):
            end = match.start()
            segment = text[pos:end]
            if segment and segment.strip():
                ltrim = len(segment) - len(segment.lstrip())
                rtrim = len(segment) - len(segment.rstrip())
                start_idx = pos + ltrim
                end_idx = end - rtrim if rtrim else end
                if end_idx > start_idx:
                    spans.append((text[start_idx:end_idx], start_idx, end_idx))
            pos = match.end()

        tail = text[pos:]
        if tail and tail.strip():
            ltrim = len(tail) - len(tail.lstrip())
            rtrim = len(tail) - len(tail.rstrip())
            start_idx = pos + ltrim
            end_idx = len(text) - rtrim if rtrim else len(text)
            if end_idx > start_idx:
                spans.append((text[start_idx:end_idx], start_idx, end_idx))

        if spans:
            return spans

        # Final fallback: split on newlines to retain some spans
        spans = []
        cursor = 0
        for line in text.splitlines(keepends=True):
            line_start = cursor
            line_end = cursor + len(line)
            cursor = line_end
            if not line.strip():
                continue
            ltrim = len(line) - len(line.lstrip())
            rtrim = len(line) - len(line.rstrip())
            start_idx = line_start + ltrim
            end_idx = line_end - rtrim if rtrim else line_end
            if end_idx > start_idx:
                spans.append((text[start_idx:end_idx], start_idx, end_idx))
        return spans

    def _count_units(self, text: str, unit: str, tokenizer_name: str = "gpt2") -> int:
        """
        Count units in text.

        Args:
            text: Text to count units in
            unit: Unit type ('words', 'tokens', 'characters')

        Returns:
            Unit count
        """
        if unit == 'words':
            return len(text.split())
        elif unit == 'characters':
            return len(text)
        elif unit == 'tokens':
            count, _approximate = self._token_count(text, tokenizer_name)
            return count
        else:
            logger.warning(f"Unknown unit type '{unit}'. Using word count.")
            return len(text.split())

    def _token_count(self, text: str, tokenizer_name: str) -> tuple[int, bool]:
        """Retain the word estimate when the selected model rejects this input."""
        tokenizer = self._get_tokenizer(tokenizer_name)
        try:
            return tokenizer.count_tokens(text), isinstance(tokenizer, FallbackTokenizer)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, TokenizerError) as exc:
            logger.debug("Estimating semantic token count after {}", type(exc).__name__)
            return int(len(text.split()) * 1.3), True

    def _get_tokenizer(self, tokenizer_name: str) -> TokenizerProtocol:
        """Keep the last model for repeated sentence counts, using local Transformers files."""
        tokenizer_name = (tokenizer_name.strip() if isinstance(tokenizer_name, str) else "") or "gpt2"
        with self._tokenizer_lock:
            if self._tokenizer is None or self._tokenizer_name != tokenizer_name:
                self._tokenizer = resolve_tokenizer(tokenizer_name, local_files_only=True)
                self._tokenizer_name = tokenizer_name
            return self._tokenizer

    def chunk_generator(self,
                       text: str,
                       max_size: int,
                       overlap: int = 0,
                       **options) -> Generator[str, None, None]:
        """
        Generator version of chunk method.

        Note: Semantic chunking requires analyzing the entire text
        to compute similarities, so this just yields pre-computed chunks.

        Args:
            text: Text to chunk
            max_size: Maximum size per chunk
            overlap: Number of sentences to overlap
            **options: Additional options

        Yields:
            Individual text chunks
        """
        # Semantic chunking needs full text analysis, so compute all chunks first
        chunks = self.chunk(text, max_size, overlap, **options)
        yield from chunks

    def chunk_with_metadata(self,
                           text: str,
                           max_size: int,
                           overlap: int = 0,
                           **options) -> list[ChunkResult]:
        """
        Chunk text and return results with metadata.

        Args:
            text: Text to chunk
            max_size: Maximum size per chunk
            overlap: Number of sentences to overlap
            **options: Additional options

        Returns:
            List of ChunkResult objects with metadata
        """
        chunk_spans = self._chunk_text_with_spans(text, max_size, overlap, **options)
        results = []

        for i, (chunk_text, start_pos, end_pos) in enumerate(chunk_spans):
            metadata = ChunkMetadata(
                index=i,
                start_char=start_pos,
                end_char=end_pos,
                char_count=len(chunk_text),
                word_count=len(chunk_text.split()),
                sentence_count=len(self._split_sentences(chunk_text)),
                language=self.language,
                method='semantic',
                options={
                    'similarity_threshold': options.get('similarity_threshold', self.similarity_threshold),
                    'unit': options.get('unit', 'words'),
                    'overlap': overlap
                }
            )

            if options.get("unit") == "tokens":
                name = options.get("tokenizer_name") or options.get("tokenizer_name_or_path") or "gpt2"
                metadata.token_count, approximate = self._token_count(chunk_text, name)
                if approximate and metadata.options is not None:
                    metadata.options["approximate"] = True

            results.append(ChunkResult(
                text=chunk_text,
                metadata=metadata
            ))

        return results
