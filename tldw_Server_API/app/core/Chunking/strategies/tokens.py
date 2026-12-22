# strategies/tokens.py
"""
Token-based chunking strategy.
Splits text into chunks based on token count using transformers or fallback methods.
"""

import threading
import time
from collections import OrderedDict
from collections.abc import Generator
from typing import Optional, Protocol

from loguru import logger

from ..base import BaseChunkingStrategy, ChunkMetadata, ChunkResult
from ..exceptions import TokenizerError
from ._windows import window_starts

_TOKENS_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ImportError,
    UnicodeError,
)

_TOKENS_TIKTOKEN_RESOLUTION_EXCEPTIONS = (
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
)

_TOKENS_TOKENIZATION_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
)

_TOKENS_DECODE_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    NotImplementedError,
)


class TokenizerProtocol(Protocol):
    """Protocol for tokenizer interface."""

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        ...

    def count_tokens(self, text: str) -> int:
        """Count tokens using the selected tokenizer."""
        ...


class TransformersTokenizer:
    """Tokenizer wrapper using transformers library."""

    def __init__(self, model_name: str = "gpt2", *, local_files_only: bool = False):
        """
        Initialize transformers tokenizer.

        Args:
            model_name: Name of the tokenizer model
        """
        self.model_name = model_name
        self._tokenizer = None
        self._transformers = None
        self.local_files_only = local_files_only

        # Try to import transformers
        try:
            import transformers
            self._transformers = transformers
            self.available = True
            logger.debug("transformers library available for tokenization")
        except ImportError:
            self.available = False
            logger.debug("transformers not available, will use fallback tokenization")

    @property
    def tokenizer(self):
        """Lazy-load the tokenizer when first accessed."""
        if self._tokenizer is None:
            if not self.available or self._transformers is None:
                raise ImportError(
                    "transformers library not found. Please install it for token-based chunking: "
                    "pip install transformers"
                )

            try:
                AutoTokenizer = self._transformers.AutoTokenizer
                logger.info(f"Loading tokenizer: {self.model_name}")
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
                logger.debug(f"Tokenizer {self.model_name} loaded successfully")
            except _TOKENS_NONCRITICAL_EXCEPTIONS as e:
                logger.error(f"Failed to load tokenizer '{self.model_name}': {e}")
                raise TokenizerError(f"Failed to load tokenizer: {e}") from e

        return self._tokenizer

    def encode(self, text: str) -> list[int]:
        """Encode text to token IDs."""
        return self.tokenizer.encode(text)

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.encode(text))


class TiktokenTokenizer:
    """Tokenizer wrapper using tiktoken library (OpenAI-style encodings)."""

    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        """Initialize tiktoken tokenizer.

        Args:
            model_name: Model name to select appropriate encoding.
        """
        self.model_name = model_name
        self.available = False
        self._enc = None

        try:
            import tiktoken  # type: ignore
            self._tiktoken = tiktoken
            # An explicit encoding name (e.g. cl100k_base) is also supported.
            try:
                self._enc = tiktoken.encoding_for_model(model_name)
            except _TOKENS_TIKTOKEN_RESOLUTION_EXCEPTIONS:
                self._enc = tiktoken.get_encoding(model_name)
            self.available = True
            logger.debug(f"tiktoken available for tokenization (model={model_name})")
        except ImportError:
            self._tiktoken = None
            logger.debug("tiktoken not available, will try transformers or fallback")

    def encode(self, text: str) -> list[int]:
        if not self.available or self._enc is None:
            raise ImportError("tiktoken not available")
        return list(self._enc.encode(text))

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        if not self.available or self._enc is None:
            raise ImportError("tiktoken not available")
        # tiktoken decode ignores skip_special_tokens; it's fine for chunking
        return self._enc.decode(token_ids)

    def source_offsets(self, ids: list[int], text: str) -> list[tuple[int, int]] | None:
        """Cover every Unicode scalar touched by a token, including shared scalars.

        A UTF-8 scalar split across tokens belongs to each intersecting window.
        Counts still describe the original token IDs in that window.
        """
        if self._enc is None:
            return None
        encoded = text.encode("utf-8", errors="surrogatepass")
        spans = []
        byte_pos = char_pos = 0
        for token_id in ids:
            piece = self._enc.decode_single_token_bytes(token_id)
            if not piece or not encoded.startswith(piece, byte_pos):
                return None
            start = char_pos - int(piece[0] & 0xC0 == 0x80)
            char_pos += sum(byte & 0xC0 != 0x80 for byte in piece)
            spans.append((start, char_pos))
            byte_pos += len(piece)
        return spans if byte_pos == len(encoded) else None

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class FallbackTokenizer:
    """Fallback tokenizer using simple word/character splitting."""

    def __init__(self, model_name: str = "fallback"):
        """
        Initialize fallback tokenizer.

        Args:
            model_name: Name identifier (for compatibility)
        """
        self.model_name = model_name
        self.available = True
        # Average tokens per word for different models
        self.tokens_per_word = {
            'gpt2': 1.3,
            'gpt-3.5-turbo': 1.3,
            'gpt-4': 1.3,
            'claude': 1.2,
            'llama': 1.5,
            'default': 1.3
        }

        logger.warning(
            "Using fallback tokenizer (word-based approximation). "
            "Install transformers for accurate token-based chunking: pip install transformers"
        )

    def encode(self, text: str) -> list[int]:
        """
        Simulate encoding by splitting into words and creating fake token IDs.

        Args:
            text: Text to encode

        Returns:
            List of fake token IDs
        """
        # Split into words and subwords
        import hashlib
        import re

        # Split on whitespace and punctuation
        tokens = re.findall(r'\w+|[^\w\s]', text)

        # Create consistent fake token IDs using MD5 for better distribution
        # Using a larger modulus (2^31) to minimize collision probability
        token_ids = []
        for token in tokens:
            # Use MD5 hash for better distribution and consistency across runs
            h = hashlib.md5(token.encode('utf-8', errors='replace'), usedforsecurity=False).hexdigest()
            token_id = int(h[:8], 16) % 2147483647  # 2^31 - 1
            token_ids.append(token_id)

            # Simulate subword tokenization for longer words
            if len(token) > 7:
                # Add extra tokens for long words
                extra_tokens = (len(token) - 7) // 3
                for i in range(extra_tokens):
                    h = hashlib.md5(
                        f"{token}_{i}".encode('utf-8', errors='replace'),
                        usedforsecurity=False,
                    ).hexdigest()
                    token_ids.append(int(h[:8], 16) % 2147483647)

        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """
        Cannot accurately decode from fake token IDs.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens

        Returns:
            Placeholder text

        Raises:
            NotImplementedError: Always (cannot reverse fake tokenization)
        """
        raise NotImplementedError(
            "Fallback tokenizer cannot decode token IDs back to text. "
            "This should not be called in normal chunking operations."
        )

    def count_tokens(self, text: str) -> int:
        """
        Approximate token count using word count.

        Args:
            text: Text to count tokens for

        Returns:
            Approximate token count
        """
        word_count = len(text.split())
        # Use model-specific ratio if available
        ratio = self.tokens_per_word.get(self.model_name, self.tokens_per_word['default'])
        return int(word_count * ratio)


def resolve_tokenizer(name: str, *, local_files_only: bool = False) -> TokenizerProtocol:
    """Try the requested tiktoken model/encoding and Transformers artifact in turn."""
    try:
        tokenizer = TiktokenTokenizer(name)
        if tokenizer.available:
            tokenizer.encode("test")
            return tokenizer
    except _TOKENS_TOKENIZATION_EXCEPTIONS as exc:
        logger.debug("Could not initialize tiktoken for {} ({})", name, type(exc).__name__)

    try:
        transformers = TransformersTokenizer(name, local_files_only=local_files_only)
        transformers.encode("test")
        return transformers
    except (ImportError, TokenizerError, *_TOKENS_TOKENIZATION_EXCEPTIONS) as exc:
        logger.debug("Using approximate token counts for {} ({})", name, type(exc).__name__)
        return FallbackTokenizer(name)


class _BoundedFailedTokenizerCache:
    """Set-like bounded FIFO/TTL negative cache for failed tokenizer resolutions."""

    def __init__(self, *, maxsize: int = 256, ttl_seconds: float = 300.0, max_name_len: int = 256) -> None:
        self._maxsize = maxsize
        self._ttl_seconds = ttl_seconds
        self._max_name_len = max_name_len
        self._entries: OrderedDict[str, float] = OrderedDict()

    def _prune_expired(self, now: float) -> None:
        cutoff = now - self._ttl_seconds
        while self._entries:
            oldest_key, oldest_ts = next(iter(self._entries.items()))
            if oldest_ts <= cutoff:
                self._entries.pop(oldest_key, None)
            else:
                break

    def add(self, name: str) -> None:
        if not isinstance(name, str) or len(name) > self._max_name_len:
            return
        now = time.monotonic()
        self._prune_expired(now)
        self._entries[name] = now
        self._entries.move_to_end(name)
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)

    def discard(self, name: str) -> None:
        self._entries.pop(name, None)

    def clear(self) -> None:
        self._entries.clear()

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        ts = self._entries.get(name)
        if ts is None:
            return False
        if (time.monotonic() - ts) >= self._ttl_seconds:
            self._entries.pop(name, None)
            return False
        return True

    def __len__(self) -> int:
        self._prune_expired(time.monotonic())
        return len(self._entries)


class TokenChunkingStrategy(BaseChunkingStrategy):
    """
    Chunks text by token count.
    Uses transformers library when available, falls back to word-based approximation.
    """

    # Bounded class-level negative cache for failed tokenizer names to avoid repeated import attempts
    # Protected by _failed_tokenizers_lock for thread-safe access
    _failed_tokenizers = _BoundedFailedTokenizerCache()
    _failed_tokenizers_lock = threading.Lock()

    def __init__(self,
                 language: str = 'en',
                 tokenizer_name: str = 'gpt2'):
        """
        Initialize token chunking strategy.

        Args:
            language: Language code for text processing
            tokenizer_name: Name of the tokenizer to use
        """
        super().__init__(language)
        self.tokenizer_name = tokenizer_name
        self._tokenizer = None
        self._tokenizer_init_attempted = False

        logger.debug(f"TokenChunkingStrategy initialized with tokenizer: {tokenizer_name}")

    @property
    def tokenizer(self) -> TokenizerProtocol:
        """Get or create tokenizer instance with caching of failed attempts."""
        if self._tokenizer is None:
            # Check if this tokenizer previously failed (thread-safe read)
            with TokenChunkingStrategy._failed_tokenizers_lock:
                previously_failed = self.tokenizer_name in TokenChunkingStrategy._failed_tokenizers

            # If we've already tried and failed for this tokenizer name, go straight to fallback
            if self._tokenizer_init_attempted or previously_failed:
                if not self._tokenizer_init_attempted:
                    logger.debug(f"Tokenizer '{self.tokenizer_name}' previously failed, using fallback")
                self._tokenizer = FallbackTokenizer(self.tokenizer_name)
                self._tokenizer_init_attempted = True
                return self._tokenizer

            self._tokenizer_init_attempted = True

            self._tokenizer = resolve_tokenizer(self.tokenizer_name)
            if isinstance(self._tokenizer, FallbackTokenizer):
                with TokenChunkingStrategy._failed_tokenizers_lock:
                    TokenChunkingStrategy._failed_tokenizers.add(self.tokenizer_name)

        return self._tokenizer

    def chunk(self,
              text: str,
              max_size: int,
              overlap: int = 0,
              **options) -> list[str]:
        """
        Chunk text by token count.

        Args:
            text: Text to chunk
            max_size: Maximum tokens per chunk
            overlap: Number of tokens to overlap between chunks
            **options: Additional options:
                - preserve_words: Try not to break words (when possible)
                - add_special_tokens: Include special tokens in encoding

        Returns:
            List of text chunks
        """
        return [result.text for result in self.chunk_with_metadata(text, max_size, overlap, **options)]

    def count_tokens(self, text: str) -> int:
        """
        Count tokens in text.

        Args:
            text: Text to count tokens for

        Returns:
            Token count
        """
        if hasattr(self.tokenizer, 'count_tokens'):
            return self.tokenizer.count_tokens(text)
        else:
            return len(self.tokenizer.encode(text))

    def chunk_with_metadata(self,
                            text: str,
                            max_size: int,
                            overlap: int = 0,
                            **options) -> list[ChunkResult]:
        """Chunk text and return metadata with best-possible char offsets.

        - Transformers (fast) tokenizers: use offset mapping to compute spans.
        - tiktoken: map token bytes to the source scalars they intersect.
        - Fallback tokenizer: approximate via word windows; precise char spans,
          approximate token counts.
        """
        if not self.validate_parameters(text, max_size, overlap):
            return []

        MAX_CHUNK_SIZE_TOKENS = 10000
        if max_size > MAX_CHUNK_SIZE_TOKENS:
            raise ValueError(
                f"max_size {max_size} exceeds maximum allowed {MAX_CHUNK_SIZE_TOKENS} tokens"
            )

        if overlap >= max_size:
            logger.warning(f"Overlap ({overlap}) >= max_size ({max_size}), setting to max_size - 1")
            overlap = max_size - 1

        # Fallback path: approximate by words for reliable character spans
        if isinstance(self.tokenizer, FallbackTokenizer):
            return self._chunk_with_metadata_fallback(text, max_size, overlap, **options)

        add_special = bool(options.get('add_special_tokens', False))

        token_ids: list[int]
        offsets: Optional[list[tuple[int, int]]] = None
        try:
            if hasattr(self.tokenizer, 'tokenizer'):
                tok = self.tokenizer.tokenizer
                try:
                    enc = tok(
                        text,
                        add_special_tokens=add_special,
                        return_offsets_mapping=True,
                        return_attention_mask=False,
                        return_special_tokens_mask=False,
                    )
                    token_ids = list(enc.get('input_ids') or enc['input_ids'])
                    offsets = list(enc.get('offset_mapping') or enc['offset_mapping'])
                except _TOKENS_TOKENIZATION_EXCEPTIONS:
                    token_ids = tok.encode(text, add_special_tokens=add_special)
                    offsets = None
            else:
                token_ids = self.tokenizer.encode(text)
                if hasattr(self.tokenizer, "source_offsets"):
                    offsets = self.tokenizer.source_offsets(token_ids, text)
        except _TOKENS_TOKENIZATION_EXCEPTIONS as e:
            logger.error(f"Tokenization failed: {e}")
            raise TokenizerError(f"Failed to tokenize text: {e}") from e

        if not token_ids:
            return []

        if offsets is None or len(offsets) != len(token_ids):
            offsets = self._reconstruct_offsets_by_decoding(token_ids, text)
        if offsets is None:
            # A normalizing/opaque decoder cannot always locate original token
            # boundaries. Return explicit word estimates retaining the entire source.
            return self._chunk_with_metadata_fallback(text, max_size, overlap, preserve_source=True)

        results: list[ChunkResult] = []
        boundary_options = {"strict_grapheme_end_expansion": self._strict_grapheme_mode(options)}
        previous_stop = 0
        for i in window_starts(len(token_ids), max_size, overlap):
            stop = min(i + max_size, len(token_ids))
            # Special tokens can be zero-width. Only inspect this window.
            left, right = i, stop - 1
            while left < stop and offsets[left][0] == offsets[left][1]:
                left += 1
            if left == stop:
                continue
            while right > left and offsets[right][0] == offsets[right][1]:
                right -= 1
            if right < previous_stop:  # Only the overlap and zero-width tokens remain.
                continue
            start_char = offsets[left][0]
            end_char = self._expand_end_to_grapheme_boundary(text, offsets[right][1], options=boundary_options)
            chunk_text = text[start_char:end_char]

            # Skip zero-length or unmapped spans to maintain monotonic progress
            if end_char <= start_char:
                continue

            md = ChunkMetadata(
                index=len(results),
                start_char=start_char,
                end_char=end_char,
                word_count=len(chunk_text.split()) if chunk_text else 0,
                token_count=stop - i,
                language=self.language,
                overlap_with_previous=max(0, previous_stop - i),
                method='tokens',
                options={'add_special_tokens': add_special},
            )
            if results:
                results[-1].metadata.overlap_with_next = md.overlap_with_previous
            results.append(ChunkResult(text=chunk_text, metadata=md))
            previous_stop = stop

        logger.debug(f"Created {len(results)} token-based chunks with metadata")
        return results

    # ------------------------ helpers for offsets ------------------------
    def _reconstruct_offsets_by_decoding(self, token_ids: list[int], text: str) -> list[tuple[int, int]] | None:
        """Verify decoded pieces against the source, including partial UTF-8 scalars."""
        pos = index = 0
        offsets = []
        try:
            decode = self.tokenizer.decode
            while index < len(token_ids):
                piece = decode([token_ids[index]])
                if "\ufffd" not in piece and text.startswith(piece, pos):
                    offsets.append((pos, pos + len(piece)))
                    pos += len(piece)
                    index += 1
                    continue
                if "\ufffd" not in piece:
                    return None
                # A scalar can span up to four byte tokens. Decode a bounded
                # neighborhood, then use both sides of each split to find which
                # scalar belongs to both tokens. Give up on ambiguous normalization.
                for stop in range(index + 2, min(index + 4, len(token_ids)) + 1):
                    group = decode(token_ids[index:stop])
                    if not group or "\ufffd" in group or not text.startswith(group, pos):
                        continue
                    starts, ends = [pos], []
                    for split in range(index + 1, stop):
                        before = decode(token_ids[index:split]).rstrip("\ufffd")
                        after = decode(token_ids[split:stop]).lstrip("\ufffd")
                        if not group.startswith(before) or not group.endswith(after):
                            return None
                        starts.append(pos + len(before))
                        ends.append(pos + len(group) - len(after))
                    pos += len(group)
                    ends.append(pos)
                    spans = list(zip(starts, ends, strict=True))
                    if any(start > end for start, end in spans):
                        return None
                    offsets.extend(spans)
                    index = stop
                    break
                else:
                    return None
        except _TOKENS_DECODE_EXCEPTIONS:
            return None
        return offsets if pos == len(text) else None

    def _chunk_with_metadata_fallback(
        self, text: str, max_size: int, overlap: int, *, preserve_source: bool = False, **options
    ) -> list[ChunkResult]:
        """Approximate token windows using words; precise char spans, approximate token counts."""
        ratio = getattr(self.tokenizer, 'tokens_per_word', {}).get(getattr(self.tokenizer, 'model_name', 'default'), 1.3)
        max_words = max(1, int(max_size / ratio))
        raw_overlap_words = int(overlap / ratio)
        overlap_words = 0 if max_words == 1 else max(0, min(max_words - 1, raw_overlap_words))

        # Build word spans
        spans: list[tuple[int, int]] = []
        words: list[str] = []
        pos = 0
        for part in text.split():
            idx = text.find(part, pos)
            if idx == -1:
                idx = pos
            start = idx
            end = idx + len(part)
            spans.append((start, end))
            words.append(part)
            pos = end

        if not words:
            return []

        results: list[ChunkResult] = []
        for wi in window_starts(len(words), max_words, overlap_words):
            j = min(len(words), wi + max_words)
            if j <= wi:
                break
            start_char = spans[wi][0]
            end_char = spans[j - 1][1]
            if preserve_source:
                start_char = spans[wi][0] if wi else 0
                end_char = spans[j][0] if j < len(words) else len(text)
                chunk_text = text[start_char:end_char]
            else:
                chunk_text = ' '.join(words[wi:j])
            md = ChunkMetadata(
                index=len(results),
                start_char=start_char,
                end_char=end_char,
                word_count=j - wi,
                token_count=int(round((j - wi) * ratio)),
                language=self.language,
                overlap_with_previous=overlap_words if wi > 0 else 0,
                overlap_with_next=overlap_words if j < len(words) else 0,
                method='tokens',
                options={'approximate': True},
            )
            results.append(ChunkResult(text=chunk_text, metadata=md))
        return results
    def chunk_generator(self,
                       text: str,
                       max_size: int,
                       overlap: int = 0,
                       **options) -> Generator[str, None, None]:
        """
        Memory-efficient generator version of chunk.

        Args:
            text: Text to chunk
            max_size: Maximum tokens per chunk
            overlap: Number of tokens to overlap between chunks
            **options: Additional options

        Yields:
            Individual text chunks
        """
        # For token-based chunking, we need to encode the full text
        # So we just use the regular chunk method
        chunks = self.chunk(text, max_size, overlap, **options)
        yield from chunks
