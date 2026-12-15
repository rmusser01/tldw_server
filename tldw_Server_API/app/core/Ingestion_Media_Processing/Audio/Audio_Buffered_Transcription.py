# Audio_Buffered_Transcription.py
#########################################
# Advanced Buffered/Chunked Transcription for Long Audio
# Based on NVIDIA's buffered inference implementation for RNNT models
# Supports multiple merge algorithms for optimal transcription quality
#
####################
# Function List
#
# 1. BufferedTranscriber - Base class for buffered transcription
# 2. MiddleMergeTranscriber - Middle token merge algorithm
# 3. LCSMergeTranscriber - Longest Common Subsequence merge
# 4. TDTMergeTranscriber - TDT-specific merge algorithm
# 5. transcribe_long_audio() - Main entry point for long audio transcription
#
####################

import math
from bisect import bisect_right
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np
from loguru import logger

from .stt_execution_contract import is_transcription_error_message

logger = logger


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Safely coerce a value to float, returning ``default`` on failure."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int = -1) -> int:
    """Safely coerce a value to int, returning ``default`` on failure."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _token_from_mapping(token: Any) -> Optional[dict[str, Any]]:
    """Normalize a token-like mapping into the internal token schema."""
    if not isinstance(token, dict):
        return None
    text = str(token.get("text", "") or "")
    duration = _safe_float(token.get("duration"), math.nan)
    start = _safe_float(token.get("start"), _safe_float(token.get("end"), math.nan) - duration)
    end = _safe_float(token.get("end"), start + duration)
    if not math.isfinite(start) or not math.isfinite(end):
        return None
    if end < start:
        end = start
    duration = _safe_float(token.get("duration"), max(end - start, 0.0))
    token_id = _safe_int(token.get("id"), -1)
    if token_id < 0:
        token_id = _safe_int(token.get("token_id"), -1)
    return {
        "id": token_id,
        "text": text,
        "start": start,
        "end": end,
        "duration": duration,
        "confidence": _safe_float(token.get("confidence"), 1.0),
    }


def _extract_tokens_from_mlx_artifact(artifact: Any) -> list[dict[str, Any]]:
    """Extract normalized token dictionaries from a Parakeet MLX artifact payload."""
    if not isinstance(artifact, dict):
        return []
    tokens: list[dict[str, Any]] = []
    raw_tokens = artifact.get("tokens")
    if isinstance(raw_tokens, list):
        for token in raw_tokens:
            token_norm = _token_from_mapping(token)
            if token_norm is not None:
                tokens.append(token_norm)
    if tokens:
        return tokens

    raw_sentences = artifact.get("sentences")
    if isinstance(raw_sentences, list):
        for sentence in raw_sentences:
            if not isinstance(sentence, dict):
                continue
            raw_words = sentence.get("tokens")
            if not isinstance(raw_words, list):
                continue
            for token in raw_words:
                token_norm = _token_from_mapping(token)
                if token_norm is not None:
                    tokens.append(token_norm)
    return tokens


def _token_match(a: dict[str, Any], b: dict[str, Any], overlap_duration: float) -> bool:
    """Return ``True`` when two tokens are considered the same overlap token."""
    return (
        _safe_int(a.get("id"), -1) >= 0
        and _safe_int(a.get("id"), -1) == _safe_int(b.get("id"), -1)
        and abs(_safe_float(a.get("start")) - _safe_float(b.get("start"))) < (overlap_duration / 2.0)
    )


def _longest_contiguous_end(
    left: list[dict[str, Any]], right: list[dict[str, Any]], duration: float
) -> Optional[tuple[int, int]]:
    """Return the ends of the longest accepted run, keeping the first equal run."""
    previous = [0] * (len(right) + 1)
    best = 0
    best_end = None
    for i, a in enumerate(left):
        row = [0] * len(previous)
        for j, b in enumerate(right):
            if _token_match(a, b, duration):
                length = previous[j] + 1
                row[j + 1] = length
                # For equal lengths, ends have the same row-major order as starts.
                if length > best:
                    best, best_end = length, (i, j)
        previous = row
    return best_end if best >= len(left) // 2 else None


def _subsequence_pairs(
    left: list[dict[str, Any]], right: list[dict[str, Any]], duration: float
) -> list[tuple[int, int]]:
    """Align the overlap, retaining the existing leftward backtracking tie break."""
    dp = [[0] * (len(right) + 1) for _ in range(len(left) + 1)]
    for i, a in enumerate(left, 1):
        for j, b in enumerate(right, 1):
            if _token_match(a, b, duration):
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    pairs = []
    i, j = len(left), len(right)
    while i and j:
        if _token_match(left[i - 1], right[j - 1], duration):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif dp[i - 1][j] > dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


class _TimedTokenBuffer:
    """Retain the settled prefix and index the earliest token a new window could affect."""

    def __init__(self, tokens: list[dict[str, Any]]) -> None:
        self.tokens = tokens
        self._max_ends: list[float] = []
        self._index(tokens)

    def _index(self, tokens: list[dict[str, Any]]) -> None:
        maximum = self._max_ends[-1] if self._max_ends else -math.inf
        for token in tokens:
            end = _safe_float(token.get("end"), 0.0)
            # A NaN must be checked by the midpoint filter. A prefix maximum
            # remains searchable even when individual token ends move backward.
            maximum = max(maximum, end) if not math.isnan(end) else math.inf
            self._max_ends.append(maximum)

    def text_after(self, start: float) -> str:
        """Read the previous timed words that can appear in an overlapping text-only window."""
        first = bisect_right(self._max_ends, start)
        return "".join(self.tokens[i]["text"] for i in range(first, len(self.tokens)) if self.tokens[i]["end"] > start)

    def _replace_tail(self, start: int, tail: list[dict[str, Any]]) -> None:
        self.tokens[start:] = tail
        del self._max_ends[start:]
        self._index(tail)

    def _midpoint(self, incoming: list[dict[str, Any]]) -> None:
        midpoint = (_safe_float(self.tokens[-1].get("end")) + _safe_float(incoming[0].get("start"))) / 2
        # NaN does not satisfy <=, even for a malformed token with a NaN end.
        start = bisect_right(self._max_ends, midpoint) if math.isfinite(midpoint) else 0
        tail = [t for t in self.tokens[start:] if _safe_float(t.get("end")) <= midpoint]
        tail.extend(t for t in incoming if _safe_float(t.get("start")) >= midpoint)
        self._replace_tail(start, tail)

    def merge(self, incoming: list[dict[str, Any]], duration: float, strategy: "MergeAlgorithm") -> None:
        if not incoming:
            return
        existing = self.tokens
        if (
            not existing
            or strategy == MergeAlgorithm.SIMPLE
            or _safe_float(existing[-1].get("end"), -math.inf) <= _safe_float(incoming[0].get("start"), math.inf)
        ):
            self._replace_tail(len(existing), incoming)
            return

        cutoff = _safe_float(incoming[0].get("start"), math.inf) - duration
        start = bisect_right(self._max_ends, cutoff)
        left = [
            existing[i] for i in range(start, len(existing)) if _safe_float(existing[i].get("end"), -math.inf) > cutoff
        ]
        limit = _safe_float(existing[-1].get("end"), -math.inf) + duration
        right = [t for t in incoming if _safe_float(t.get("start"), math.inf) < limit]
        # Preserve the historical mapping from filtered overlaps to the two raw
        # lists, including inputs with missing or out-of-order timestamps.
        offset = len(existing) - len(left)
        if min(len(left), len(right)) >= 2:
            if strategy == MergeAlgorithm.LCS:
                pairs = _subsequence_pairs(left, right, duration)
                if pairs:
                    self._splice_pairs(offset, incoming, pairs)
                    return
            else:
                end = _longest_contiguous_end(left, right, duration)
                if end is not None:
                    i, j = end
                    self._replace_tail(offset + i + 1, incoming[j + 1 :])
                    return
        self._midpoint(incoming)

    def _splice_pairs(self, offset: int, incoming: list[dict[str, Any]], pairs: list[tuple[int, int]]) -> None:
        start = offset + pairs[0][0] + 1
        tail: list[dict[str, Any]] = []
        for (i, j), (next_i, next_j) in zip(pairs, pairs[1:]):
            if next_j - j > next_i - i:
                tail.extend(incoming[j + 1 : next_j])
            else:
                tail.extend(self.tokens[offset + i + 1 : offset + next_i])
            tail.append(self.tokens[offset + next_i])
        tail.extend(incoming[pairs[-1][1] + 1 :])
        self._replace_tail(start, tail)


def _merge_tokens_longest_contiguous(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]], *, overlap_duration: float
) -> list[dict[str, Any]]:
    """Merge two independent token lists without modifying either input."""
    buffer = _TimedTokenBuffer(list(existing))
    buffer.merge(incoming, overlap_duration, MergeAlgorithm.MIDDLE)
    return buffer.tokens


def _merge_tokens_longest_common_subsequence(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]], *, overlap_duration: float
) -> list[dict[str, Any]]:
    """Merge two independent token lists with the LCS alignment."""
    buffer = _TimedTokenBuffer(list(existing))
    buffer.merge(incoming, overlap_duration, MergeAlgorithm.LCS)
    return buffer.tokens


def _source_intersection(begin: float, finish: float, start: float, end: float) -> Optional[tuple[float, float]]:
    """Intersect a model interval with real samples in the half-open source window."""
    if end <= start or begin >= end or finish < start or (begin < start and finish == start):
        return None
    return max(begin, start), min(finish, end)


def _observed_token(token: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Publish timing only for real samples, after aligning the model's complete token sequence."""
    window = token.get("_source_window")
    if window is None:
        return token
    bounds = _source_intersection(token["start"], token["end"], *window)
    if bounds is None:
        return None
    word = token.copy()
    del word["_source_window"]
    word["start"], word["end"] = bounds
    word["duration"] = word["end"] - word["start"]
    return word


def _tokens_to_sentence_dicts(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group token timing into sentence-like segments with aggregate confidence."""
    if not tokens:
        return []
    sentences: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for token in tokens:
        current.append(token)
        token_text = str(token.get("text", ""))
        is_sentence_boundary = any(symbol in token_text for symbol in ("!", "?", "。", "？", "！")) or "." in token_text
        if is_sentence_boundary:
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)

    out: list[dict[str, Any]] = []
    for sentence_tokens in sentences:
        text = "".join(str(token.get("text", "")) for token in sentence_tokens).strip()
        if not text:
            continue
        words = [word for token in sentence_tokens if (word := _observed_token(token)) is not None]
        if words:
            start, end = words[0]["start"], words[-1]["end"]
        else:
            start, end = sentence_tokens[0]["_source_window"][0], sentence_tokens[-1]["_source_window"][1]
        confidences = np.array([max(_safe_float(token.get("confidence"), 1.0), 1e-10) for token in sentence_tokens])
        confidence = float(np.exp(np.mean(np.log(confidences)))) if confidences.size else 1.0
        out.append(
            {
                "text": text,
                "start": start,
                "end": max(end, start),
                "duration": max(end - start, 0.0),
                "confidence": confidence,
                "tokens": words,
            }
        )
        if not words:
            out[-1]["timing_source"] = "chunk"
    return out


class MergeAlgorithm(Enum):
    """Supported merge algorithms for chunked transcription."""
    MIDDLE = "middle"      # Middle token merge (default for RNNT)
    LCS = "lcs"           # Longest Common Subsequence
    TDT = "tdt"           # TDT-specific algorithm
    OVERLAP = "overlap"    # Simple overlap removal
    SIMPLE = "simple"      # Simple concatenation


@dataclass
class BufferedTranscriptionConfig:
    """Configuration for buffered transcription."""
    chunk_duration: float = 2.0        # Chunk length in seconds
    total_buffer: float = 4.0          # Total buffer (chunk + padding) in seconds
    batch_size: int = 1                # Batch size for processing
    merge_algo: MergeAlgorithm = MergeAlgorithm.MIDDLE
    max_steps_per_timestep: int = 5    # For RNNT decoding
    stateful_decoding: bool = False    # Maintain state between chunks
    model_stride: float = 0.08         # Model's time stride in seconds (e.g., 80ms)
    preserve_timestamps: bool = False   # Preserve timing information
    device: str = 'cpu'                # Device for processing


class BufferedTranscriber:
    """
    Base class for buffered transcription of long audio files.

    Implements chunking and buffering strategy similar to NVIDIA's approach.
    """

    def __init__(self, config: BufferedTranscriptionConfig):
        """Initialize buffered transcriber with strict validation."""
        self.config = config
        self.transcription_history = []
        self.timestamp_history = []

        # Strict validation (do not silently correct invalid settings)
        if config.chunk_duration <= 0:
            raise ValueError("chunk_duration must be > 0 seconds")
        if config.total_buffer <= 0:
            raise ValueError("total_buffer must be > 0 seconds")
        if config.total_buffer < config.chunk_duration:
            raise ValueError(
                f"total_buffer ({config.total_buffer}s) must be >= chunk_duration ({config.chunk_duration}s)"
            )
        # Positive stride condition: total_buffer < 3 * chunk_duration
        if config.total_buffer >= 3.0 * config.chunk_duration:
            raise ValueError(
                "Invalid buffer settings: total_buffer must be < 3x chunk_duration to ensure positive stride. "
                f"Got chunk_duration={config.chunk_duration}s, total_buffer={config.total_buffer}s"
            )

        # Calculate chunk parameters
        self.chunk_samples_at_16k = int(config.chunk_duration * 16000)
        self.buffer_samples_at_16k = int(config.total_buffer * 16000)

        # Calculate tokens per chunk based on model stride
        self.tokens_per_chunk = math.ceil(config.chunk_duration / config.model_stride)

        # Calculate delays for merging
        left_padding = (config.total_buffer - config.chunk_duration) / 2
        self.mid_delay = math.ceil((config.chunk_duration + left_padding) / config.model_stride)

    def process_audio(
        self,
        audio_data: np.ndarray,
        sample_rate: int,
        transcribe_fn: Callable[[np.ndarray], str],
        progress_callback: Optional[Callable[[int, int], None]] = None
    ) -> str:
        """
        Process long audio with chunking and merging.

        Args:
            audio_data: Complete audio data
            sample_rate: Sample rate of audio
            transcribe_fn: Function to transcribe a single chunk
            progress_callback: Optional progress callback

        Returns:
            Complete transcription
        """
        # Resample if needed
        if sample_rate != 16000:
            audio_data = self._resample(audio_data, sample_rate, 16000)
            sample_rate = 16000

        # Precompute file-specific expected/allowed chunk counts
        padding_samples_pre = self.buffer_samples_at_16k - self.chunk_samples_at_16k
        stride_samples_pre = self.chunk_samples_at_16k - padding_samples_pre // 2
        if stride_samples_pre <= 0:
            raise ValueError(
                "Computed non-positive stride from provided settings. "
                f"chunk_samples={self.chunk_samples_at_16k}, buffer_samples={self.buffer_samples_at_16k}, "
                f"padding_samples={padding_samples_pre}. Ensure total_buffer < 3 * chunk_duration."
            )
        expected_chunks = max(1, math.ceil(len(audio_data) / stride_samples_pre))
        allowed_max_chunks = expected_chunks * 2  # 2x safety margin

        # Calculate chunks
        chunks = self._create_chunks(audio_data)
        num_chunks = len(chunks)
        # Enforce proportional upper bound
        if num_chunks > allowed_max_chunks:
            raise ValueError(
                f"Chunking produced {num_chunks} chunks which exceeds the file-specific maximum ({allowed_max_chunks}). "
                f"Expected around {expected_chunks} based on stride. Adjust chunk_duration/total_buffer."
            )

        logger.info(f"Processing {num_chunks} chunks with {self.config.merge_algo.value} algorithm")

        # Process each chunk
        chunk_results = []
        for i, chunk in enumerate(chunks):
            # Transcribe chunk
            result = transcribe_fn(chunk['audio'])

            # Store result with metadata
            chunk_results.append({
                'text': result,
                'start': chunk['start'],
                'end': chunk['end'],
                'overlap_start': chunk.get('overlap_start', 0),
                'overlap_end': chunk.get('overlap_end', 0)
            })

            # Progress callback
            if progress_callback:
                progress_callback(i + 1, num_chunks)

        # Merge results
        merged_text = self._merge_results(chunk_results)

        return merged_text

    def _create_chunks(self, audio_data: np.ndarray) -> list[dict]:
        """
        Create overlapping chunks from audio data.

        Returns list of chunk dictionaries with audio and metadata.
        """
        chunks = []
        total_samples = len(audio_data)

        # Calculate stride (non-overlapping part)
        padding_samples = self.buffer_samples_at_16k - self.chunk_samples_at_16k
        stride_samples = self.chunk_samples_at_16k - padding_samples // 2
        if stride_samples <= 0:
            raise ValueError(
                "Computed non-positive stride from provided settings. "
                f"chunk_samples={self.chunk_samples_at_16k}, buffer_samples={self.buffer_samples_at_16k}, "
                f"padding_samples={padding_samples}. Ensure total_buffer < 3 * chunk_duration."
            )

        # Create chunks
        position = 0
        while position < total_samples:
            # Calculate chunk boundaries
            chunk_start = max(0, position - padding_samples // 2)
            chunk_end = min(total_samples, position + self.chunk_samples_at_16k + padding_samples // 2)

            # Extract chunk
            chunk_audio = audio_data[chunk_start:chunk_end]

            # Pad if needed
            if len(chunk_audio) < self.buffer_samples_at_16k:
                chunk_audio = np.pad(
                    chunk_audio,
                    (0, self.buffer_samples_at_16k - len(chunk_audio)),
                    mode='constant'
                )

            chunks.append({
                'audio': chunk_audio,
                'start': chunk_start / 16000,  # Convert to seconds
                'end': chunk_end / 16000,
                'overlap_start': (position - chunk_start) / 16000 if position > chunk_start else 0,
                'overlap_end': (chunk_end - (position + self.chunk_samples_at_16k)) / 16000
                             if chunk_end > position + self.chunk_samples_at_16k else 0
            })

            # Move to next position
            position += stride_samples

        return chunks

    def _merge_results(self, chunk_results: list[dict]) -> str:
        """
        Merge chunk results based on configured algorithm.

        Override this in subclasses for specific merge strategies.
        """
        if self.config.merge_algo == MergeAlgorithm.SIMPLE:
            # Simple concatenation
            return ' '.join(r['text'] for r in chunk_results if r['text'])
        else:
            # Default to middle merge
            return self._middle_merge(chunk_results)

    def _middle_merge(self, chunk_results: list[dict]) -> str:
        """
        Implement middle token merge algorithm.

        Removes overlapping portions from chunk boundaries.
        """
        if not chunk_results:
            return ""

        merged_texts = []

        for i, result in enumerate(chunk_results):
            text = result['text']
            if not text:
                continue

            if i > 0 and result['overlap_start'] > 0:
                # Remove overlapping start portion
                words = text.split()
                overlap_ratio = result['overlap_start'] / self.config.chunk_duration
                words_to_skip = int(len(words) * overlap_ratio * 0.5)  # Take middle
                text = ' '.join(words[words_to_skip:]) if words_to_skip < len(words) else text

            if i < len(chunk_results) - 1 and result['overlap_end'] > 0:
                # Remove overlapping end portion
                words = text.split()
                overlap_ratio = result['overlap_end'] / self.config.chunk_duration
                words_to_keep = len(words) - int(len(words) * overlap_ratio * 0.5)
                text = ' '.join(words[:words_to_keep]) if words_to_keep > 0 else text

            merged_texts.append(text)

        return ' '.join(merged_texts)

    def _resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """Resample audio to target sample rate.

        Must always return audio at ``target_sr``. Both callers set
        ``sample_rate = 16000`` immediately after calling this, unconditionally, so
        returning the input unchanged does not degrade quality -- it makes the declared
        rate false. Without librosa, 48 kHz audio was relabelled 16 kHz and the
        transcriber then read samples 3x too dense: garbage transcript, every timestamp
        3x short, and HTTP 200 with the warning buried in the logs. See TASK-13304.

        librosa stays the primary path because its resampling is higher quality. The
        fallback is the one already used by Audio_Transcription_Lib -- scipy polyphase
        when available, linear interpolation otherwise -- imported lazily because pulling
        that module in eagerly drags heavy optional dependencies into every import of
        this one.
        """
        if orig_sr <= 0 or target_sr <= 0:
            raise ValueError(f"sample rate must be positive, got {orig_sr} Hz -> {target_sr} Hz")
        if orig_sr == target_sr or len(audio) == 0:
            return np.asarray(audio, dtype=np.float32)
        try:
            import librosa
            return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
        except ImportError:
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Lib import (
                _resample_audio_without_librosa,
            )

            logger.warning(
                "librosa not available; resampling {} Hz -> {} Hz with the scipy/linear "
                "fallback instead of returning the audio unchanged",
                orig_sr,
                target_sr,
            )
            return _resample_audio_without_librosa(audio, orig_sr, target_sr=target_sr)


class LCSMergeTranscriber(BufferedTranscriber):
    """
    Transcriber using Longest Common Subsequence merge algorithm.

    Better handling of overlapping regions by finding common sequences.
    """

    def _merge_results(self, chunk_results: list[dict]) -> str:
        """Merge using LCS algorithm."""
        if not chunk_results:
            return ""

        if len(chunk_results) == 1:
            return chunk_results[0]['text']

        # Start with first chunk
        merged = chunk_results[0]['text']

        for i in range(1, len(chunk_results)):
            current = chunk_results[i]['text']
            if not current:
                continue

            # Find LCS between end of merged and start of current
            merged = self._merge_with_lcs(merged, current)

        return merged

    def _merge_with_lcs(self, text1: str, text2: str) -> str:
        """
        Merge two texts using LCS to find overlap.
        """
        words1 = text1.split()
        words2 = text2.split()

        if not words1:
            return text2
        if not words2:
            return text1

        # First try a quick contiguous overlap check on boundaries
        max_overlap = min(len(words1), len(words2), 10)
        for overlap_size in range(max_overlap, 0, -1):
            if words1[-overlap_size:] == words2[:overlap_size]:
                return ' '.join(words1 + words2[overlap_size:])

        # Fallback to true LCS over boundary windows to remove duplicated phrases
        w1 = words1[-20:]  # last window of first text
        w2 = words2[:20]   # first window of second text
        m, n = len(w1), len(w2)
        # Build DP table
        L = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m - 1, -1, -1):
            for j in range(n - 1, -1, -1):
                if w1[i] == w2[j]:
                    L[i][j] = 1 + L[i + 1][j + 1]
                else:
                    L[i][j] = max(L[i + 1][j], L[i][j + 1])
        lcs_len = L[0][0]

        # If LCS is reasonably informative (>=2 words), skip up to last match in w2
        if lcs_len >= 2:
            # Reconstruct to get last matched index in w2
            i = j = 0
            last_j = -1
            while i < m and j < n:
                if w1[i] == w2[j]:
                    last_j = j
                    i += 1
                    j += 1
                elif L[i + 1][j] >= L[i][j + 1]:
                    i += 1
                else:
                    j += 1
            # Merge skipping the overlapped prefix in words2
            skip = (last_j + 1) if last_j >= 0 else 0
            return ' '.join(words1 + words2[skip:])

        # No overlap found, simple concatenation
        return text1 + ' ' + text2

    def _lcs_length(self, X: list[str], Y: list[str]) -> int:
        """
        Calculate length of longest common subsequence.
        """
        m, n = len(X), len(Y)
        L = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(m + 1):
            for j in range(n + 1):
                if i == 0 or j == 0:
                    L[i][j] = 0
                elif X[i-1] == Y[j-1]:
                    L[i][j] = L[i-1][j-1] + 1
                else:
                    L[i][j] = max(L[i-1][j], L[i][j-1])

        return L[m][n]


@dataclass
class _RecognitionSpan:
    """A run of timed tokens or text recognized within an actual audio window."""

    start: float
    end: float
    text: str = ""
    timed: Optional[_TimedTokenBuffer] = None
    sentence_timing: bool = False
    partial_tokens: Optional[list[dict[str, Any]]] = None


def _overlapping_words(spans: list[_RecognitionSpan], incoming: str, start: float) -> int:
    """Count words shared by the incoming prefix and the still-overlapping transcript suffix."""
    right = incoming.split()
    remaining = len(right)
    suffix = []
    for span in reversed(spans):
        if not remaining or span.end <= start:
            break
        text = span.text if span.timed is None else span.timed.text_after(start)
        words = text.rsplit(maxsplit=remaining)[-remaining:]
        suffix.append(words)
        remaining -= len(words)

    # Longest prefix of the incoming words which is also a suffix of the left
    # boundary. A separator prevents matching past the end of the incoming words.
    sequence = [*right, None, *(word for part in reversed(suffix) for word in part)]
    prefix = [0] * len(sequence)
    for i in range(1, len(sequence)):
        matched = prefix[i - 1]
        while matched and sequence[i] != sequence[matched]:
            matched = prefix[matched - 1]
        prefix[i] = matched + int(sequence[i] == sequence[matched])
    return prefix[-1]


def _word_evidence_in_text(text: str, tokens: list[dict[str, Any]], first: int, stop: int) -> list[dict[str, Any]]:
    """Keep observed words that occur, in order, within the retained slice of a partial transcript."""
    retained = []
    position = 0
    for token in tokens:
        value = token["text"].strip()
        if not value:
            continue
        found = text.find(value, position)
        if found >= 0:
            position = found + len(value)
            if first <= found and position <= stop:
                retained.append(token)
    return retained


def _trim_previous_words(spans: list[_RecognitionSpan], shared: int, *, include_sentences: bool) -> int:
    """Remove repeated text when the incoming recognition supplies better timing."""
    while shared and spans:
        span = spans[-1]
        if span.timed is not None or ((span.partial_tokens or span.sentence_timing) and not include_sentences):
            break
        parts = span.text.rsplit(maxsplit=shared)
        if len(parts) > shared:
            if span.partial_tokens:
                span.partial_tokens = _word_evidence_in_text(span.text, span.partial_tokens, 0, len(parts[0]))
            span.text = parts[0]
            return 0
        shared -= len(parts)
        spans.pop()
    return shared


def _append_text_spans(spans: list[_RecognitionSpan], incoming: list[_RecognitionSpan], dedupe: bool) -> None:
    """Match only the boundary between calls. Repetitions within a call are speech."""
    shared = 0
    if dedupe and spans and spans[-1].end > incoming[0].start:
        boundary = [part for part in incoming if part.start < spans[-1].end]
        shared = _overlapping_words(spans, " ".join(part.text for part in boundary), incoming[0].start)
        if all(part.sentence_timing or part.partial_tokens for part in boundary):
            shared = _trim_previous_words(spans, shared, include_sentences=False)
    for part in incoming:
        if shared:
            remainder = part.text.split(maxsplit=shared)
            if len(remainder) <= shared:
                shared -= len(remainder)
                if spans and spans[-1].timed is None and not spans[-1].sentence_timing:
                    spans[-1].end = max(spans[-1].end, part.end)
                continue
            if part.partial_tokens:
                # Only retain word evidence for the suffix that will be published.
                cut = len(part.text) - len(remainder[-1])
                part.partial_tokens = _word_evidence_in_text(part.text, part.partial_tokens, cut, len(part.text))
            part.text = remainder[-1]
            shared = 0
        spans.append(part)


def _window_parts(result: Any, start: float, end: float) -> list[_RecognitionSpan]:
    """Separate complete timing, partial word evidence and text within one provider call."""
    if not isinstance(result, dict):
        text = str(result or "").strip()
        return [_RecognitionSpan(start, end, text=text)] if text else []

    def piece(row: dict[str, Any], words: list[dict[str, Any]], *, sentence: bool) -> _RecognitionSpan:
        text = str(row.get("text") or "").strip()
        raw = row.get("tokens")
        if not text and isinstance(raw, list):
            text = "".join(str(t.get("text") or "") for t in raw if isinstance(t, dict)).strip()
        timed_text = "".join(word["text"] for word in words).strip()
        for word in words:
            word["start"] += start
            word["end"] += start
            word["duration"] = max(word["end"] - word["start"], 0.0)
            if word["start"] < start or word["start"] >= end or word["end"] > end:
                # Decoder timings participate in alignment even when a subword
                # falls in zero padding. Clip its public evidence after merging.
                word["_source_window"] = start, end
        if words and (not text or text.split() == timed_text.split()):
            return _RecognitionSpan(start, end, timed=_TimedTokenBuffer(words))
        if words:
            words = [
                observed
                for word in _word_evidence_in_text(text, words, 0, len(text))
                if (observed := _observed_token(word)) is not None
            ]
        begin = _safe_float(row.get("start"), math.nan)
        finish = _safe_float(row.get("end"), math.nan)
        if sentence and math.isfinite(begin) and math.isfinite(finish) and begin < finish:
            bounds = _source_intersection(start + begin, start + finish, start, end)
            if bounds is not None:
                return _RecognitionSpan(*bounds, text=text, sentence_timing=True, partial_tokens=words)
        return _RecognitionSpan(start, end, text=text, partial_tokens=words)

    words = _extract_tokens_from_mlx_artifact(result)
    text = str(result.get("text") or "").strip()
    if words and text and text.split() == "".join(t["text"] for t in words).split():
        return [piece(result, words, sentence=False)]
    sentences = result.get("sentences")
    if isinstance(sentences, list) and sentences:
        rows = [s for s in sentences if isinstance(s, dict) and str(s.get("text") or "").strip()]
        sentence_text = " ".join(str(s["text"]).strip() for s in rows)
        if rows and (not text or text.split() == sentence_text.split()):
            # The normalizer also exposes sentence tokens as a flat list. Use
            # the sentence structure if it accounts for all the word evidence.
            groups = [_extract_tokens_from_mlx_artifact(row) for row in rows]
            if [word for group in groups for word in group] == words:
                parts = [piece(row, group, sentence=True) for row, group in zip(rows, groups)]
                if any(part.timed is None for part in parts):
                    return parts
    part = piece(result, words, sentence=False)
    return [part] if part.text or part.timed is not None else []


def _append_span(
    spans: list[_RecognitionSpan], part: _RecognitionSpan, overlap: float, strategy: MergeAlgorithm
) -> None:
    buffer = part.timed
    if buffer is None:
        _append_text_spans(spans, [part], strategy != MergeAlgorithm.SIMPLE)
        return
    tokens, start, end = buffer.tokens, part.start, part.end
    if spans and spans[-1].timed is None and spans[-1].end > start and strategy != MergeAlgorithm.SIMPLE:
        # Remove duplicated words from coarse windows, keeping the recognizer's
        # timing for those words in the incoming window.
        boundary = "".join(t["text"] for t in tokens if t["start"] < spans[-1].end)
        shared = _overlapping_words(spans, boundary, start)
        _trim_previous_words(spans, shared, include_sentences=True)
    if spans and spans[-1].timed is not None:
        spans[-1].timed.merge(tokens, overlap, strategy)
        spans[-1].end = end
    else:
        spans.append(part)


def _buffered_artifact(spans: list[_RecognitionSpan]) -> dict[str, Any]:
    """Include untimed speech in public sentence order, retaining only observed word times."""
    text_parts: list[str] = []
    tokens: list[dict[str, Any]] = []
    sentences: list[dict[str, Any]] = []
    for span in spans:
        if span.timed is None:
            text_parts.append(span.text)
            words = span.partial_tokens or []
            tokens.extend(words)
            sentence = {"text": span.text, "start": span.start, "end": span.end, "tokens": words}
            if not span.sentence_timing:
                sentence["timing_source"] = "chunk"
            sentences.append(sentence)
        else:
            observed = span.timed.tokens
            tokens.extend(word for token in observed if (word := _observed_token(token)) is not None)
            text = "".join(t["text"] for t in observed).strip()
            if text:
                text_parts.append(text)
            sentences.extend(_tokens_to_sentence_dicts(observed))
    has_timing = bool(tokens) or any(span.sentence_timing or span.timed is not None for span in spans)
    return {"text": " ".join(text_parts), "tokens": tokens, "sentences": sentences if has_timing else []}


def transcribe_long_audio(
    audio_path: Union[str, Path, np.ndarray],
    model_name: str = "parakeet",
    variant: str = "mlx",
    chunk_duration: float = 30.0,
    total_buffer: Optional[float] = None,
    merge_algo: str = "middle",
    device: str = "cpu",
    progress_callback: Optional[Callable[[int, int], None]] = None,
    *,
    return_structured: bool = False,
    model_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    decoding_mode: Optional[str] = None,
    beam_size: Optional[int] = None,
    length_penalty: Optional[float] = None,
    patience: Optional[float] = None,
    duration_reward: Optional[float] = None,
    sentence_max_words: Optional[int] = None,
    sentence_silence_gap: Optional[float] = None,
    sentence_max_duration: Optional[float] = None,
) -> Union[str, dict[str, Any]]:
    """
    Transcribe long audio files using buffered/chunked processing.

    Args:
        audio_path: Path to audio file or numpy array
        model_name: Model to use ('parakeet', 'canary')
        variant: Model variant ('standard', 'onnx', 'mlx')
        chunk_duration: Duration of each chunk in seconds
        total_buffer: Total buffer size (chunk + padding)
        merge_algo: Merge algorithm ('middle', 'lcs', 'overlap', 'simple')
        device: Device for processing
        progress_callback: Optional callback for progress

    Returns:
        Complete transcription
    """
    import soundfile as sf

    # Load audio
    if isinstance(audio_path, (str, Path)):
        audio_data, sample_rate = sf.read(str(audio_path))
    else:
        audio_data = audio_path
        sample_rate = 16000  # Assume 16kHz

    # Convert to mono if needed
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    # Determine default total_buffer if not provided: 1.5x chunk (strictly < 3x)
    if total_buffer is None:
        total_buffer = max(chunk_duration, min(chunk_duration * 1.5, chunk_duration * 2.9))

    # Create config
    config = BufferedTranscriptionConfig(
        chunk_duration=chunk_duration,
        total_buffer=total_buffer,
        merge_algo=MergeAlgorithm(merge_algo),
        device=device
    )

    # Select transcriber based on merge algorithm
    if config.merge_algo == MergeAlgorithm.LCS:
        transcriber = LCSMergeTranscriber(config)
    else:
        transcriber = BufferedTranscriber(config)

    # Create transcribe function
    def transcribe_chunk(chunk_audio: np.ndarray) -> Union[str, dict[str, Any]]:
        # Import appropriate transcription function
        if variant == 'mlx':
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_MLX import (
                transcribe_with_parakeet_mlx,
            )
            return transcribe_with_parakeet_mlx(
                chunk_audio,
                sample_rate=16000,
                return_structured=return_structured,
                model_path=model_path,
                cache_dir=cache_dir,
                decoding_mode=decoding_mode,
                beam_size=beam_size,
                length_penalty=length_penalty,
                patience=patience,
                duration_reward=duration_reward,
                sentence_max_words=sentence_max_words,
                sentence_silence_gap=sentence_silence_gap,
                sentence_max_duration=sentence_max_duration,
            )
        elif variant == 'onnx':
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Parakeet_ONNX import (
                transcribe_with_parakeet_onnx,
            )
            return transcribe_with_parakeet_onnx(chunk_audio, sample_rate=16000, device=device)
        else:
            from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio.Audio_Transcription_Nemo import (
                transcribe_with_nemo,
            )
            return transcribe_with_nemo(
                chunk_audio,
                sample_rate=16000,
                model=model_name,
                variant=variant
            )

    if variant == "mlx" and return_structured:
        if sample_rate != 16000:
            audio_data = transcriber._resample(audio_data, sample_rate, 16000)
            sample_rate = 16000

        chunks = transcriber._create_chunks(audio_data)
        total_chunks = len(chunks)
        spans: list[_RecognitionSpan] = []

        for idx, chunk in enumerate(chunks):
            result = transcribe_chunk(chunk["audio"])
            if progress_callback:
                progress_callback(idx + 1, total_chunks)
            if is_transcription_error_message(result):
                return result
            start = _safe_float(chunk.get("start"))
            end = _safe_float(chunk.get("end"), start + len(chunk["audio"]) / sample_rate)
            parts = _window_parts(result, start, end)
            if not parts:
                continue
            strategy = config.merge_algo
            if all(part.timed is None for part in parts):
                _append_text_spans(spans, parts, strategy != MergeAlgorithm.SIMPLE)
                continue
            overlap = max(_safe_float(chunk.get("overlap_start")), _safe_float(chunk.get("overlap_end")), 0.0)
            for part in parts:
                _append_span(spans, part, overlap, strategy)
                strategy = MergeAlgorithm.SIMPLE

        return _buffered_artifact(spans)

    # Process audio with legacy text merge
    return transcriber.process_audio(
        audio_data,
        sample_rate,
        transcribe_chunk,
        progress_callback
    )


#######################################################################################################################
# End of Audio_Buffered_Transcription.py
#######################################################################################################################
