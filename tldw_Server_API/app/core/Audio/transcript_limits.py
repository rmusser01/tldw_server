"""Resource policy for TreeSeg utterances and context-expanded embedding requests."""

MAX_ENTRIES = 4096
MAX_WIDTH = 32
MAX_SOURCE_CHARS = 500_000
MAX_EXPANDED_CHARS = 2_000_000
MAX_BLOCK_CHARS = 32_000
MAX_BATCH_ITEMS = 100
MAX_BATCH_CHARS = 256_000


class TranscriptLimitError(ValueError):
    """A transcript exceeds a TreeSeg work limit before any provider request."""


def checked_batch_size(texts: list[str], width: int, requested: int) -> int:
    """Measure exact window sizes in linear time, counting each newline separator.

    A fixed batch size based on the largest window bounds even a batch made up
    entirely of maximum-length blocks. Keep smaller configured batches intact.
    """
    if len(texts) > MAX_ENTRIES:
        raise TranscriptLimitError(f"TreeSeg supports at most {MAX_ENTRIES} entries")
    if not 0 <= width <= MAX_WIDTH:
        raise TranscriptLimitError(f"TreeSeg expansion width must be between 0 and {MAX_WIDTH}")
    if sum(map(len, texts)) > MAX_SOURCE_CHARS:
        raise TranscriptLimitError(f"TreeSeg source text exceeds {MAX_SOURCE_CHARS} characters")

    window = expanded = longest = 0
    for index, text in enumerate(texts):
        window += len(text)
        if index > width:
            window -= len(texts[index - width - 1])
        size = window + min(width, index)
        if size > MAX_BLOCK_CHARS:
            raise TranscriptLimitError(f"TreeSeg block exceeds {MAX_BLOCK_CHARS} characters")
        expanded += size
        if expanded > MAX_EXPANDED_CHARS:
            raise TranscriptLimitError(f"TreeSeg expanded text exceeds {MAX_EXPANDED_CHARS} characters")
        longest = max(longest, size)
    return min(max(1, requested), MAX_BATCH_ITEMS, MAX_BATCH_CHARS // max(1, longest))
