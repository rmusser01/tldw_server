"""Chapter detection shared by audiobook previews and synthesis."""

from __future__ import annotations

from tldw_Server_API.app.core.Audiobooks.audiobook_schemas import ChapterPreview
from tldw_Server_API.app.core.Chunking.strategies.ebook_chapters import EbookChapterChunkingStrategy


def detect_chapters(
    text: str,
    *,
    language: str | None = None,
    custom_pattern: str | None = None,
) -> list[ChapterPreview]:
    """Project ebook chapter boundaries into audiobook previews for a complete source."""
    if not text or not text.strip():
        return []
    lang = language or "en"
    strategy = EbookChapterChunkingStrategy(language=lang)
    word_count = max(1, len(text.split()))
    results = strategy.chunk_with_metadata(
        text,
        max_size=word_count,
        overlap=0,
        custom_chapter_pattern=custom_pattern,
    )
    chapters: list[ChapterPreview] = []
    for result in results:
        options = getattr(result.metadata, "options", {}) or {}
        title = options.get("chapter_title")
        chapter_id = f"ch_{result.metadata.index + 1:03d}"
        start, end = result.metadata.start_char, result.metadata.end_char
        if start is None or end is None:
            raise ValueError("Chapter detection requires source offsets")
        chapters.append(
            ChapterPreview(
                chapter_id=chapter_id,
                title=title,
                start_offset=start,
                end_offset=end,
                word_count=result.metadata.word_count,
            )
        )
    return chapters
