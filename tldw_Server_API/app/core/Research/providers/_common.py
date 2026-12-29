"""Shared query and snippet formatting for research collection providers."""


def build_query(query: str, focus_area: str) -> str:
    """Join the nonblank query and focus area in their original order."""
    return " ".join(part.strip() for part in (query, focus_area) if part and part.strip())


def truncate_snippet(text: str, *, max_len: int = 400) -> str:
    """Trim a snippet and keep its ellipsis within the character limit."""
    value = str(text or "").strip()
    if len(value) <= max_len:
        return value
    return value[: max_len - 3].rstrip() + "..."
