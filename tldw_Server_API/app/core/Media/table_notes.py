"""Conservative boundaries for table keys between cells and numbered notes."""

import re

MAX_TABLE_LEGENDS = 3
_TABLE_LEGEND = re.compile(r"(?:>[ \t]*)?\([A-Z]{1,4}\)[ \t]+[A-Z][\w '’-]{1,72}\.")


def is_table_legend(line: str) -> bool:
    """Recognize a single short parenthesized code definition, never arbitrary prose."""
    return bool(_TABLE_LEGEND.fullmatch(line.strip()))
