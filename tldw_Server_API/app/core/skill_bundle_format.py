"""Shared skill file selection for validation, parsing and integrity inventory."""

import re
from pathlib import PurePosixPath

SUPPORTING_FILE_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,99}$")
MAX_SUPPORTING_FILES_COUNT = 20
MAX_SUPPORTING_FILE_BYTES = 500_000
MAX_SUPPORTING_FILES_TOTAL_BYTES = 5 * 1024 * 1024
MAX_SKILL_MD_CHARACTERS = 500_000
MAX_SKILL_UPLOAD_BYTES = 6 * 1024 * 1024
_LEGACY_TEXT_SUFFIXES = {".md", ".txt", ".json", ".yaml", ".yml", ".py", ".sh"}


def is_skill_bundle_file(relative_path: str) -> bool:
    """Include all flat API filenames, retaining existing nested and legacy coverage."""
    return (
        SUPPORTING_FILE_NAME_PATTERN.fullmatch(relative_path) is not None
        or PurePosixPath(relative_path).suffix.lower() in _LEGACY_TEXT_SUFFIXES
    )
