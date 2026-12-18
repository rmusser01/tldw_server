"""Dependency-neutral canonical Claims owner identity validation."""

from pathlib import Path
from typing import Any

CLAIMS_MAX_OWNER_USER_ID = 9_223_372_036_854_775_807
_CLAIMS_MAX_OWNER_USER_ID_TEXT = str(CLAIMS_MAX_OWNER_USER_ID)


def is_routable_claims_owner_id_text(value: Any) -> bool:
    """Return whether value is a canonical positive signed-BIGINT owner id."""
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or not value.isascii()
        or not value.isdigit()
        or value == "0"
        or (len(value) > 1 and value.startswith("0"))
    ):
        return False
    maximum = _CLAIMS_MAX_OWNER_USER_ID_TEXT
    return len(value) < len(maximum) or (len(value) == len(maximum) and value <= maximum)

def existing_sqlite_claim_owner_ids(base: Path, media_db_name: str) -> set[int]:
    """Find canonical owner Media files without creating an account or following aliases."""
    try:
        return {
            int(entry.name)
            for entry in base.iterdir()
            if is_routable_claims_owner_id_text(entry.name) and not entry.is_symlink()
            and (entry / media_db_name).is_file() and not (entry / media_db_name).is_symlink()
        }
    except FileNotFoundError:
        return set()
