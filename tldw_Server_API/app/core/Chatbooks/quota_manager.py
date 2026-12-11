# quota_manager.py
# Description: Quota helpers for chatbook operations
#
"""
Quota Manager for Chatbook Operations
--------------------------------------

Per-user daily export/import limits and concurrent-job limits are UserProfiles
``limits.chatbooks_*`` values, enforced in ``chatbook_service`` job admission.
This module keeps only the off switch that admission reads and the fixed file-size cap.
"""

import json
import os
from typing import Any, Optional

from tldw_Server_API.app.core.config import usage_quotas_enabled
from tldw_Server_API.app.core.DB_Management.chacha.native_ownership_types import decode_native_admission
from tldw_Server_API.app.core.testing import is_truthy

from .openwebui_hydration_jobs import OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE


def _env_flag(name: str) -> bool:
    return is_truthy(os.getenv(name))


def count_import_quota_rows(cursor: Any, *, owner_user_id: str) -> int:
    """Count import rows, excluding only owner-qualified hydration carriers."""
    rows = iter(cursor.fetchone, None) if hasattr(cursor, "fetchone") else iter(cursor or ())
    count = 0
    for row in rows:
        raw, path = (row["metadata"], row["chatbook_path"]) if hasattr(row, "keys") else row[:2]
        try:
            metadata = json.loads(raw) if isinstance(raw, str) else raw
            if path == "" and isinstance(metadata, dict) and metadata.get("acceptance_kind") == OPENWEBUI_ATTACHMENT_HYDRATION_JOB_TYPE:
                parameters = metadata.get("hydration_parameters")
                if (
                    isinstance(parameters, dict)
                    and set(parameters) == {"openwebui_data_root", "scope", "process_supported_files"}
                    and isinstance(parameters["openwebui_data_root"], str)
                    and isinstance(parameters["scope"], dict)
                    and type(parameters["process_supported_files"]) is bool
                ):
                    decode_native_admission(metadata.get("chat_write_admission"), expected_client_id=owner_user_id)
                    continue
        except (TypeError, ValueError, RecursionError):
            # A malformed historical row still counts against existing import limits.
            pass
        count += 1
    return count


# Fixed per-request guardrail (spec 2 §7 keeps it; it is not a usage quota).
MAX_CHATBOOK_FILE_SIZE_MB = 100


class QuotaManager:
    """Chatbook quota helpers.

    Per-user daily export/import limits and concurrent-job limits are UserProfiles
    ``limits.chatbooks_*`` values, enforced in ``chatbook_service`` job admission.
    This class keeps only the off switch that admission reads and the fixed file-size cap.
    """

    def __init__(self, user_id: str, user_tier: str = "free", db: Optional[Any] = None):
        """Bind to a user; ``user_tier`` is accepted for compatibility and ignored."""
        self.user_id = user_id
        self.db = db
        self._quotas_disabled = (
            not usage_quotas_enabled()
            or _env_flag("CHATBOOKS_DISABLE_QUOTAS")
            or _env_flag("TEST_MODE")
            or _env_flag("TESTING")
            or bool(os.getenv("PYTEST_CURRENT_TEST"))
        )

    async def check_file_size(self, file_size_bytes: int) -> tuple[bool, str]:
        """Refuse a file larger than MAX_CHATBOOK_FILE_SIZE_MB."""
        if file_size_bytes > MAX_CHATBOOK_FILE_SIZE_MB * 1024 * 1024:
            return False, f"File too large. Maximum size is {MAX_CHATBOOK_FILE_SIZE_MB}MB"
        return True, "File size OK"
