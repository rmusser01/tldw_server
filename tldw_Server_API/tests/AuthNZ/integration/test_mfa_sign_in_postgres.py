"""TASK-15900, TASK-15901 on PostgreSQL: the SQLite module's tests, run through this ``two_user_client``."""

from __future__ import annotations

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_identity_write_limits_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_mfa_sign_in_sqlite import (  # noqa: F401 - collected here
    test_a_failed_mfa_lookup_on_password_sign_in_fails_closed,
    test_wrong_mfa_codes_count_across_the_link_and_mfa_login,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
