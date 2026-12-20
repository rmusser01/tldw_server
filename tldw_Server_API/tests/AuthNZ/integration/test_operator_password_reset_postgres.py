"""Run the operator recovery contract with isolated PostgreSQL accounts."""

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_admin_step_up_token_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_operator_password_reset_sqlite import (  # noqa: F401 - collected here
    test_operator_reset_missing_username_does_not_revoke_existing_sessions,
    test_operator_reset_revokes_only_the_named_users_sessions,
    test_operator_reset_rolls_back_on_invalidation_failure_and_retries,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
