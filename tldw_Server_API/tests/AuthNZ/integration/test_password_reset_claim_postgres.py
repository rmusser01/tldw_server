"""Run the password-reset HTTP contracts on the isolated AuthNZ PostgreSQL app."""

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_admin_step_up_token_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_password_reset_claim_sqlite import (  # noqa: F401 - collected here
    test_credential_write_failure_rolls_back_claim_then_allows_one_retry,
    test_two_reset_requests_commit_only_the_winning_password,
)

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]
