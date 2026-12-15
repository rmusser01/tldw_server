"""TASK-15682 PR 2b on PostgreSQL: the SQLite route tests, imported and run here.

Each test below is a ``tests/AuthNZ_SQLite`` module's, run through ``two_user_client`` on PostgreSQL. There the
second-connection guard is not installed, so they pin the answers and the stored rows.
"""

from __future__ import annotations

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_admin_step_up_token_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite._account_lock_fixtures import (  # noqa: F401 - fixtures
    lockable,
    take_back_stores_in_tmp,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_auth_mail_write_lock_sqlite import (  # noqa: F401 - collected here
    test_forgot_password_mails_after_the_token_is_committed,
    test_mail_routes_send_without_the_write_lock,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_auth_rg_daily_cap_sqlite import (  # noqa: F401 - collected here
    test_forgot_password_daily_cap_is_enforced,
    test_reset_password_daily_cap_is_enforced,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_connector_routes_write_lock_sqlite import (  # noqa: F401 - collected here
    connectors_ctx,
    test_connector_jobs_are_queued_and_the_key_use_recorded,
    test_connector_oauth_callback_runs_without_the_write_lock,
    test_connector_provider_calls_run_without_the_write_lock,
    test_connector_webhook_queues_once_and_deduplicates_replay,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_invite_redeem_sqlite import (  # noqa: F401 - collected here
    test_invite_redeem_adds_the_member_once,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
