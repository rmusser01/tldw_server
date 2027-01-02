"""TASK-15900, TASK-15901 on PostgreSQL: the SQLite module's tests, run through this ``two_user_client``."""

from __future__ import annotations

import pytest

from tldw_Server_API.tests.AuthNZ.integration.test_identity_write_limits_postgres import (  # noqa: F401 - fixture
    two_user_client,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_mfa_sign_in_sqlite import (  # noqa: F401 - collected here
    test_a_failed_mfa_lookup_on_password_sign_in_fails_closed,
    test_a_link_to_an_account_that_must_enrol_is_refused_unspent,
    test_a_second_enrolment_cannot_replace_a_stored_secret_even_past_the_status_check,
    test_admin_required_mfa_enrols_at_password_sign_in,
    test_an_enrolment_challenge_dies_with_a_password_reset,
    test_inconclusive_mfa_state_is_unavailable,
    test_profile_reports_unknown_when_mfa_is_unavailable,
    test_removing_admin_requirement_keeps_enrolled_factor_after_restart,
    test_wrong_mfa_codes_count_across_the_link_and_mfa_login,
)
from tldw_Server_API.tests.AuthNZ_SQLite.test_signin_publication import (  # noqa: F401 - collected here
    test_failed_sign_in_preserves_all_slots_after_reopen,
)

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]
