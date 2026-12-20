"""Research fixtures must return control to the exact previous owner after teardown."""

import pytest

from tldw_Server_API.app.core.DB_Management.scope_context import ScopeContext, get_scope, scoped_context
from tldw_Server_API.tests.DB_Management.test_postgres_nonowner_runtime import migrated_runtime as migrated_runtime
from tldw_Server_API.tests.Sync.test_research_chat_exchange import library as library
from tldw_Server_API.tests.Sync.test_research_source_exchange import backend as backend


@pytest.fixture(autouse=True)
def previous_owner():
    with scoped_context(
        user_id=202, org_ids=[17], team_ids=[23], active_org_id=17, active_team_id=23, is_admin=True
    ) as original:
        yield
        if get_scope() is not original:
            pytest.fail("Research fixture teardown leaked its owner into the next operation")


def _check_research_owner():
    expected = ScopeContext(user_id=101, org_ids=[], team_ids=[], active_org_id=None, active_team_id=None)
    if get_scope() != expected:
        pytest.fail("Research scope must exclude the calling owner's memberships and privileges")


@pytest.mark.usefixtures("library")
def test_chat_library_scopes_only_its_own_operations():
    _check_research_owner()


@pytest.mark.usefixtures("backend")
def test_source_backend_scopes_only_its_own_operations():
    _check_research_owner()
