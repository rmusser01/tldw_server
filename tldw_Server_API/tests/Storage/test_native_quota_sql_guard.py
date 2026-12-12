"""Native reservation SQL must survive the managed AuthNZ guard on both engines."""

import pytest

from tldw_Server_API.app.core.AuthNZ.native_quota_erasure_schema import (
    QUOTA_ERASURE_INSTALL_LOCK,
    native_quota_erasure_schema_statements,
)
from tldw_Server_API.app.core.AuthNZ.profile_user_write_guard import ProfileUserWriteRejected, _guard_sql
from tldw_Server_API.app.core.AuthNZ.repos.generated_files_repo import _TransactionBoundPool
from tldw_Server_API.app.core.AuthNZ.repos.native_storage_repo import original_quota_json
from tldw_Server_API.app.core.DB_Management.storage_quota_reservation_store import (
    NativeQuotaOwner,
    NativeQuotaReservationStore,
)


def test_managed_postgres_allows_the_exact_quota_terminal_bootstrap():
    guard_args = {"backend": "postgres", "connection_identity": object(), "operation": "execute"}
    statements = native_quota_erasure_schema_statements(postgres=True)
    for statement in (QUOTA_ERASURE_INSTALL_LOCK, *statements):
        assert _guard_sql(statement, **guard_args) == statement

    function = next(statement for statement in statements if statement.startswith("CREATE FUNCTION"))
    with pytest.raises(ProfileUserWriteRejected):
        _guard_sql(function.replace("public.native_quota", "public.unapproved_quota", 1), **guard_args)


@pytest.mark.asyncio
@pytest.mark.parametrize("postgres", [False, True])
@pytest.mark.parametrize("verified", [False, True])
async def test_native_reservation_insert_uses_guard_compatible_bound_sql(postgres, verified):
    """Exercise the real repository and placeholder adapter before guarded DB I/O."""
    received = []

    class GuardedConnection:
        async def execute(self, query, *args):
            received.append(
                (
                    _guard_sql(
                        query,
                        backend="postgres" if postgres else "sqlite",
                        connection_identity=self,
                        operation="execute",
                    ),
                    args,
                )
            )

    connection = GuardedConnection()
    store = NativeQuotaReservationStore(_TransactionBoundPool(connection, postgres=postgres))
    owner = NativeQuotaOwner(1, "native:guard-fixture", "guard-fixture-user")
    original = original_quota_json("a" * 32, "original-pool", ("original-pool",)) if verified else None
    reservation = await store.insert(owner, "candidate-one", 7, original_json=original)

    assert (reservation.state, len(received), received[0][1] if postgres else received[0][1][0]) == (
        "active",
        1,
        (1, "guard-fixture-user", "native:guard-fixture", "candidate-one", "global", None, None, None, 7, "active", original),
    )
