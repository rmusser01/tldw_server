"""The async reader dependencies must not open stores on the event loop."""

import threading

import pytest

from tldw_Server_API.app.api.v1.API_Deps import Collections_DB_Deps, Watchlists_DB_Deps
from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import User


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("watchlists", [True, False])
async def test_reader_store_setup_off_event_loop(monkeypatch: pytest.MonkeyPatch, watchlists: bool) -> None:
    """Check both the authenticated user binding and every blocking initialization step."""
    loop_thread = threading.get_ident()
    calls: list[tuple[str, int, int]] = []

    class Database:
        """Observe which thread executes synchronous database work."""

        @staticmethod
        def for_user(user_id: int) -> "Database":
            calls.append(("open", user_id, threading.get_ident()))
            return Database()

        def ensure_schema_once(self) -> None:
            calls.append(("schema", calls[0][1], threading.get_ident()))

    if watchlists:
        monkeypatch.setattr(Watchlists_DB_Deps, "WatchlistsDatabase", Database)
        load = Watchlists_DB_Deps.get_watchlists_db_for_user
    else:
        monkeypatch.setattr(Collections_DB_Deps, "CollectionsDatabase", Database)
        load = Collections_DB_Deps.get_collections_db_for_user
    assert isinstance(await load(current_user=User(id=24, username="reader")), Database)
    assert [name for name, _, _ in calls] == (["open", "schema"] if watchlists else ["open"])
    assert all(owner == 24 and thread != loop_thread for _, owner, thread in calls)
