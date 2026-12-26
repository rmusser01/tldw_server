"""Content alerts on a PostgreSQL store shared by several accounts."""

import pytest

from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import WatchlistsDatabase
from tldw_Server_API.app.core.Watchlists.content_alerts import evaluate_content_alert_rules_for_item
from tldw_Server_API.tests.Watchlists.test_watchlist_content_alerts_pipeline import _FailingNotifier, _seed_item


@pytest.mark.integration
def test_shared_postgres_retains_owner_only_alerts(pg_database_config):
    """Only the owning account can produce and read the recorded alert."""
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        first = WatchlistsDatabase(user_id=123, backend=backend)
        second = WatchlistsDatabase(user_id=456, backend=backend)
        watchlist, _, _, _, item = _seed_item(first)
        other, _, _, _, foreign = _seed_item(second, watchlist_name="Other")
        first.create_content_alert_rule(
            watchlist_id=watchlist.id,
            name="Match",
            rule_kind="descriptor",
            match_mode="contains",
            pattern="active exploitation",
            severity="critical",
        )
        assert not evaluate_content_alert_rules_for_item(
            first, watchlist_id=watchlist.id, item=foreign, notifier=_FailingNotifier()
        )
        alerts = evaluate_content_alert_rules_for_item(
            first, watchlist_id=watchlist.id, item=item, notifier=_FailingNotifier()
        )
        assert len(alerts) == 1
        with pytest.raises(KeyError):
            second.get_content_alert(alerts[0].id)
        assert second.list_content_alerts(other.id, limit=10, offset=0)[1] == 0
    finally:
        backend.get_pool().close_all()
