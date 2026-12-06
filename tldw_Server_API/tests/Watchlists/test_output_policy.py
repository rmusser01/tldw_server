from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends import factory as factory_mod
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.Watchlists.output_policy import (
    TtsBriefDecision,
    purge_expired_outputs,
    resolve_tts_brief,
)

pytestmark = pytest.mark.unit


def _decide(**overrides) -> TtsBriefDecision:
    args = {
        "enabled": True,
        "max_items": 10,
        "generate_tts": False,
        "generate_tts_explicit": False,
        "item_count": 3,
    }
    args.update(overrides)
    return resolve_tts_brief(**args)


def test_resolve_tts_brief_auto_enables_small_runs() -> None:
    assert _decide() == TtsBriefDecision(True, True, 10)


def test_resolve_tts_brief_respects_the_threshold() -> None:
    assert _decide(item_count=11) == TtsBriefDecision(False, False, 10)


def test_resolve_tts_brief_explicit_choice_wins() -> None:
    assert _decide(generate_tts_explicit=True, generate_tts=False) == TtsBriefDecision(False, False, 10)
    assert _decide(generate_tts_explicit=True, generate_tts=True) == TtsBriefDecision(True, False, 10)


def test_resolve_tts_brief_negative_max_disables_auto() -> None:
    decision = _decide(max_items=-1)
    assert decision.max_items == 0
    assert decision.auto is False


def test_resolve_tts_brief_disabled_keeps_the_request_value() -> None:
    assert _decide(enabled=False, generate_tts=True) == TtsBriefDecision(True, False, 10)


@pytest.fixture
def collections_db(tmp_path: Path):
    base_dir = tmp_path / "user_dbs"
    base_dir.mkdir()
    prev = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    factory_mod.close_all_backends()
    try:
        yield CollectionsDatabase.for_user(user_id=9013)
    finally:
        factory_mod.close_all_backends()
        if prev is not None:
            settings.USER_DB_BASE_DIR = prev
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def test_purge_expired_outputs_removes_only_expired_rows(collections_db: CollectionsDatabase) -> None:
    now = datetime.now(timezone.utc)

    def make(title: str, retention: datetime):
        return collections_db.create_output_artifact(
            type_="watchlist_report",
            title=title,
            format_="md",
            storage_path=f"{title}.md",
            retention_until=retention.isoformat(),
        )

    expired = make("expired", now - timedelta(days=1))
    kept = make("kept", now + timedelta(days=1))

    assert purge_expired_outputs(collections_db) == 1
    assert collections_db.get_output_artifact(kept.id).id == kept.id
    with pytest.raises(KeyError):
        collections_db.get_output_artifact(expired.id)
