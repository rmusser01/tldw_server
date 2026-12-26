"""Best-effort local tag replacement after an independently committed note save."""

import sqlite3

from loguru import logger

from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as BackendDatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import (
    CharactersRAGDB,
    CharactersRAGDBError,
    InputError,
    KeywordPublicationCommittedCleanupError,
)


def sync_saved_note_keywords(db: CharactersRAGDB, note_id: str, texts: list[str]) -> list[str]:
    """Return failed labels; never prune the prior set on incomplete resolution."""
    failed = []
    try:
        with db._keyword_publication() as conn:
            sets = db.keyword_store.resolve_desired_keyword_sets(conn, ([text] for text in texts))
            current = {row["id"] for row in db.note_store.get_keywords_for_note(note_id)}
            desired = set()
            for text, rows in zip(texts, sets, strict=True):
                (row,) = rows
                key = row["id"]
                desired.add(key)
                if key not in current:
                    try:
                        if not db.note_store.link_note_to_keyword(note_id=note_id, keyword_id=key):
                            failed.append(text)
                            continue
                    except InputError:
                        failed.append(text)
                        continue
                    current.add(key)
            if not failed:
                for key in sorted(current - desired):
                    if not db.note_store.unlink_note_from_keyword(note_id=note_id, keyword_id=key):
                        raise CharactersRAGDBError("Note keyword removal failed")
    except KeywordPublicationCommittedCleanupError:
        logger.warning("Note keywords committed but checkout cleanup failed")
    except (CharactersRAGDBError, InputError, sqlite3.Error, BackendDatabaseError) as exc:
        logger.warning("Saved note keyword reconciliation failed: {}", type(exc).__name__)
        return texts or ["Keyword removal"]
    return failed
