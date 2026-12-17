"""Connection probes using the ChaCha database transaction contract."""

from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB


def probe_chacha_connection(db: CharactersRAGDB) -> None:
    """Probe a connection in the caller's operation scope, raising on failure."""
    connection = db.get_connection()
    if db.backend_type == BackendType.POSTGRESQL:
        with db.transaction() as transaction:
            transaction.execute("SELECT 1")
    else:
        connection.execute("SELECT 1")
    state = getattr(db, "default_character_state", None)
    if state is not None:
        state.verify(db.character_store.active_id_by_name)
