"""Read-only SQLite probe for the evaluations CLI benchmark."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path


@contextmanager
def evaluation_probe(path: Path) -> Iterator[Callable[[], None]]:
    """Open the selected database once on the worker that runs each probe."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as connection:
        # A constant expression alone can succeed even on a non-SQLite file.
        connection.execute("PRAGMA schema_version").fetchone()

        def probe() -> None:
            if connection.execute("SELECT 1").fetchone() != (1,):
                raise sqlite3.DatabaseError("Unexpected database probe result")

        yield probe
