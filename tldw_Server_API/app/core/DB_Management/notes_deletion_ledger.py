"""External, content-free Notes deletion ledger with an independently pinned identity."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
import stat
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path


class LedgerUnavailable(RuntimeError):
    """Pause Notes admission until the operator restores independently trusted evidence."""


class LedgerConflict(RuntimeError):
    """The proposed append conflicts with an existing operation or an unapplied barrier."""


_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:@/-]{0,191}")
_MAC = re.compile(r"[0-9a-f]{64}")
WIRE_PURGE_ID = re.compile(r"notes-purge-v1:[0-9a-f]{64}")
_IDENTITY_SCHEMA = (
    "CREATE TABLE identity (slot INTEGER PRIMARY KEY CHECK(slot=1), "
    "ledger_id TEXT NOT NULL, head_sequence INTEGER NOT NULL, head_mac TEXT NOT NULL)"
)
_ENTRIES_SCHEMA = "CREATE TABLE entries (sequence INTEGER PRIMARY KEY, selection TEXT NOT NULL, decision_tag TEXT NOT NULL, mac TEXT NOT NULL)"


def _identifier(value: object) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class LedgerLocation:
    """All roots are trusted deployment settings, including extra snapshot/backup roots."""

    path: Path
    home_root: Path
    backup_root: Path
    additional_backup_roots: tuple[Path, ...] = ()

    def checked_path(self) -> Path:
        """Require a private local directory outside every declared ordinary backup boundary."""
        roots = (self.home_root, self.backup_root, *self.additional_backup_roots)
        if not self.path.is_absolute() or any(not root.is_absolute() for root in roots):
            raise ValueError("Ledger and backup locations must be absolute")
        if self.path.is_symlink() or self.path.parent.is_symlink():
            raise ValueError("The ledger and its private directory must not be symbolic links")
        path = self.path.resolve()
        if any(path.is_relative_to(root.resolve()) for root in roots):
            raise ValueError("The ledger belongs outside ordinary home and backup storage")
        parent = path.parent.stat()
        if (
            not hasattr(os, "geteuid")
            or not stat.S_ISDIR(parent.st_mode)
            or parent.st_uid != os.geteuid()
            or stat.S_IMODE(parent.st_mode) & 0o077
        ):
            raise LedgerUnavailable("The ledger requires an owner-only POSIX directory")
        return path


@dataclass(frozen=True)
class NotePurgeSelection:
    """An already-authorized immutable operation. Only opaque owner and Note IDs are admitted."""

    owner_id: str
    dataset_id: str
    dataset_generation: str
    purge_id: str
    items: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not all(_identifier(item) for item in (*self.scope, self.purge_id)):
            raise ValueError("Invalid deletion scope or operation identity")
        if not isinstance(self.items, tuple) or not 1 <= len(self.items) <= 100:
            raise ValueError("Expected between one and one hundred Notes identities")
        for pair in self.items:
            if not isinstance(pair, tuple) or len(pair) != 2 or not all(_identifier(value) for value in pair):
                raise ValueError("Each item requires an opaque Note ID and incarnation")
        if len({pair[0] for pair in self.items}) != len(self.items):
            raise ValueError("Duplicate Note identity")
        object.__setattr__(self, "items", tuple(sorted(self.items)))

    @property
    def scope(self) -> tuple[str, str, str]:
        return self.owner_id, self.dataset_id, self.dataset_generation

    def _document(self) -> str:
        return _canonical([*self.scope, self.purge_id, self.items])

    @classmethod
    def _parse(cls, document: str) -> NotePurgeSelection:
        owner, dataset, generation, purge, items = json.loads(document)
        selection = cls(owner, dataset, generation, purge, tuple(tuple(pair) for pair in items))
        if selection._document() != document:
            raise ValueError("Noncanonical deletion record")
        return selection


@dataclass(frozen=True)
class LedgerStamp:
    """A verified prefix to commit alongside the home projection it covers."""

    ledger_id: str
    sequence: int
    mac: str


@dataclass(frozen=True)
class LedgerRecoveryPage:
    """Advance only through entries actually installed, even if head is newer."""

    head: LedgerStamp
    entries: tuple[tuple[LedgerStamp, NotePurgeSelection], ...]
    scope_has_barrier: bool = False
    scope_identity_digest: str | None = None
    scope_has_unqualified: bool = False


def identity_digest_row(sequence: int, generation: str, purge_id: str, note_id: str, incarnation: str) -> bytes:
    """Pin every row of the content-free serving projection, ordered by sequence and note."""
    return (_canonical([sequence, generation, purge_id, note_id, incarnation]) + "\n").encode()


@dataclass(frozen=True)
class NotesDeletionLedger:
    """Open an externally provisioned identity. Reading/append never creates a database."""

    location: LedgerLocation
    authority_id: str
    ledger_id: str
    key: bytes = field(repr=False)

    def __post_init__(self) -> None:
        if not _identifier(self.authority_id) or not _identifier(self.ledger_id):
            raise ValueError("Invalid authority or ledger identity")
        if not isinstance(self.key, bytes) or len(self.key) < 32:
            raise ValueError("Provision an independent MAC key of at least 32 bytes")

    def _mac(self, fields: list) -> str:
        return hmac.digest(self.key, _canonical(fields).encode("ascii"), "sha256").hex()

    def _genesis(self, path: Path) -> LedgerStamp:
        binding = ["tldw-notes-deletion-ledger/v1", self.authority_id, self.ledger_id, str(path)]
        return LedgerStamp(self.ledger_id, 0, self._mac(binding))

    def _next(self, previous: LedgerStamp, document: str, decision_tag: str) -> LedgerStamp:
        sequence = previous.sequence + 1
        return LedgerStamp(self.ledger_id, sequence, self._mac([previous.mac, sequence, document, decision_tag]))

    @classmethod
    def provision(
        cls, location: LedgerLocation, *, authority_id: str, key: bytes
    ) -> tuple[NotesDeletionLedger, LedgerStamp]:
        """First enrollment only. A new random ID must be pinned independently by the operator."""
        ledger = cls(location, authority_id, str(uuid.uuid4()), key)
        try:
            path = location.checked_path()
            genesis = ledger._genesis(path)
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            with ledger._transaction(write=True) as (conn, _):
                conn.execute(_IDENTITY_SCHEMA)
                conn.execute(_ENTRIES_SCHEMA)
                conn.execute("INSERT INTO identity VALUES (1, ?, 0, ?)", (ledger.ledger_id, genesis.mac))
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        except OSError as error:
            raise LedgerUnavailable("Ledger provisioning requires a new file in its private directory") from error
        return ledger, genesis

    @contextmanager
    def _transaction(self, *, write: bool) -> Iterator[tuple[sqlite3.Connection, Path]]:
        try:
            try:
                path = self.location.checked_path()
            except ValueError as error:
                raise LedgerUnavailable("Invalid configured external ledger location") from error
            state = path.lstat()
            if (
                not stat.S_ISREG(state.st_mode)
                or state.st_nlink != 1
                or state.st_uid != os.geteuid()
                or stat.S_IMODE(state.st_mode) & 0o077
            ):
                raise LedgerUnavailable("Ledger file is not private to its configured owner")
            # mode=rw is intentional: recovering a hot rollback journal may require a write.
            with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=10)) as conn:
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 128 * 1024)
                conn.execute("PRAGMA trusted_schema=OFF")
                if conn.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                    raise LedgerUnavailable("Ledger requires local rollback-journal storage")
                conn.execute("PRAGMA synchronous=FULL")
                conn.execute("PRAGMA fullfsync=ON")
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                with conn:
                    yield conn, path
                if not os.path.samestat(state, path.lstat()):
                    raise LedgerUnavailable("External ledger file was replaced during access")
        except (OSError, sqlite3.Error) as error:
            raise LedgerUnavailable("Deletion ledger unavailable; operator recovery required") from error

    def _history(
        self,
        conn: sqlite3.Connection,
        home: LedgerStamp,
        genesis: LedgerStamp,
    ) -> Iterator[tuple[LedgerStamp, NotePurgeSelection, str]]:
        """Only publish a result after this iterator validates the complete snapshot."""
        if (
            not isinstance(home, LedgerStamp)
            or home.ledger_id != self.ledger_id
            or type(home.sequence) is not int
            or home.sequence < 0
            or not isinstance(home.mac, str)
            or not _MAC.fullmatch(home.mac)
        ):
            raise LedgerUnavailable("Home deletion stamp is absent or invalid")
        schema = conn.execute("SELECT name, sql FROM sqlite_schema ORDER BY name LIMIT 3").fetchall()
        if schema != [("entries", _ENTRIES_SCHEMA), ("identity", _IDENTITY_SCHEMA)]:
            raise LedgerUnavailable("External ledger schema is missing or unrecognized")
        state = conn.execute("SELECT ledger_id, head_sequence, head_mac FROM identity WHERE slot=1 LIMIT 2").fetchall()
        if len(state) != 1 or state[0][0] != self.ledger_id:
            raise LedgerUnavailable("External ledger does not match its pinned identity")
        previous = genesis
        found = home == genesis
        for sequence, document, decision_tag, mac in conn.execute(
            "SELECT sequence, selection, decision_tag, mac FROM entries ORDER BY sequence"
        ):
            if not isinstance(document, str) or not all(
                isinstance(v, str) and _MAC.fullmatch(v) for v in (decision_tag, mac)
            ):
                raise LedgerUnavailable("Invalid deletion ledger record")
            current = self._next(previous, document, decision_tag)
            if sequence != current.sequence or not hmac.compare_digest(mac, current.mac):
                raise LedgerUnavailable("Invalid deletion ledger chain")
            try:
                selection = NotePurgeSelection._parse(document)
            except (TypeError, ValueError, RecursionError) as error:
                raise LedgerUnavailable("Invalid deletion record format") from error
            if current == home:
                found = True
            yield current, selection, decision_tag
            previous = current
        if not found or state[0] != (self.ledger_id, previous.sequence, previous.mac):
            raise LedgerUnavailable("External ledger cannot prove the home prefix and its own head")

    def recover(
        self, home: LedgerStamp, *, limit: int = 100, scope: tuple[str, str] | None = None
    ) -> LedgerRecoveryPage:
        """Verify history before returning a bounded page of barriers newer than the home stamp."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Recovery page limit must be 1 through 100")
        with self._transaction(write=False) as (conn, path):
            head = self._genesis(path)
            entries: list[tuple[LedgerStamp, NotePurgeSelection]] = []
            scope_has_barrier = False
            scope_has_unqualified = False
            identities = hashlib.sha256()
            for stamp, selection, _ in self._history(conn, home, head):
                if scope == (selection.owner_id, selection.dataset_id):
                    scope_has_barrier = True
                    scope_has_unqualified |= not selection.purge_id.startswith("notes-purge-v1:")
                    for note_id, incarnation in selection.items:
                        identities.update(identity_digest_row(
                            stamp.sequence, selection.dataset_generation, selection.purge_id, note_id, incarnation
                        ))
                if stamp.sequence > home.sequence and len(entries) < limit:
                    entries.append((stamp, selection))
                head = stamp
            return LedgerRecoveryPage(head, tuple(entries), scope_has_barrier,
                                      identities.hexdigest() if scope_has_barrier else None, scope_has_unqualified)

    def accepted_decision(
        self, home: LedgerStamp, scope: tuple[str, str, str], purge_id: str, *, consent_id: str | None = None,
    ) -> tuple[LedgerStamp, NotePurgeSelection] | None:
        """Verify the complete chain before releasing a scoped receipt, including after a home rollback."""
        tag = self._mac(["confirmed-plan/v1", self.authority_id, self.ledger_id, consent_id]) if consent_id else None
        found = None
        mismatch = False
        with self._transaction(write=False) as (conn, path):
            for stamp, selected, recorded in self._history(conn, home, self._genesis(path)):
                if selected.scope == scope and selected.purge_id == purge_id:
                    found = stamp, selected
                    mismatch = tag is not None and not hmac.compare_digest(tag, recorded)
        if mismatch:
            raise LedgerConflict("The accepted decision belongs to another confirmation")
        return found

    def barrier_page(
        self, home: LedgerStamp, scope: tuple[str, str, str], after: int, through: int | None, limit: int,
        receipts: Iterator[tuple[int, str]],
    ) -> tuple[list[tuple[LedgerStamp, NotePurgeSelection]], int, bool, int]:
        """Read bounded owner-visible decisions at a validated high-water mark, with no content history."""
        if type(after) is not int or after < 0 or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid barrier range")
        if through is not None and (type(through) is not int or after > through):
            raise ValueError("Invalid barrier upper bound")
        entries: list[tuple[LedgerStamp, NotePurgeSelection]] = []
        high = 0
        acknowledged = 0
        next_receipt = next(receipts, None)
        known_after = after == 0
        known_through = through is None or through == 0
        with self._transaction(write=False) as (conn, path):
            for stamp, selection, _ in self._history(conn, home, self._genesis(path)):
                if selection.scope != scope:
                    continue
                if not WIRE_PURGE_ID.fullmatch(selection.purge_id):
                    raise LedgerUnavailable("An unqualified Notes decision prevents replica admission")
                high = stamp.sequence
                if (through is None or high <= through) and next_receipt is not None:
                    if next_receipt == (high, selection.purge_id):
                        acknowledged = high
                        next_receipt = next(receipts, None)
                    else:
                        next_receipt = None
                known_after |= high == after
                known_through |= high == through
                if high > after and (through is None or high <= through) and len(entries) <= limit:
                    entries.append((stamp, selection))
        if not known_after or not known_through:
            raise ValueError("Unknown barrier frontier")
        return entries[:limit], high if through is None else through, len(entries) > limit, acknowledged

    def append(self, home: LedgerStamp, consent_id: str, selection: NotePurgeSelection) -> LedgerStamp:
        """Atomically record a prepared decision under its stable purge ID and return its receipt."""
        if not _identifier(consent_id):
            raise ValueError("Expected an opaque identifier for the exact confirmed plan")
        decision_tag = self._mac(["confirmed-plan/v1", self.authority_id, self.ledger_id, consent_id])
        if type(selection) is not NotePurgeSelection:
            raise ValueError("Expected a closed, content-free deletion selection")
        with self._transaction(write=True) as (conn, path):
            head = self._genesis(path)
            receipt = None
            conflict = False
            note_ids = {note_id for note_id, _ in selection.items}
            for stamp, prior, prior_decision in self._history(conn, home, head):
                head = stamp
                if prior.purge_id == selection.purge_id:
                    if prior == selection and hmac.compare_digest(prior_decision, decision_tag):
                        receipt = stamp
                    else:
                        conflict = True
                elif prior.scope == selection.scope and any(note_id in note_ids for note_id, _ in prior.items):
                    conflict = True
            if conflict:
                raise LedgerConflict("Operation or Note identity already reserved")
            if receipt:
                return receipt
            if head != home:
                raise LedgerConflict("Install existing deletion barriers before appending")
            document = selection._document()
            stamp = self._next(head, document, decision_tag)
            conn.execute("INSERT INTO entries VALUES (?, ?, ?, ?)", (stamp.sequence, document, decision_tag, stamp.mac))
            conn.execute("UPDATE identity SET head_sequence=?, head_mac=? WHERE slot=1", (stamp.sequence, stamp.mac))
            return stamp
