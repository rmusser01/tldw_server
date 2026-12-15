"""Coordinate delivery of one digest to one configured destination."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase


@dataclass
class DestinationAttempt:
    """The records to send and the records acknowledged by this destination."""

    pending: set[int]
    delivered: set[int]
    accepted: bool = False


@contextmanager
def claim_destination(
    db: MediaDatabase,
    *,
    source: Literal["review", "alert"],
    owner: str,
    ids: list[int],
    channel: str,
    address: str,
) -> Iterator[DestinationAttempt]:
    """Keep database transactions outside the sender call and persist each outcome."""
    key = hashlib.sha256(f"{channel}\0{address}".encode()).hexdigest()
    token = uuid4().hex
    reserved, delivered = db.update_claims_delivery_receipts(
        source=source,
        user_id=owner,
        ids=ids,
        destination=key,
        token=token,
        accepted=None,
    )
    attempt = DestinationAttempt(reserved, delivered)
    try:
        yield attempt
    finally:
        if reserved:
            _, acknowledged = db.update_claims_delivery_receipts(
                source=source,
                user_id=owner,
                ids=sorted(reserved),
                destination=key,
                token=token,
                accepted=attempt.accepted,
            )
            delivered.update(acknowledged)
