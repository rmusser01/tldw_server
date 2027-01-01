"""Consent for the negotiated product domains of a reserved personal home."""

from collections.abc import Mapping, Sequence

from .models import M1_SYNC_DOMAINS
from .reading_bookmarks import READING_ONLY_DATASET

CHAT_FILES = "chat_message_attachments_v2"
PRODUCT_SELECTIONS = "explicit_product_selection_v1"
_SCOPED_DOMAINS = frozenset((*M1_SYNC_DOMAINS, CHAT_FILES))


def selected_for_device(metadata: Mapping, device_id: str, domains: Sequence[str]) -> bool:
    """Check scoped M1 selections on managed homes, preserving earlier home contracts."""
    required = _SCOPED_DOMAINS.intersection(domains)
    if metadata.get(READING_ONLY_DATASET) is True:
        return not required
    if PRODUCT_SELECTIONS not in metadata:
        return True
    receipts = metadata[PRODUCT_SELECTIONS]
    selected = receipts.get(device_id, ()) if isinstance(receipts, dict) else ()
    return isinstance(selected, (tuple, list)) and required.issubset(selected)
