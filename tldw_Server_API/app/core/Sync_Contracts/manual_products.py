"""Consent for the negotiated product domains of a reserved personal home."""

from collections.abc import Mapping, Sequence

from .models import M1_SYNC_DOMAINS
from .reading_bookmarks import READING_ONLY_DATASET

PRODUCT_SELECTIONS = "explicit_product_selection_v1"


def selected_for_device(metadata: Mapping, device_id: str, domains: Sequence[str]) -> bool:
    """Check scoped M1 selections on managed homes, preserving earlier home contracts."""
    required = set(domains).intersection(M1_SYNC_DOMAINS)
    if metadata.get(READING_ONLY_DATASET) is True:
        return not required
    if PRODUCT_SELECTIONS not in metadata:
        return True
    receipts = metadata[PRODUCT_SELECTIONS]
    selected = receipts.get(device_id, ()) if isinstance(receipts, dict) else ()
    return isinstance(selected, (tuple, list)) and required.issubset(selected)
