"""Measure immutable concatenation work without timing a provider or codec."""

from types import NotImplementedType


class EncodedFrame(bytes):
    """Count bytes recopied by adding this frame to an immutable prefix."""

    recopied_bytes: int = 0

    def __radd__(self, prefix: object) -> NotImplementedType:
        if isinstance(prefix, bytes):
            self.recopied_bytes += len(prefix)
        # Let the original bytes or bytearray operation produce its normal result.
        return NotImplemented
