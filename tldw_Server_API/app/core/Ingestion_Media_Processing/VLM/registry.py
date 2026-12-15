from __future__ import annotations

import sys
from importlib.util import find_spec

from .base import VLMBackend

_BACKEND_NONCRITICAL_EXCEPTIONS = (
    AttributeError,
    ImportError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


def _backend_map() -> dict[str, type[VLMBackend]]:
    mapping: dict[str, type[VLMBackend]] = {}
    try:
        from .backends.hf_table_transformer import HFTableTransformerBackend

        mapping[HFTableTransformerBackend.name] = HFTableTransformerBackend
    except ImportError:
        # transformers or PIL may be missing - silently ignore; available() will reflect this
        pass
    try:
        from .backends.docling_vlm import DoclingVLMBackend

        mapping[DoclingVLMBackend.name] = DoclingVLMBackend
    except ImportError:
        # docling may be missing
        pass
    return mapping


def get_backend(name: str | None = None) -> VLMBackend | None:
    """
    Resolve a VLM backend by name, or pick the first available when name=None.
    """
    mapping = _backend_map()
    if name:
        cls = mapping.get(name)
        if cls and cls.available():
            return cls()
        return None

    # Auto-select the first available backend
    for _, cls in mapping.items():
        try:
            if cls.available():
                return cls()
        except _BACKEND_NONCRITICAL_EXCEPTIONS:
            continue
    return None


def list_backends() -> dict[str, dict[str, bool]]:
    """
    Report installed providers. Selection still verifies their runtime imports.
    {
      "hf_table_transformer": {"available": true}
    }
    """
    out: dict[str, dict[str, bool]] = {}
    mapping = _backend_map()
    for k, cls in mapping.items():
        ok = False
        try:
            if cls.provider_modules:
                ok = all(
                    sys.modules[module] is not None if module in sys.modules else find_spec(module) is not None
                    for module in cls.provider_modules
                )
            else:
                ok = bool(cls.available())
        except _BACKEND_NONCRITICAL_EXCEPTIONS:
            ok = False
        out[k] = {"available": ok}
    return out
