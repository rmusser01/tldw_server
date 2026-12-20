"""Contract between the reviewed RPG card preview and the file artifact adapter."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.File_Artifacts.adapters import image_adapter


@pytest.mark.unit
@pytest.mark.parametrize("scene", ["Castle", "Castle at dawn"])
def test_card_preview_is_already_canonical(scene: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The adapter must not add directions to short scenes or change reviewed spacing."""
    registry = SimpleNamespace(resolve_backend=lambda name: name)
    monkeypatch.setattr(image_adapter, "get_registry", lambda: registry)
    prompt = (
        "Paint a storybook illustration of this adventure moment with "
        "natural lighting, a clear composition and no lettering. " + scene
    )
    payload = image_adapter.ImageAdapter().normalize({"backend": "ink", "prompt": prompt})
    assert payload["prompt"] == prompt
