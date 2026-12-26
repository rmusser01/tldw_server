"""Check discovery through the server's generator against FastAPI's native output."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_ident

import pytest
from fastapi import FastAPI
from fastapi._compat import v2
from fastapi.openapi import utils
from pydantic import BaseModel, Field, computed_field

pytestmark = pytest.mark.unit


class Branch(BaseModel):
    """A recursive model with different input and output schemas."""

    name: str = Field(alias="label")
    children: list["Branch"] = Field(default_factory=list)

    @computed_field
    @property
    def child_count(self) -> int:
        return len(self.children)


class Tree(BaseModel):
    root: Branch


@pytest.fixture
def options():
    app = FastAPI()

    @app.post("/trees", response_model=Tree)
    def post_tree(tree: Tree) -> Tree:
        return tree

    return {"title": "Example", "version": "1", "routes": app.routes}


@pytest.mark.parametrize("separate", [True, False])
def test_one_discovery_per_model_per_build(options, monkeypatch, separate):
    """Validation and serialization must still produce the normal complete schema."""
    from tldw_Server_API.app.main import get_openapi

    options["separate_input_output_schemas"] = separate
    expected = utils.get_openapi(**options)
    discover = v2.get_model_fields
    calls = Counter()

    def observed(model):
        calls[model] += 1
        return discover(model)

    monkeypatch.setattr(v2, "get_model_fields", observed)
    for attempt in (1, 2):
        assert get_openapi(**options) == expected  # nosec B101 -- Compare the entire OpenAPI document.
        assert calls == {Tree: attempt, Branch: attempt}  # nosec B101 -- Exactly one lookup per build.


def test_failed_discovery_starts_fresh(options, monkeypatch):
    """A failure on a nested type must leave no parent fields cached."""
    from tldw_Server_API.app.main import get_openapi

    expected = utils.get_openapi(**options)
    discover = v2.get_model_fields
    calls = Counter()

    def fail_once(model):
        calls[model] += 1
        if model is Branch and calls[model] == 1:
            raise ValueError("nested discovery failed")
        return discover(model)

    monkeypatch.setattr(v2, "get_model_fields", fail_once)
    with pytest.raises(ValueError, match="nested discovery failed"):
        get_openapi(**options)
    assert get_openapi(**options) == expected  # nosec B101 -- The next build must succeed.
    assert calls == {Tree: 2, Branch: 2}  # nosec B101 -- Neither model leaked from the failed build.


def test_concurrent_builds_do_not_patch_fastapi(options, monkeypatch):
    """Two simultaneous documents sharing model classes have independent caches."""
    from tldw_Server_API.app.main import get_openapi

    expected = utils.get_openapi(**options)
    discover = v2.get_model_fields
    traversal = utils.get_flat_models_from_fields
    definitions = utils.get_definitions
    entered = Barrier(2, timeout=5)
    calls = []

    def observed(model):
        calls.append((get_ident(), model))
        if model is Branch:
            entered.wait()
            assert v2.get_model_fields is observed  # nosec B101 -- No global cache hook during discovery.
            assert utils.get_flat_models_from_fields is traversal  # nosec B101 -- Shared traversal stays native.
            assert utils.get_definitions is definitions  # nosec B101 -- Other applications stay isolated.
        return discover(model)

    monkeypatch.setattr(v2, "get_model_fields", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        builds = [pool.submit(get_openapi, **options) for _ in range(2)]
        for build in builds:
            assert build.result() == expected  # nosec B101 -- Both documents must be complete.
    assert len(set(calls)) == len(calls) == 4  # nosec B101 -- One call per model and thread.


def test_custom_definition_hook_keeps_native_generation(options, monkeypatch):
    """A different traversal implementation stays in control of the whole build."""
    from tldw_Server_API.app.main import get_openapi

    expected = utils.get_openapi(**options)
    original = utils.get_definitions
    calls = []

    def custom_definitions(**kwargs):
        calls.append(kwargs["fields"])
        return original(**kwargs)

    monkeypatch.setattr(utils, "get_definitions", custom_definitions)
    assert get_openapi(**options) == expected  # nosec B101 -- Preserve custom FastAPI hooks.
    assert len(calls) == 1  # nosec B101 -- The wrapper must not bypass the hook.
