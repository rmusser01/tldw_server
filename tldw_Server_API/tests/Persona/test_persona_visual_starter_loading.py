"""Cold bundled catalog reads and validation across independent requests."""

import importlib.util
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from tldw_Server_API.app.core.Persona import (
    visual_generation_recipes,
    visual_starter_catalog,
    visual_starter_fixtures,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def cold_catalog(monkeypatch):
    """Load isolated copies without changing previously imported fixtures or caches."""
    reads = Counter()
    read_bytes = Path.read_bytes

    def count_reads(path):
        if "starter_packs" in path.parts and path.suffix == ".png":
            reads[path] += 1
        return read_bytes(path)

    def fresh(module):
        spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
        instance = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, instance)
        spec.loader.exec_module(instance)
        return instance

    monkeypatch.setattr(Path, "read_bytes", count_reads)
    fixtures = fresh(visual_starter_fixtures)
    catalog = fresh(visual_starter_catalog)
    return fixtures, catalog, reads


def test_import_and_lookup_only_load_requested_pack(cold_catalog):
    fixtures, catalog, reads = cold_catalog
    service = catalog.PersonaVisualStarterCatalogService(None)
    assert not reads
    with pytest.raises(catalog.PersonaVisualStarterCatalogError, match="not found"):
        service.get_starter_pack("unknown")
    assert not reads
    starter_id = "migu-marker-basic"
    preview = service.get_starter_asset_content(starter_id, "preview")
    other = catalog.PersonaVisualStarterCatalogService(None)
    assert other.get_starter_asset_content(starter_id, "neutral-anchor") == preview
    assert fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS[5].assets[0].content == preview[0]
    assert other.get_starter_pack(starter_id)["asset_count"] == 13
    assert len(reads) == 12
    assert all(path.parent.parent.name == starter_id and n == 1 for path, n in reads.items())


def test_default_validation_shared_but_response_and_custom_sources_are_isolated(cold_catalog, monkeypatch):
    fixtures, catalog, reads = cold_catalog
    service = catalog.PersonaVisualStarterCatalogService
    manifests = []
    recipes = []
    validate = catalog.validate_visual_manifest
    validate_recipe = service._starter_production_recipe

    def record_manifest(manifest, *args, **kwargs):
        manifests.append(manifest)
        return validate(manifest, *args, **kwargs)

    def record_recipe(recipe, *, starter_id):
        recipes.append(starter_id)
        return validate_recipe(recipe, starter_id=starter_id)

    monkeypatch.setattr(catalog, "validate_visual_manifest", record_manifest)
    monkeypatch.setattr(service, "_starter_production_recipe", staticmethod(record_recipe))
    first = service(None).list_starter_packs()
    first[0]["states_offered"].clear()
    first[0]["production_recipe"]["animation_outputs"].clear()
    second = service(None).list_starter_packs()
    assert second[0]["states_offered"]
    assert second[0]["production_recipe"]["animation_outputs"]
    assert len(manifests) == len(fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS)
    assert recipes == list(fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS)
    assert reads and max(reads.values()) == 1

    custom = replace(fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS[0], renderer_type="unknown")
    with pytest.raises(catalog.PersonaVisualStarterCatalogError):
        service(None, starter_packs=(custom,)).list_starter_packs()


def test_default_slice_and_concurrent_lookup_share_only_the_selected_pack(cold_catalog):
    from concurrent.futures import ThreadPoolExecutor

    fixtures, catalog, reads = cold_catalog
    packs = fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS
    assert len(packs) == len(fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS)
    assert not reads
    starter_id = fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS[-1]

    def fetch_atlas(_):
        return catalog.PersonaVisualStarterCatalogService(None).get_starter_asset_content(starter_id, "atlas")

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fetch_atlas, range(8)))
    assert all(data == packs[-1].assets[0].content for data, _ in results)
    assert packs[-1:] == (packs[-1],)
    assert list(reads.values()) == [1]


def test_cold_recipe_lookup_reads_only_requested_starter_and_custom_valid_fixture_stays_isolated(
    cold_catalog, monkeypatch
):
    fixtures, catalog, reads = cold_catalog

    spec = importlib.util.spec_from_file_location(
        visual_generation_recipes.__name__,
        visual_generation_recipes.__file__,
    )
    recipes_mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, recipes_mod)
    spec.loader.exec_module(recipes_mod)

    # Cold lookup of a non-first starter pack via _starter_by_id loads ONLY that pack (proves O(1) lookup, not linear scan).
    last_id = fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_IDS[-1]
    last_starter = recipes_mod._starter_by_id(
        last_id,
        starter_packs=fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS,
    )
    assert last_starter.id == last_id
    assert reads
    assert all(path.parent.parent.name == last_id and count == 1 for path, count in reads.items())

    # Legacy alias resolves to default starter pack and loads only default pack's files next.
    starter = recipes_mod._starter_by_id(
        fixtures.LEGACY_PERSONA_VISUAL_STARTER_PACK_ID,
        starter_packs=fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS,
    )
    assert starter.id == fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACK_ID
    assert {path.parent.parent.name for path in reads} == {last_id, starter.id}

    # Valid custom fixture with a different title does not pollute default catalog cache and vice versa.
    base_pack = fixtures.DEFAULT_PERSONA_VISUAL_STARTER_PACKS[0]
    custom_valid = replace(base_pack, title="Custom Isolated Starter")
    custom_service = catalog.PersonaVisualStarterCatalogService(None, starter_packs=(custom_valid,))
    default_service = catalog.PersonaVisualStarterCatalogService(None)

    custom_list = custom_service.list_starter_packs()
    default_list = default_service.list_starter_packs()
    assert len(custom_list) == 1
    assert custom_list[0]["title"] == "Custom Isolated Starter"
    assert next(p for p in default_list if p["id"] == base_pack.id)["title"] == base_pack.title
    # Re-reading custom still reflects custom title (not overwritten by default cache).
    assert custom_service.get_starter_pack(base_pack.id)["title"] == "Custom Isolated Starter"
