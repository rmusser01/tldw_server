"""Dependency and import-order contracts for the search provider split."""

import subprocess
import sys

import pytest

from tldw_Server_API.tests.Web_Scraping.test_phase5_architecture import PACKAGE, PREFIX, ROOT, _cycles, _imports

pytestmark = pytest.mark.unit

FACADE = f"{PREFIX}.WebSearch_APIs"
SEARCH = f"{PREFIX}.search"
PROVIDERS = f"{PREFIX}.search_providers"
LEGACY = "tldw_Server_API.app.core.WebSearch"


def _in_package(module: str, package: str) -> bool:
    return module == package or module.startswith(f"{package}.")


def test_phase6_search_import_direction():
    graph = {}
    violations = []
    for directory, forbidden in (
        ("search_providers", (SEARCH, FACADE)),
        ("search", (FACADE, LEGACY)),
    ):
        for path in sorted((PACKAGE / directory).rglob("*.py")):
            is_package = path.name == "__init__.py"
            parts = path.relative_to(PACKAGE).with_suffix("").parts
            module = ".".join((PREFIX, *(parts[:-1] if is_package else parts)))
            targets = _imports(path.read_text(encoding="utf-8"), module, package=is_package)
            graph[module] = targets
            violations.extend(
                (module, target) for target in targets if any(_in_package(target, item) for item in forbidden)
            )

    assert {SEARCH, f"{SEARCH}.dispatch", f"{SEARCH}.workflow", f"{PROVIDERS}.kagi"} <= graph.keys()
    assert sorted(violations) == []
    assert _cycles(graph) == []


@pytest.mark.parametrize("facade_first", [True, False], ids=["facade-first", "canonical-first"])
def test_phase6_import_orders(facade_first):
    script = f"""
import sys
from importlib import import_module

network_events = []

def deny_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.sendto'):
        network_events.append(event)
        raise AssertionError(event)

sys.addaudithook(deny_network)

if {facade_first!r}:
    facade = import_module({FACADE!r})
kagi = import_module({f"{PROVIDERS}.kagi"!r})
dispatch = import_module({f"{SEARCH}.dispatch"!r})
workflow = import_module({f"{SEARCH}.workflow"!r})
if not {facade_first!r}:
    assert {FACADE!r} not in sys.modules
    facade = import_module({FACADE!r})
support = import_module({f"{PREFIX}.search_support"!r})

assert facade.search_web_kagi is dispatch.search_web_kagi is kagi.search_web_kagi
assert facade.perform_websearch is workflow.perform_websearch is dispatch.perform_websearch
assert facade.process_web_search_results is workflow.process_web_search_results is dispatch.process_web_search_results
assert facade.aggregate_results is workflow.aggregate_results
assert all(owner.get_loaded_config is support.get_loaded_config for owner in (facade, kagi, dispatch, workflow))
assert support.get_loaded_config.cache_parameters()['maxsize'] == 1
assert support.get_loaded_config.cache_info().misses == 0
assert network_events == []
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
