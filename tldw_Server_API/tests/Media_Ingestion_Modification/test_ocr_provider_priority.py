"""Check selection from the same configuration snapshot used by the OCR registry."""

from configparser import ConfigParser

import pytest

from tldw_Server_API.app.core import config
from tldw_Server_API.app.core.Ingestion_Media_Processing.OCR import registry

pytestmark = pytest.mark.unit


@pytest.fixture
def providers(monkeypatch):
    def install(*names, unavailable=()):
        def provider(key):
            class Backend:
                name = key

                @classmethod
                def available(cls):
                    return cls.name not in unavailable

            return Backend

        monkeypatch.setattr(registry, "_BACKENDS", {name: provider(name) for name in names})

    monkeypatch.setattr(registry, "_loaded_cfg", {})
    return install


@pytest.mark.parametrize("mode", [None, "auto", "auto_high_quality"])
def test_dolphin_requires_operator_selection(mode, providers, monkeypatch):
    providers("dolphin")
    assert registry.get_backend(mode) is None
    assert registry.get_backend("dolphin").name == "dolphin"
    discovery = registry.list_backends()["dolphin"]
    assert discovery["available"] and discovery["opt_in_only"]
    assert not discovery["auto_eligible"] and not discovery["auto_high_quality_eligible"]

    monkeypatch.setattr(registry, "_loaded_cfg", {"OCR": {"backend_priority": ["dolphin"]}})
    assert registry.get_backend(mode).name == "dolphin"
    assert registry.list_backends()["dolphin"]["auto_eligible"]
    assert registry.list_backends()["dolphin"]["auto_high_quality_eligible"]


@pytest.mark.parametrize(
    "value",
    [
        "dots, tesseract",
        '["dots", "tesseract"]',
        '["unknown", "points", "dots", "tesseract"]',
    ],
)
def test_real_ini_priority_wins_over_registration_order(value, providers, monkeypatch):
    providers("tesseract", "points", "dots", unavailable={"points"})
    parser = ConfigParser()
    parser.read_string(f"[OCR]\nbackend_priority = {value}\n")
    monkeypatch.setattr(config, "load_comprehensive_config", lambda: parser)
    snapshot = config.load_and_log_configs(environment={})
    assert snapshot["OCR"]["backend_priority"] == value
    monkeypatch.setattr(registry, "_loaded_cfg", snapshot)
    for mode in (None, "auto", "auto_high_quality"):
        assert registry.get_backend(mode).name == "dots"
    assert registry.get_backend("tesseract").name == "tesseract"


@pytest.mark.parametrize(
    "priority",
    [
        None,
        "",
        "[]",
        '["dolphin", 2]',
        "[oops,dolphin,",
        ["dolphin", None],
        "unknown",
    ],
)
def test_invalid_priority_preserves_opt_in(priority, providers, monkeypatch):
    providers("dolphin", "tesseract")
    monkeypatch.setattr(registry, "_loaded_cfg", {"OCR": {"backend_priority": priority}})
    assert registry.get_backend("auto_high_quality").name == "tesseract"
    assert registry.get_backend("auto").name == "tesseract"


def test_configured_order_does_not_override_runtime_opt_in(providers, monkeypatch):
    providers("llamacpp", "chatllm", "dolphin", "dots")
    for provider in ("LLAMACPP", "CHATLLM"):
        for mode in ("AUTO", "AUTO_HIGH_QUALITY"):
            monkeypatch.delenv(f"{provider}_OCR_{mode}_ELIGIBLE", raising=False)
    monkeypatch.setattr(
        registry, "_loaded_cfg", {"OCR": {"backend_priority": '["llamacpp", "chatllm", "dolphin", "dots"]'}}
    )
    assert registry.get_backend("auto").name == "dolphin"
    assert registry.get_backend("auto_high_quality").name == "dolphin"
    monkeypatch.setenv("CHATLLM_OCR_AUTO_ELIGIBLE", "true")
    assert registry.get_backend("auto").name == "chatllm"
    assert registry.get_backend("auto_high_quality").name == "dolphin"
