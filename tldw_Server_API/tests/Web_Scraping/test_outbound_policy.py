import importlib
import os
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def test_web_outbound_policy_mode_reads_config_when_env_unset(monkeypatch):
    with monkeypatch.context() as monkeypatch:
        monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)

        config_mod = importlib.import_module("tldw_Server_API.app.core.config")

        class _ConfigStub:
            def get(self, section, option, fallback=None):
                if section == "Web-Scraper" and option == "web_outbound_policy_mode":
                    return "strict"
                return fallback

        monkeypatch.setattr(
            config_mod,
            "load_comprehensive_config",
            lambda: _ConfigStub(),
            raising=False,
        )

        assert config_mod.web_outbound_policy_mode() == "strict"


def test_web_outbound_policy_mode_reads_legacy_web_scraping_section_when_needed(monkeypatch):
    with monkeypatch.context() as monkeypatch:
        monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)

        config_mod = importlib.import_module("tldw_Server_API.app.core.config")

        class _ConfigStub:
            def has_section(self, section):
                return section == "Web-Scraping"

            def get(self, section, option, fallback=None):
                if section == "Web-Scraping" and option == "web_outbound_policy_mode":
                    return "strict"
                return fallback

        monkeypatch.setattr(
            config_mod,
            "load_comprehensive_config",
            lambda: _ConfigStub(),
            raising=False,
        )

        assert config_mod.web_outbound_policy_mode() == "strict"


def test_web_browser_transport_mode_env_overrides_config_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prefer a valid environment transport mode over config sections."""
    with monkeypatch.context() as monkeypatch:
        monkeypatch.setenv("WEB_BROWSER_TRANSPORT_MODE", "attested_proxy")
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")
        monkeypatch.setattr(
            config_mod,
            "load_comprehensive_config",
            lambda: (_ for _ in ()).throw(AssertionError("config must not be read")),
        )

        assert config_mod.web_browser_transport_mode() == "attested_proxy"


@pytest.mark.parametrize("section", ["Web-Scraper", "Web-Scraping"])
def test_web_browser_transport_mode_reads_supported_config_sections(
    monkeypatch: pytest.MonkeyPatch,
    section: str,
) -> None:
    """Read the transport mode from either supported scraper section."""
    with monkeypatch.context() as monkeypatch:
        monkeypatch.delenv("WEB_BROWSER_TRANSPORT_MODE", raising=False)
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")

        class _ConfigStub:
            def has_section(self, candidate):
                return candidate == section

            def get(self, candidate, option, fallback=None):
                if candidate == section and option == "web_browser_transport_mode":
                    return "url_guarded"
                return fallback

        monkeypatch.setattr(config_mod, "load_comprehensive_config", lambda: _ConfigStub())

        assert config_mod.web_browser_transport_mode() == "url_guarded"


def test_web_browser_transport_mode_missing_setting_returns_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use auto when neither environment nor config supplies a mode."""
    with monkeypatch.context() as monkeypatch:
        monkeypatch.delenv("WEB_BROWSER_TRANSPORT_MODE", raising=False)
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")

        class _ConfigStub:
            def has_section(self, _section):
                return False

        monkeypatch.setattr(config_mod, "load_comprehensive_config", lambda: _ConfigStub())

        assert config_mod.web_browser_transport_mode() == "auto"


@pytest.mark.parametrize(
    "resolver_name",
    ["web_browser_transport_mode", "web_outbound_policy_mode"],
)
def test_browser_admission_config_resolvers_preserve_load_failure_sentinel(
    monkeypatch: pytest.MonkeyPatch,
    resolver_name: str,
) -> None:
    """Do not turn an unreadable browser-admission config into permissive defaults."""
    with monkeypatch.context() as monkeypatch:
        monkeypatch.delenv("WEB_BROWSER_TRANSPORT_MODE", raising=False)
        monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")
        monkeypatch.setattr(
            config_mod,
            "load_comprehensive_config",
            lambda: (_ for _ in ()).throw(OSError("config unavailable")),
        )

        assert getattr(config_mod, resolver_name)() == ""


def test_web_outbound_policy_mode_malformed_value_preserves_invalid_sentinel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep malformed outbound policy distinguishable at browser admission."""
    with monkeypatch.context() as monkeypatch:
        monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "permissive-secret-value")
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")

        assert config_mod.web_outbound_policy_mode() == ""


@pytest.mark.parametrize("source", ["env", "config"])
def test_web_browser_transport_mode_malformed_value_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    """Preserve a safe invalid sentinel so admission reports config invalid."""
    with monkeypatch.context() as monkeypatch:
        config_mod = importlib.import_module("tldw_Server_API.app.core.config")
        if source == "env":
            monkeypatch.setenv("WEB_BROWSER_TRANSPORT_MODE", "bogus")
        else:
            monkeypatch.delenv("WEB_BROWSER_TRANSPORT_MODE", raising=False)

            class _ConfigStub:
                def has_section(self, section):
                    return section == "Web-Scraper"

                def get(self, section, option, fallback=None):
                    if section == "Web-Scraper" and option == "web_browser_transport_mode":
                        return "bogus"
                    return fallback

            monkeypatch.setattr(config_mod, "load_comprehensive_config", lambda: _ConfigStub())

        assert config_mod.web_browser_transport_mode() == ""


@pytest.fixture
def _config_patch_lifetime(monkeypatch: pytest.MonkeyPatch):
    """Check restoration before the shared monkeypatch fixture is torn down."""
    config_mod = importlib.import_module("tldw_Server_API.app.core.config")
    original_loader = config_mod.load_comprehensive_config
    original_environment = {
        key: os.environ.get(key) for key in ("WEB_OUTBOUND_POLICY_MODE", "WEB_BROWSER_TRANSPORT_MODE")
    }

    yield config_mod

    assert config_mod.load_comprehensive_config is original_loader
    assert {key: os.environ.get(key) for key in original_environment} == original_environment


@pytest.mark.parametrize(
    "case, arguments, resolver_name",
    [
        pytest.param(
            test_web_outbound_policy_mode_reads_config_when_env_unset,
            {},
            "web_outbound_policy_mode",
            id="outbound-config",
        ),
        pytest.param(
            test_web_outbound_policy_mode_reads_legacy_web_scraping_section_when_needed,
            {},
            "web_outbound_policy_mode",
            id="legacy-config",
        ),
        pytest.param(
            test_web_browser_transport_mode_env_overrides_config_sections,
            {},
            "web_browser_transport_mode",
            id="environment-precedence",
        ),
        pytest.param(
            test_web_browser_transport_mode_reads_supported_config_sections,
            {"section": "Web-Scraper"},
            "web_browser_transport_mode",
            id="scraper-section",
        ),
        pytest.param(
            test_web_browser_transport_mode_reads_supported_config_sections,
            {"section": "Web-Scraping"},
            "web_browser_transport_mode",
            id="scraping-section",
        ),
        pytest.param(
            test_web_browser_transport_mode_missing_setting_returns_auto,
            {},
            "web_browser_transport_mode",
            id="missing-setting",
        ),
        pytest.param(
            test_browser_admission_config_resolvers_preserve_load_failure_sentinel,
            {"resolver_name": "web_browser_transport_mode"},
            "web_browser_transport_mode",
            id="transport-loader-failure",
        ),
        pytest.param(
            test_browser_admission_config_resolvers_preserve_load_failure_sentinel,
            {"resolver_name": "web_outbound_policy_mode"},
            "web_outbound_policy_mode",
            id="outbound-loader-failure",
        ),
        pytest.param(
            test_web_browser_transport_mode_malformed_value_fails_closed,
            {"source": "config"},
            "web_browser_transport_mode",
            id="malformed-config",
        ),
    ],
)
@pytest.mark.parametrize("assertion_error", [False, True], ids=["success", "assertion-error"])
def test_config_resolver_patches_end_before_outer_teardown(
    monkeypatch: pytest.MonkeyPatch,
    _config_patch_lifetime,
    case,
    arguments,
    resolver_name: str,
    assertion_error: bool,
) -> None:
    """Existing config test bodies must release patches even when they raise."""
    if assertion_error:
        original_resolver = getattr(_config_patch_lifetime, resolver_name)

        def resolve_then_raise():
            original_resolver()
            raise AssertionError("resolver lifetime control")

        with monkeypatch.context() as control:
            control.setattr(_config_patch_lifetime, resolver_name, resolve_then_raise)
            with pytest.raises(AssertionError, match="resolver lifetime control"):
                case(monkeypatch, **arguments)
    else:
        case(monkeypatch, **arguments)


def test_web_outbound_policy_sync_denies_provider_request(monkeypatch):
    monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=False, reason="deny_test"),
        raising=False,
    )

    decision = policy.decide_web_outbound_policy_sync(
        "https://example.com/search",
        respect_robots=False,
        source="websearch_provider",
        stage="provider_request",
    )

    assert decision.allowed is False
    assert decision.mode == "compat"
    assert decision.reason == "deny_test"
    assert decision.stage == "provider_request"
    assert decision.source == "websearch_provider"


def test_web_outbound_policy_sync_emits_decision_metric(monkeypatch):
    monkeypatch.delenv("WEB_OUTBOUND_POLICY_MODE", raising=False)
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )

    metric_calls: list[tuple[str, float, dict[str, str]]] = []

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=False, reason="Port not allowed: 12345"),
        raising=False,
    )
    monkeypatch.setattr(
        policy,
        "increment_counter",
        lambda name, value=1, labels=None: metric_calls.append(
            (name, value, dict(labels or {}))
        ),
        raising=False,
    )

    decision = policy.decide_web_outbound_policy_sync(
        "https://example.com/search",
        respect_robots=False,
        source="websearch_provider",
        stage="provider_request",
    )

    assert decision.allowed is False
    assert metric_calls == [
        (
            "web_outbound_policy_decisions_total",
            1,
            {
                "mode": "compat",
                "source": "websearch_provider",
                "stage": "provider_request",
                "outcome": "blocked",
                "reason": "port_not_allowed",
            },
        )
    ]


@pytest.mark.asyncio
async def test_web_outbound_policy_compat_allows_when_robots_fetch_errors(monkeypatch):
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "compat")
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True, reason="allowed"),
        raising=False,
    )

    async def check_result(self, _url, *, skip_egress_check, fail_open):
        assert skip_egress_check is True
        assert fail_open is True
        return SimpleNamespace(allowed=True, status="unreachable")

    monkeypatch.setattr(policy.RobotsFilter, "check", check_result, raising=False)
    monkeypatch.setattr(
        policy.RobotsFilter,
        "allowed",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("use check() instead of allowed()")),
        raising=False,
    )

    decision = await policy.decide_web_outbound_policy(
        "https://example.com/page",
        respect_robots=True,
        user_agent="UA",
        source="article_extract",
        stage="pre_fetch",
    )

    assert decision.allowed is True
    assert decision.mode == "compat"
    assert decision.reason == "robots_unreachable_allowed"
    assert decision.stage == "pre_fetch"
    assert decision.source == "article_extract"


@pytest.mark.asyncio
async def test_web_outbound_policy_strict_blocks_when_robots_fetch_errors(monkeypatch):
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "strict")
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True, reason="allowed"),
        raising=False,
    )

    async def check_result(self, _url, *, skip_egress_check, fail_open):
        assert skip_egress_check is True
        assert fail_open is False
        return SimpleNamespace(allowed=False, status="unreachable")

    monkeypatch.setattr(policy.RobotsFilter, "check", check_result, raising=False)
    monkeypatch.setattr(
        policy.RobotsFilter,
        "allowed",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("use check() instead of allowed()")),
        raising=False,
    )

    decision = await policy.decide_web_outbound_policy(
        "https://example.com/page",
        respect_robots=True,
        user_agent="UA",
        source="article_extract",
        stage="pre_fetch",
    )

    assert decision.allowed is False
    assert decision.mode == "strict"
    assert decision.reason == "robots_unreachable"
    assert decision.stage == "pre_fetch"
    assert decision.source == "article_extract"


@pytest.mark.asyncio
async def test_web_outbound_policy_strict_blocks_when_robots_endpoint_returns_5xx(monkeypatch):
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "strict")
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )
    filters = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.filters"
    )
    article_lib = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.Article_Extractor_Lib"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True, reason="allowed"),
        raising=False,
    )
    monkeypatch.setattr(
        filters,
        "http_fetch",
        lambda **_kwargs: {"status": 503, "text": ""},
        raising=False,
    )
    monkeypatch.setattr(
        article_lib,
        "http_fetch",
        lambda **_kwargs: {"status": 503, "text": ""},
        raising=False,
    )

    decision = await policy.decide_web_outbound_policy(
        "https://example.com/page",
        respect_robots=True,
        user_agent="UA",
        source="article_extract",
        stage="pre_fetch",
        robots_filter=filters.RobotsFilter(user_agent="UA"),
    )

    assert decision.allowed is False
    assert decision.mode == "strict"
    assert decision.reason == "robots_unreachable"


@pytest.mark.asyncio
async def test_web_outbound_policy_reuses_existing_egress_decision_for_robots_check(monkeypatch):
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "compat")
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )
    filters = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.filters"
    )
    egress = importlib.import_module(
        "tldw_Server_API.app.core.Security.egress"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True, reason="allowed"),
        raising=False,
    )
    monkeypatch.setattr(
        egress,
        "evaluate_url_policy",
        lambda _url: (_ for _ in ()).throw(AssertionError("unexpected second egress evaluation")),
        raising=False,
    )
    monkeypatch.setattr(
        filters,
        "http_fetch",
        lambda **_kwargs: {
            "status": 200,
            "text": "User-agent: *\nAllow: /\n",
        },
        raising=False,
    )

    decision = await policy.decide_web_outbound_policy(
        "https://example.com/page",
        respect_robots=True,
        user_agent="UA",
        source="article_extract",
        stage="pre_fetch",
        robots_filter=filters.RobotsFilter(user_agent="UA"),
    )

    assert decision.allowed is True
    assert decision.mode == "compat"
    assert decision.reason == "allowed"


@pytest.mark.asyncio
async def test_web_outbound_policy_blocks_internal_robots_check_errors_and_sanitizes_log(monkeypatch):
    monkeypatch.setenv("WEB_OUTBOUND_POLICY_MODE", "compat")
    policy = importlib.import_module(
        "tldw_Server_API.app.core.Web_Scraping.outbound_policy"
    )

    monkeypatch.setattr(
        policy,
        "evaluate_url_policy",
        lambda _url: SimpleNamespace(allowed=True, reason="allowed"),
        raising=False,
    )

    async def raise_internal_error(self, _url, *, skip_egress_check, fail_open):
        assert skip_egress_check is True
        assert fail_open is True
        raise RuntimeError("secret-token")

    class _BoundLogger:
        def __init__(self):
            self.bound = {}
            self.message = None

        def bind(self, **kwargs):
            self.bound = dict(kwargs)
            return self

        def debug(self, message):
            self.message = message

    fake_logger = _BoundLogger()
    monkeypatch.setattr(policy.RobotsFilter, "check", raise_internal_error, raising=False)
    monkeypatch.setattr(policy, "logger", fake_logger, raising=False)

    decision = await policy.decide_web_outbound_policy(
        "https://example.com/private?token=secret-token",
        respect_robots=True,
        user_agent="UA",
        source="article_extract",
        stage="pre_fetch",
    )

    assert decision.allowed is False
    assert decision.reason == "robots_check_error_internal"
    assert fake_logger.bound["sanitized_url"] == "example.com/private"
    assert fake_logger.bound["error_type"] == "RuntimeError"
    assert fake_logger.message == "Web outbound policy robots check failed"
