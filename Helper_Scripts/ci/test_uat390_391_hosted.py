"""Pure admission controls; these tests never start application processes."""

import copy
import fnmatch
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import yaml


def driver():
    path = Path(__file__).with_name("uat390_391_hosted.py")
    assert path.is_file(), "The hosted admission driver has not been implemented"
    spec = importlib.util.spec_from_file_location("uat390_hosted_controls", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixture_source_root():
    """Read application fixtures from the explicitly bound frozen checkout."""
    return Path(os.environ.get("UAT_SOURCE_ROOT", Path(__file__).resolve().parents[2])).resolve()


def report():
    names = [
        (
            "ingest-search-chat.spec.ts",
            "Ingest -> Search -> Chat journey",
            "retains the exact owned Rowan source through cited QA, Chat and reload",
        ),
        (
            "notes-flashcards.spec.ts",
            "Notes -> Flashcards journey",
            "save five sourced generated cards and persist five Easy reviews",
        ),
    ]
    return {
        "config": {"rootDir": "/source/apps/tldw-frontend/e2e"},
        "stats": {"expected": 2, "skipped": 0, "unexpected": 0, "flaky": 0},
        "errors": [],
        "suites": [
            {
                "title": describe,
                "specs": [
                    {
                        "file": f"workflows/journeys/{file}",
                        "title": title,
                        "ok": True,
                        "tests": [
                            {
                                "projectName": "journeys",
                                "expectedStatus": "passed",
                                "status": "expected",
                                "annotations": [],
                                "results": [
                                    {"status": "passed", "retry": 0, "duration": 1000, "errors": [], "attachments": []}
                                ],
                            }
                        ],
                    }
                ],
            }
            for file, describe, title in names
        ],
    }


def first_test(value):
    return value["suites"][0]["specs"][0]["tests"][0]


def test_two_original_positive_journeys_are_admitted():
    assert len(driver().validate_report(report(), Path("/source/apps/tldw-frontend"))) == 2


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "duplicate",
        "wrong_file",
        "wrong_title",
        "wrong_project",
        "global_error",
        "skip",
        "xfail",
        "empty_xfail",
        "xpass",
        "retry",
        "missing_result",
        "failed_teardown",
        "timeout",
        "wrong_counts",
        "outside_root",
    ],
)
def test_green_summary_cannot_hide_unqualified_cases(defect):
    value = report()
    case = first_test(value)
    if defect == "missing":
        value["suites"].pop()
    elif defect == "duplicate":
        value["suites"][1] = copy.deepcopy(value["suites"][0])
    elif defect == "wrong_file":
        value["suites"][0]["specs"][0]["file"] = "other/ingest-search-chat.spec.ts"
    elif defect == "wrong_title":
        value["suites"][0]["specs"][0]["title"] = "a weaker generic answer"
    elif defect == "wrong_project":
        case["projectName"] = "chromium"
    elif defect == "global_error":
        value["errors"] = [{"message": "fixture teardown failed"}]
    elif defect == "skip":
        case["results"][0]["status"] = "skipped"
    elif defect in {"xfail", "empty_xfail"}:
        case["annotations"] = [{"type": "fail", "description": "known failure" if defect == "xfail" else ""}]
    elif defect == "xpass":
        case["expectedStatus"] = "failed"
    elif defect == "retry":
        case["results"].append(copy.deepcopy(case["results"][0]))
    elif defect == "missing_result":
        case["results"] = []
    elif defect == "failed_teardown":
        case["results"][0]["errors"] = [{"message": "afterEach failed"}]
    elif defect == "timeout":
        case["results"][0]["duration"] = 360001
    elif defect == "wrong_counts":
        value["stats"]["expected"] = 0
    else:
        value["config"]["rootDir"] = "/unowned/e2e"
    with pytest.raises(ValueError):
        driver().validate_report(value, Path("/source/apps/tldw-frontend"))


def events():
    return [
        {"endpoint": "chat_completions", "model": "gpt-4.1-mini", "stream": streaming, "response": response}
        for response, streaming in [
            ("chat/ci-rowan-facts.json", True),
            ("chat/ci-rowan-facts.json", True),
            ("chat/ci-rowan-price-rewrite.json", False),
            ("chat/ci-rowan-price.json", True),
            ("chat/ci-biology-cards.json", False),
        ]
    ]


def test_actual_provider_operations_are_required():
    counts = driver().validate_provider_events(events())
    assert counts["chat/ci-biology-cards.json"] == 1


def test_source_backed_streaming_price_answer_is_admitted(tmp_path, monkeypatch):
    """The unchanged QA follow-up streams its price answer through the real matcher."""
    requests = configured_requests()
    requests[3][1]["stream"] = True
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, requests)
    assert observed[3]["response"] == "chat/ci-rowan-price.json"
    assert observed[3]["stream"] is True
    assert module.validate_provider_events(observed)["chat/ci-rowan-price.json"] == 1


def test_source_backed_modes_also_admit_nonstreaming_support_judgments():
    """Claims support judgments retain their distinct nonstreaming adapter contract."""
    value = events() + [
        {
            "endpoint": "chat_completions",
            "model": "gpt-4.1-mini",
            "response": "chat/ci-biology-supported.json",
            "stream": False,
        }
        for _ in range(5)
    ]
    assert driver().validate_provider_events(value) == {
        "chat/ci-rowan-facts.json": 2,
        "chat/ci-rowan-price-rewrite.json": 1,
        "chat/ci-rowan-price.json": 1,
        "chat/ci-biology-cards.json": 1,
        "chat/ci-biology-supported.json": 5,
    }


@pytest.mark.parametrize(
    "response,expected",
    [
        ("chat/ci-rowan-facts.json", True),
        ("chat/ci-rowan-price-rewrite.json", False),
        ("chat/ci-rowan-price.json", True),
        ("chat/ci-biology-cards.json", False),
        ("chat/ci-biology-supported.json", False),
    ],
)
@pytest.mark.parametrize("defect", ["opposite", None, "true", 1, 0, {}, []])
def test_each_source_backed_operation_refuses_wrong_or_malformed_modes(response, expected, defect):
    """Each operation has one boolean mode, including optional support judgments."""
    value = events() + [
        {
            "endpoint": "chat_completions",
            "model": "gpt-4.1-mini",
            "response": "chat/ci-biology-supported.json",
            "stream": False,
        }
    ]
    receipt = next(event for event in value if event["response"] == response)
    receipt["stream"] = not expected if defect == "opposite" else defect
    with pytest.raises(ValueError, match="stream"):
        driver().validate_provider_events(value)


def test_per_operation_modes_are_retained_before_refusal_without_private_values():
    """Closed counters identify wrong modes without publishing raw event fields."""
    module = driver()
    value = events()
    value[3]["stream"] = False
    with pytest.raises(ValueError, match="stream"):
        module.audit_provider_events(value)
    assert module.STATE["providerHistogram"]["chatStreams"] == {
        "chat/ci-rowan-facts.json": {"streaming": 2},
        "chat/ci-rowan-price-rewrite.json": {"nonStreaming": 1},
        "chat/ci-rowan-price.json": {"nonStreaming": 1},
        "chat/ci-biology-cards.json": {"nonStreaming": 1},
    }
    assert module.STATE["providerHistogram"]["factsStreams"] == {"streaming": 2}
    assert "providerOperations" not in module.STATE
    histogram = module.provider_histogram(
        [
            {
                "endpoint": "chat_completions",
                "model": "private-model",
                "response": "private-response",
                "stream": {"private-mode": "private-value"},
            }
        ]
    )
    assert histogram["chatStreams"] == {"unowned": {"invalid": 1}}
    assert "private-" not in json.dumps(histogram)


@pytest.mark.parametrize(
    "defect", ["missing_rewrite", "missing_chat", "default", "model", "duplicate_generation", "error"]
)
def test_provider_readiness_or_generic_answers_do_not_qualify(defect):
    value = events()
    if defect == "missing_rewrite":
        value.pop(2)
    elif defect == "missing_chat":
        value.pop(1)
    elif defect == "default":
        value.append(
            {"endpoint": "chat_completions", "model": "gpt-4.1-mini", "stream": False, "response": "chat/default.json"}
        )
    elif defect == "model":
        value[0]["model"] = "unowned-model"
    elif defect == "duplicate_generation":
        value.append(copy.deepcopy(value[-1]))
    else:
        value[0]["error"] = "ValueError"
    with pytest.raises(ValueError):
        driver().validate_provider_events(value)


def configured_requests():
    """Requests that the actual unchanged journey configuration matches."""
    facts = "Rowan Observatory Mira Vale Cedar Ridge 18:00"
    rewrite = (
        "Rowan Observatory\n\nFollow-up question: What is the ticket price at Rowan Observatory? "
        "Use only the source; state when it does not provide the answer.\n\nStandalone reformulation:"
    )
    return [
        (
            "chat_completions",
            {"model": "gpt-4.1-mini", "stream": streaming, "messages": [{"role": "user", "content": facts}]},
        )
        for streaming in (True, True)
    ] + [
        (
            "chat_completions",
            {
                "model": "gpt-4.1-mini",
                "stream": False,
                "messages": [
                    {"role": "system", "content": "You are a query reformulation assistant."},
                    {"role": "user", "content": rewrite},
                ],
            },
        ),
        (
            "chat_completions",
            {
                "model": "gpt-4.1-mini",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Rowan Observatory What is the ticket price at Rowan Observatory"},
                ],
            },
        ),
        (
            "chat_completions",
            {
                "model": "gpt-4.1-mini",
                "stream": False,
                "messages": [
                    {"role": "system", "content": "Generate 5 flashcards"},
                    {"role": "user", "content": "DNA stands for deoxyribonucleic acid"},
                ],
            },
        ),
        ("embeddings", {"model": "text-embedding-3-small", "input": ["owned fixture content"]}),
    ]


def observe_actual_configuration(tmp_path, monkeypatch, requests):
    """Run the real configured matcher through provider_main without starting a server."""
    from mock_openai import config as config_module
    from mock_openai import server

    configuration = config_module.MockConfig.from_file(
        fixture_source_root() / "apps/tldw-frontend/e2e/onboarding-uat/mock-openai/configs/ci-journeys.json"
    )

    def target(endpoint):
        return configuration.responses[endpoint] if isinstance(endpoint, str) else endpoint

    expected = [target(endpoint).find_matching_response(data) for endpoint, data in requests]
    returned = []

    def run_matchers():
        actual = server.get_config_instance()
        assert actual is configuration
        for endpoint, data in requests:
            returned.append(target(endpoint).find_matching_response(data))

    module = driver()
    counter = tmp_path / "private-provider-events.jsonl"
    try:
        with monkeypatch.context() as private:
            private.setattr(config_module, "_config", configuration)
            private.setattr(
                config_module.ResponseConfig,
                "find_matching_response",
                config_module.ResponseConfig.find_matching_response,
            )
            private.setattr(server, "main", run_matchers)
            private.setattr(sys, "argv", sys.argv[:])
            private.setenv("UAT_PROVIDER_COUNTER", str(counter))
            private.setenv("UAT_PROVIDER_CONFIG", "unused-by-the-pure-matcher-control")
            private.setenv("UAT_PROVIDER_PORT", "8101")
            server.get_config_instance.cache_clear()
            module.provider_main()
    finally:
        server.get_config_instance.cache_clear()
    assert returned == expected
    return module, [json.loads(line) for line in counter.read_text(encoding="utf-8").splitlines()]


def test_declared_frozen_fixture_root_does_not_fall_back_to_the_observer(tmp_path, monkeypatch):
    monkeypatch.setenv("UAT_SOURCE_ROOT", str(tmp_path / "missing-frozen-source"))
    with pytest.raises(FileNotFoundError):
        observe_actual_configuration(tmp_path, monkeypatch, configured_requests())


def test_actual_configured_embeddings_are_separate_from_strict_chat_operations(tmp_path, monkeypatch):
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, configured_requests())
    assert [event["response"] for event in observed] == [
        "chat/ci-rowan-facts.json",
        "chat/ci-rowan-facts.json",
        "chat/ci-rowan-price-rewrite.json",
        "chat/ci-rowan-price.json",
        "chat/ci-biology-cards.json",
        "embeddings/default.json",
    ]
    counts = module.validate_provider_events(observed)
    assert counts == {
        "chat/ci-rowan-facts.json": 2,
        "chat/ci-rowan-price-rewrite.json": 1,
        "chat/ci-rowan-price.json": 1,
        "chat/ci-biology-cards.json": 1,
    }
    assert module.provider_histogram(observed)["embeddings"] == {"configuredDefault": 1}


def test_frozen_streaming_qa_and_chat_match_the_executed_provider_receipts(tmp_path, monkeypatch):
    """The frozen default streams both facts calls, as the hosted cell observed."""
    requests = configured_requests()
    requests[0][1]["stream"] = True
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, requests)
    assert module.provider_histogram(observed)["factsStreams"] == {"streaming": 2}
    assert module.validate_provider_events(observed)["chat/ci-rowan-facts.json"] == 2


@pytest.mark.parametrize("index", [0, 1])
def test_each_frozen_facts_dispatch_must_be_explicitly_streaming(tmp_path, monkeypatch, index):
    requests = configured_requests()
    requests[index][1]["stream"] = False
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, requests)
    with pytest.raises(ValueError, match="streaming QA or Chat"):
        module.validate_provider_events(observed)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("stream", [None, "true", 1, 0, {}, []])
def test_facts_receipts_reject_invalid_stream_flag_types(tmp_path, monkeypatch, index, stream):
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, configured_requests())
    # Real request observation normalizes flags; malformed stored receipts must fail too.
    observed[index]["stream"] = stream
    with pytest.raises(ValueError, match="streaming QA or Chat"):
        module.validate_provider_events(observed)


@pytest.mark.parametrize("defect", ["model", "default", "missing", "duplicate", "facts_stream", "cards_stream"])
def test_configured_embeddings_cannot_exempt_unqualified_real_chat_matches(tmp_path, monkeypatch, defect):
    requests = configured_requests()
    if defect == "model":
        requests[0][1]["model"] = "unowned-chat-model"
    elif defect == "default":
        requests.append(
            ("chat_completions", {"model": "gpt-4.1-mini", "messages": [{"role": "user", "content": "unmatched"}]})
        )
    elif defect == "missing":
        requests.pop(2)
    elif defect == "duplicate":
        requests.append(copy.deepcopy(requests[4]))
    elif defect == "facts_stream":
        requests[0][1]["stream"] = False
    else:
        requests[4][1]["stream"] = True
    module, observed = observe_actual_configuration(tmp_path, monkeypatch, requests)
    with pytest.raises(ValueError):
        module.validate_provider_events(observed)


def test_an_unconfigured_response_object_cannot_impersonate_the_embedding_endpoint(tmp_path, monkeypatch):
    from mock_openai.config import ResponseConfig

    foreign = ResponseConfig(default="embeddings/default.json")
    module, observed = observe_actual_configuration(
        tmp_path,
        monkeypatch,
        configured_requests() + [(foreign, {"model": "private-unowned-model"})],
    )
    assert observed[-1]["endpoint"] == "unknown"
    histogram = module.provider_histogram(observed)
    assert histogram["unknown"] == 1
    assert "private-unowned-model" not in json.dumps(histogram)
    with pytest.raises(ValueError):
        module.validate_provider_events(observed)


def test_matcher_error_identity_is_preserved_and_the_recorded_error_is_fatal(tmp_path, monkeypatch):
    from mock_openai import config as config_module
    from mock_openai import server

    configuration = config_module.MockConfig.from_file(
        fixture_source_root() / "apps/tldw-frontend/e2e/onboarding-uat/mock-openai/configs/ci-journeys.json"
    )
    failure = RuntimeError("synthetic private matcher failure")
    counter = tmp_path / "private-provider-events.jsonl"

    def original_failure(self, request_data):
        raise failure

    def no_server():
        with pytest.raises(RuntimeError) as caught:
            server.get_config_instance().responses["chat_completions"].find_matching_response({"model": "gpt-4.1-mini"})
        assert caught.value is failure

    try:
        with monkeypatch.context() as private:
            private.setattr(config_module, "_config", configuration)
            private.setattr(config_module.ResponseConfig, "find_matching_response", original_failure)
            private.setattr(server, "main", no_server)
            private.setattr(sys, "argv", sys.argv[:])
            for name, value in {
                "UAT_PROVIDER_COUNTER": str(counter),
                "UAT_PROVIDER_CONFIG": "unused",
                "UAT_PROVIDER_PORT": "8101",
            }.items():
                private.setenv(name, value)
            server.get_config_instance.cache_clear()
            module = driver()
            module.provider_main()
    finally:
        server.get_config_instance.cache_clear()
    (event,) = [json.loads(line) for line in counter.read_text(encoding="utf-8").splitlines()]
    assert event["endpoint"] == "chat_completions" and event["error"] is True
    histogram = module.provider_histogram([event])
    assert histogram["errors"] == 1
    assert str(failure) not in json.dumps(histogram)
    with pytest.raises(ValueError):
        module.validate_provider_events(events() + [event])


def test_provider_histogram_precedes_validation_failure_without_private_values():
    module = driver()
    invalid = {"endpoint": "private-unknown-endpoint", "model": "private-model", "response": "private-response"}
    module.mark_phase("provider-validation")
    with pytest.raises(ValueError):
        module.audit_provider_events(events() + [invalid])
    assert module.STATE["diagnosticPhase"] == "provider-validation"
    assert module.STATE["providerHistogram"]["unknown"] == 1
    assert "providerOperations" not in module.STATE
    assert "private-" not in json.dumps(module.STATE)


def test_phase_labels_cannot_publish_unclosed_private_output():
    module = driver()
    module.mark_phase("browser-report")
    with pytest.raises(ValueError):
        module.mark_phase("private request or path")
    assert module.STATE["diagnosticPhase"] == "browser-report"
    assert "private" not in json.dumps(module.STATE)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("sqlite", "sqlite"),
        ("postgresql", "postgresql"),
        ("private-engine", "unknown"),
        ({"private": "value"}, "unknown"),
    ],
)
def test_backend_engine_receipts_only_publish_closed_enums(value, expected):
    module = driver()
    module.record_backend_engine(value)
    assert module.STATE["backendEngine"] == expected


def test_admin_and_external_secrets_never_reach_children(tmp_path):
    external = str(object())
    env = driver().child_env(
        {
            "PATH": "/bin",
            "POSTGRES_TEST_DSN": "admin-secret",
            "JOBS_DB_URL": "admin-secret",
            "OPENAI_API_KEY": external,
            "AWS_SECRET_ACCESS_KEY": external,
            "PYTEST_CURRENT_TEST": "parent",
            "TLDW_USER_DB_BACKEND": "postgresql",
            "HOME": "/unowned",
        },
        tmp_path,
    )
    assert "admin-secret" not in env.values()
    assert external not in env.values()
    assert "PYTEST_CURRENT_TEST" not in env
    assert env["HOME"] == str(tmp_path)
    assert env["AUTO_DOWNLOAD_MODELS"] == "false"
    assert "TLDW_USER_DB_BACKEND" not in env


@pytest.mark.parametrize("cell,expected", [("pg-single", True), ("incidental-dsn", False), ("sqlite-single", False)])
def test_actual_authnz_backend_selection_outside_pytest_without_any_connection(tmp_path, cell, expected):
    module = driver()
    profile = module.child_env(os.environ, tmp_path)
    profile.update(AUTH_MODE="single_user", DATABASE_URL=f"sqlite:///{tmp_path / 'users.db'}")
    restricted = SimpleNamespace(
        pg_user="restricted_fixture",
        pg_password=os.urandom(16).hex(),
        pg_host="127.0.0.1",
        pg_port=5432,
        pg_database="owned_fixture",
    )
    if cell == "pg-single":
        profile.update(module.postgres_cell_env(restricted))
    elif cell == "incidental-dsn":
        profile["DATABASE_URL"] = module.postgres_cell_env(restricted)["DATABASE_URL"]
    # Exercise the real scrubbed child profile with this same APPENV's approved
    # dependency overlay; no reconstructed dependency environment or test flags.
    env = dict(profile, PYTHONPATH=os.environ["PYTHONPATH"])
    script = """
import json, os, socket, sqlite3, sys
def refuse(*args, **kwargs):
    raise AssertionError("backend selection must not connect or bind")
sqlite3.connect = refuse
socket.socket.connect = refuse
socket.socket.bind = refuse
socket.create_connection = refuse
import aiosqlite, asyncpg
aiosqlite.connect = refuse
asyncpg.connect = refuse
asyncpg.create_pool = refuse
from tldw_Server_API.app.core.AuthNZ.database import DatabasePool
from tldw_Server_API.app.core.AuthNZ.settings import Settings
from tldw_Server_API.app.core.testing import is_test_mode, is_explicit_pytest_runtime
settings = Settings(_env_file=None, AUTH_MODE="single_user", DATABASE_URL=os.environ["DATABASE_URL"],
                    SINGLE_USER_API_KEY="task115-synthetic-no-connect")
pool = DatabasePool(settings)
assert "pytest" not in sys.modules and not is_test_mode() and not is_explicit_pytest_runtime()
assert pool.pool is None and not pool._initialized
print("TASK115_SELECTION " + json.dumps({"postgres": pool._should_use_postgres(), "pytest": False, "testMode": False}))
"""
    output = module.command(
        [sys.executable, "-c", script],
        cwd=fixture_source_root(),
        env=env,
        timeout=20,
    )
    (row,) = [
        json.loads(line.removeprefix("TASK115_SELECTION "))
        for line in output.splitlines()
        if line.startswith("TASK115_SELECTION ")
    ]
    assert row == {"postgres": expected, "pytest": False, "testMode": False}


@pytest.mark.parametrize("head,dirty", [("wrong-head", ""), ("5ed9317ce0a8b82dd20a65cf2ecff777718ca963", " M app.py")])
def test_changed_source_cannot_qualify(head, dirty):
    with pytest.raises(ValueError):
        driver().validate_source_state(head, dirty)


@pytest.mark.parametrize(
    "state",
    [
        {"returncode": None, "escalated": False, "groupGone": True},
        {"returncode": 0, "escalated": True, "groupGone": True},
        {"returncode": 0, "escalated": False, "groupGone": False},
        {"returncode": 1, "escalated": False, "groupGone": True},
    ],
)
def test_cleanup_failure_overrides_browser_success(state):
    with pytest.raises(ValueError):
        driver().validate_cleanup([state])


def test_owned_graceful_shutdown_is_distinct_from_test_completion():
    driver().validate_cleanup(
        [
            {"returncode": 0, "escalated": False, "groupGone": True},
            {"returncode": -15, "escalated": False, "groupGone": True},
        ]
    )


def compatible_runtime_fields():
    """Synthetic metadata for lifecycle-only controls, never a hosted receipt."""
    return {
        "runtime": {"opentelemetry-api": "1.45.3", "opentelemetry-sdk": "1.45.3"},
        "runtimeCompatibility": {
            "api": "1.45.3",
            "sdk": "1.45.3",
            "constraintSha256": "6447368379830a3164f4b2b726ce6ad3731e3d988fc8f55a712c9a6ace0800c6",
            "constraintApplied": True,
            "compatible": True,
        },
    }


def qualification():
    return {
        **compatible_runtime_fields(),
        "browserQualified": True,
        "sourceCleanBefore": True,
        "sourceCleanAfter": True,
        "cleanup": [{"returncode": 0, "escalated": False, "groupGone": True}],
        "phases": [{"phase": phase, "outcome": "passed", "xfail": False} for phase in ("setup", "call", "teardown")],
    }


def test_final_verdict_waits_for_official_fixture_teardown():
    assert driver().is_qualified(qualification(), 0)


def test_keyword_only_otel_pair_cannot_qualify_an_otherwise_positive_state():
    state = qualification()
    state["runtime"] = {"opentelemetry-api": "1.46.0", "opentelemetry-sdk": "1.46.0"}
    state["runtimeCompatibility"] = {
        "api": "1.46.0",
        "sdk": "1.46.0",
        "constraintSha256": "6447368379830a3164f4b2b726ce6ad3731e3d988fc8f55a712c9a6ace0800c6",
        "constraintApplied": True,
        "compatible": True,
    }
    assert driver().is_qualified(state, 0) is False


@pytest.mark.parametrize("api,sdk", [("1.44.0", "1.44.0"), ("1.45.1", "1.45.1"), ("1.45.3", "1.45.3")])
def test_compatible_metadata_is_recorded_without_importing_the_sdk(tmp_path, monkeypatch, api, sdk):
    module = driver()
    constraint = tmp_path / "constraints.txt"
    constraint.write_bytes(b"opentelemetry-api>=1.44.0,<1.46.0\n")
    for name in ("UV_CONSTRAINT", "PIP_CONSTRAINT"):
        monkeypatch.setenv(name, str(constraint))
    versions = {"opentelemetry-api": api, "opentelemetry-sdk": sdk}
    monkeypatch.setattr(module.importlib.metadata, "version", versions.__getitem__)
    module.record_runtime_compatibility(constraint)
    assert module.STATE["runtime"] == versions
    assert module.STATE["runtimeCompatibility"] == {
        "api": api,
        "sdk": sdk,
        "constraintSha256": "6447368379830a3164f4b2b726ce6ad3731e3d988fc8f55a712c9a6ace0800c6",
        "constraintApplied": True,
        "compatible": True,
    }


@pytest.mark.parametrize(
    "api,sdk",
    [
        ("1.43.9", "1.43.9"),
        ("1.46.0", "1.46.0"),
        ("2.0.0", "2.0.0"),
        ("1.45.3", "1.45.2"),
        ("1.45.3rc1", "1.45.3rc1"),
        (None, "1.45.3"),
        ("1.45.3", None),
        ("PRIVATE_VALUE", "1.45.3"),
        ("1.45.3", "PRIVATE_VALUE"),
    ],
)
def test_missing_invalid_or_mismatched_metadata_refuses_before_runtime(tmp_path, monkeypatch, api, sdk):
    module = driver()
    constraint = tmp_path / "constraints.txt"
    constraint.write_bytes(b"opentelemetry-api>=1.44.0,<1.46.0\n")
    for name in ("UV_CONSTRAINT", "PIP_CONSTRAINT"):
        monkeypatch.setenv(name, str(constraint))
    private = "private-" + os.urandom(16).hex()
    versions = {"opentelemetry-api": api, "opentelemetry-sdk": sdk}

    def metadata(name):
        value = versions[name]
        if value is None:
            raise module.importlib.metadata.PackageNotFoundError(name)
        return private if value == "PRIVATE_VALUE" else value

    monkeypatch.setattr(module.importlib.metadata, "version", metadata)
    with pytest.raises(ValueError, match="^Incompatible FastAPI OpenTelemetry runtime$"):
        module.record_runtime_compatibility(constraint)
    assert module.STATE["runtimeCompatibility"]["compatible"] is False
    assert private not in json.dumps(module.STATE)
    state = qualification()
    state.update(runtime=module.STATE["runtime"], runtimeCompatibility=module.STATE["runtimeCompatibility"])
    assert module.is_qualified(state, 0) is False


@pytest.mark.parametrize(
    "defect", ["missing", "wrong", "oversized", "uv-missing", "pip-missing", "uv-wrong", "pip-wrong"]
)
def test_unproved_initial_constraint_never_qualifies(tmp_path, monkeypatch, defect):
    module = driver()
    constraint = tmp_path / "constraints.txt"
    if defect != "missing":
        content = b"opentelemetry-api>=1.44.0,<1.46.0\n"
        if defect == "wrong":
            content = b"opentelemetry-api>=1.44.0\n"
        elif defect == "oversized":
            content += b"PRIVATE_VALUE" * 100
        constraint.write_bytes(content)
    for tool in ("UV", "PIP"):
        name = tool + "_CONSTRAINT"
        if defect == tool.lower() + "-missing":
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(
                name, str(tmp_path / "other.txt") if defect == tool.lower() + "-wrong" else str(constraint)
            )
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "1.45.3")
    with pytest.raises(ValueError, match="^Incompatible FastAPI OpenTelemetry runtime$"):
        module.record_runtime_compatibility(constraint)
    assert module.STATE["runtimeCompatibility"]["compatible"] is False
    assert "PRIVATE_VALUE" not in json.dumps(module.STATE)


@pytest.mark.parametrize("defect", ["missing", "false", "extra", "unapplied", "digest", "api", "sdk", "runtime"])
def test_positive_lifecycle_cannot_bypass_runtime_compatibility(defect):
    state = qualification()
    receipt = state["runtimeCompatibility"]
    if defect == "missing":
        del state["runtimeCompatibility"]
    elif defect == "false":
        receipt["compatible"] = False
    elif defect == "extra":
        receipt["unowned"] = "value"
    elif defect == "unapplied":
        receipt["constraintApplied"] = False
    elif defect == "digest":
        receipt["constraintSha256"] = "0" * 64
    elif defect == "api":
        receipt["api"] = "1.46.0"
    elif defect == "sdk":
        receipt["sdk"] = "1.45.2"
    else:
        state["runtime"]["opentelemetry-api"] = "1.46.0"
    assert driver().is_qualified(state, 0) is False


@pytest.mark.parametrize(
    "defect", ["exit", "teardown", "missing", "duplicate", "xfail", "cleanup", "source", "browser"]
)
def test_browser_green_does_not_override_final_lifecycle_failure(defect):
    state = qualification()
    exitstatus = 0
    if defect == "exit":
        exitstatus = 1
    elif defect == "teardown":
        state["phases"][-1]["outcome"] = "failed"
    elif defect == "missing":
        state["phases"].pop()
    elif defect == "duplicate":
        state["phases"][-1] = copy.deepcopy(state["phases"][0])
    elif defect == "xfail":
        state["phases"][-1]["xfail"] = True
    elif defect == "cleanup":
        state["cleanup"][0]["escalated"] = True
    elif defect == "source":
        state["sourceCleanAfter"] = False
    else:
        state["browserQualified"] = False
    assert driver().is_qualified(state, exitstatus) is False


@pytest.mark.parametrize(
    "url", ["file:///etc/passwd", "http://example.org/", "https://127.0.0.1/", "http://user:password@127.0.0.1/"]
)
def test_readiness_cannot_follow_external_or_file_urls(url):
    with pytest.raises(ValueError):
        driver().readiness_target(url)


def test_loopback_readiness_is_explicitly_addressed():
    assert driver().readiness_target("http://127.0.0.1:8101/v1/models") == ("127.0.0.1", 8101, "/v1/models")


@pytest.mark.parametrize("teardown_fails", [False, True])
def test_real_pytest_plugin_observes_fixture_teardown(tmp_path, teardown_fails):
    """Exercise actual pytest hooks with no application imports or runtime starts."""
    driver()
    path = tmp_path / "test_plugin_probe.py"
    path.write_text(
        "import pytest, uat390_391_hosted as d\n"
        "@pytest.fixture\ndef lifecycle():\n    yield\n"
        + ("    raise ValueError('deliberate teardown failure')\n" if teardown_fails else "")
        + "def test_controlled_journeys(lifecycle):\n"
        "    d.STATE.update(browserQualified=True, sourceCleanBefore=True, sourceCleanAfter=True,\n"
        "      cleanup=[dict(returncode=0, escalated=False, groupGone=True)])\n"
        + f"    d.STATE.update({compatible_runtime_fields()!r})\n"
    )
    env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    env.update(
        PYTHONPATH=str(Path(__file__).parent),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
        UAT_REPORT_DIR=str(tmp_path / "capsule"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            "/dev/null",
            f"--confcutdir={tmp_path}",
            "-p",
            "no:cacheprovider",
            "-p",
            "uat390_391_hosted",
            str(path),
            "-q",
            "--tb=no",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=15,
        check=False,
    )
    capsule = json.loads((tmp_path / "capsule/capsule.json").read_text())
    assert result.returncode == (1 if teardown_fails else 0)
    assert capsule["qualified"] is (not teardown_fails)
    assert capsule["phases"][-1]["outcome"] == ("failed" if teardown_fails else "passed")


def failed_command(module, tmp_path, stderr: bytes, stdout: bytes = b""):
    """Exercise the real bounded command with only synthetic stdlib child output."""
    script = (
        f"import sys\nsys.stderr.buffer.write({stderr!r})\n"
        f"sys.stdout.buffer.write({stdout!r})\nraise SystemExit(7)\n"
    )
    with pytest.raises(ValueError, match="^Owned setup/probe command failed$"):
        module.command([sys.executable, "-c", script], cwd=tmp_path, env=dict(os.environ), timeout=10)
    return module.STATE.get("commandFailure")


def test_failed_owned_command_records_only_the_closed_probe_guard(tmp_path):
    module = driver()
    assert failed_command(module, tmp_path, b"ValueError: Jobs used an unintended engine\n") == {
        "guard": "jobs-engine-mismatch",
        "exceptionClass": "ValueError",
    }


def test_command_failure_presence_cannot_qualify_a_previously_positive_state():
    state = qualification()
    state["commandFailure"] = {}
    assert driver().is_qualified(state, 0) is False


@pytest.mark.parametrize(
    "message,guard",
    [
        ("Shared PostgreSQL content backend missing", "shared-content-backend-missing"),
        ("A journey store silently used another engine", "journey-store-engine-mismatch"),
        ("Ingested media was not present in the declared engine", "media-readback-missing"),
        ("Source Note was not present in the declared engine", "note-readback-missing"),
        ("Conversation was not present in the declared engine", "conversation-readback-missing"),
        ("Saved card was not present in the declared engine", "card-readback-missing"),
        ("Completed review session was not present in the declared engine", "review-session-readback-missing"),
        ("AuthNZ used an unintended engine", "authnz-engine-mismatch"),
    ],
)
def test_each_other_source_probe_guard_has_a_closed_command_label(tmp_path, message, guard):
    assert failed_command(driver(), tmp_path, f"ValueError: {message}\n".encode()) == {
        "guard": guard,
        "exceptionClass": "ValueError",
    }


@pytest.mark.parametrize(
    "stderr,exception_class",
    [
        (b"", "unclassified"),
        (b"PRIVATE_VALUE\n", "unclassified"),
        (b"ValueError: PRIVATE_VALUE postgresql://user:PRIVATE_VALUE@db/private SELECT secret\n", "ValueError"),
        (b"ValueError: Jobs used an unintended engine PRIVATE_VALUE\n", "ValueError"),
        (b"ValueError: Jobs used an unintended engine \n", "ValueError"),
        (b"RuntimeError: Jobs used an unintended engine\n", "RuntimeError"),
        (b"private.ValueError: Jobs used an unintended engine\n", "unclassified"),
        (b"ValueError:Jobs used an unintended engine\n", "unclassified"),
        (b"ValueError: Jobs used an unintended engine\xff\n", "ValueError"),
        (b"\xffValueError: Jobs used an unintended engine\n", "unclassified"),
        (b"ValueError\n", "ValueError"),
    ],
)
def test_unknown_private_and_malformed_command_errors_never_publish_output(tmp_path, stderr, exception_class):
    module = driver()
    private = b"private-" + os.urandom(16).hex().encode()
    observed = failed_command(module, tmp_path, stderr.replace(b"PRIVATE_VALUE", private), stdout=private)
    assert observed == {"guard": "unclassified", "exceptionClass": exception_class}
    assert private.decode() not in json.dumps(module.STATE)


@pytest.mark.parametrize("extra_byte", [0, 1])
def test_command_guard_is_read_only_from_the_last_4096_stderr_bytes(tmp_path, extra_byte):
    line = b"ValueError: Jobs used an unintended engine"
    stderr = line + b"\n" * (4096 - len(line) + extra_byte)
    assert failed_command(driver(), tmp_path, stderr) == (
        {"guard": "unclassified", "exceptionClass": "unclassified"}
        if extra_byte
        else {"guard": "jobs-engine-mismatch", "exceptionClass": "ValueError"}
    )


@pytest.mark.parametrize("guard_at_end", [False, True])
def test_oversized_stderr_cannot_publish_or_classify_an_out_of_window_guard(tmp_path, guard_at_end):
    module = driver()
    private = b"private-" + os.urandom(16).hex().encode()
    noise = private * 300
    line = b"ValueError: Jobs used an unintended engine\n"
    stderr = noise + b"\n" + line if guard_at_end else line + noise
    assert failed_command(module, tmp_path, stderr, stdout=private) == (
        {"guard": "jobs-engine-mismatch", "exceptionClass": "ValueError"}
        if guard_at_end
        else {"guard": "unclassified", "exceptionClass": "unclassified"}
    )
    assert private.decode() not in json.dumps(module.STATE)


@pytest.mark.parametrize(
    "stderr,expected",
    [
        (
            b"ValueError: Jobs used an unintended engine\n\nDuring handling of the above exception, "
            b"another exception occurred:\nTraceback (most recent call last):\nRuntimeError: PRIVATE_VALUE\n",
            {"guard": "unclassified", "exceptionClass": "RuntimeError"},
        ),
        (
            b"ValueError: Jobs used an unintended engine\n\nThe above exception was the direct cause "
            b"of the following exception:\nTraceback (most recent call last):\nprivate.Error: PRIVATE_VALUE\n",
            {"guard": "unclassified", "exceptionClass": "unclassified"},
        ),
        (
            b"RuntimeError: PRIVATE_VALUE\n\nDuring handling of the above exception, another exception "
            b"occurred:\nTraceback (most recent call last):\nValueError: Jobs used an unintended engine\n",
            {"guard": "jobs-engine-mismatch", "exceptionClass": "ValueError"},
        ),
    ],
)
def test_chained_command_failure_classifies_only_the_final_exception(tmp_path, stderr, expected):
    module = driver()
    private = b"private-" + os.urandom(16).hex().encode()
    assert failed_command(module, tmp_path, stderr.replace(b"PRIVATE_VALUE", private)) == expected
    assert private.decode() not in json.dumps(module.STATE)


@pytest.mark.parametrize(
    "exception,closed_class",
    [
        ("psycopg.errors.DeadlockDetected", "DeadlockDetected"),
        ("asyncpg.exceptions.DeadlockDetectedError", "DeadlockDetectedError"),
        ("sqlite3.OperationalError", "OperationalError"),
    ],
)
def test_known_database_exception_tokens_publish_only_the_closed_class(tmp_path, exception, closed_class):
    module = driver()
    private = "private-" + os.urandom(16).hex()
    assert failed_command(module, tmp_path, f"{exception}: {private}\n".encode()) == {
        "guard": "unclassified",
        "exceptionClass": closed_class,
    }
    assert private not in json.dumps(module.STATE)


@pytest.mark.parametrize("failure", [False, None, "", 0, {"guard": "unclassified", "exceptionClass": "unclassified"}])
def test_any_command_failure_value_prevents_qualification(failure):
    state = qualification()
    state["commandFailure"] = failure
    assert driver().is_qualified(state, 0) is False


@pytest.mark.parametrize("prior_failure", [False, True])
def test_successful_command_keeps_stdout_and_existing_failure_state_unchanged(tmp_path, prior_failure):
    module = driver()
    failure = {"guard": "jobs-engine-mismatch", "exceptionClass": "ValueError"}
    if prior_failure:
        module.STATE["commandFailure"] = failure
    before = copy.deepcopy(module.STATE)
    script = "import sys\nsys.stdout.buffer.write(b'ok-\\xcf\\x80\\n')\nsys.stderr.write('ValueError: Jobs used an unintended engine\\n')"
    assert module.command([sys.executable, "-c", script], cwd=tmp_path, env=dict(os.environ), timeout=10) == "ok-π\n"
    assert before == module.STATE


@pytest.mark.parametrize("error", [OSError("private path"), subprocess.TimeoutExpired(["private-command"], 10)])
def test_command_spawn_and_timeout_exceptions_keep_their_original_identity(tmp_path, monkeypatch, error):
    module = driver()

    def raise_original(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(module.subprocess, "run", raise_original)
    with pytest.raises(type(error)) as raised:
        module.command([sys.executable, "-c", "pass"], cwd=tmp_path, env={}, timeout=10)
    assert raised.value is error
    assert "commandFailure" not in module.STATE


@pytest.mark.parametrize("failure", [None, "swallowed_connect", "drop"])
def test_official_fixture_cleanup_observer_detects_swallowed_failure(failure):
    module = driver()
    finalizers = []

    def connect(*args):
        if failure == "swallowed_connect":
            raise OSError("synthetic fixture connection failure")
        return object()

    def drop(*args):
        try:
            fake._connect_admin()
        except OSError:
            return
        if failure == "drop":
            raise ValueError("synthetic fixture drop failure")

    fake = SimpleNamespace(_connect_admin=connect, _drop_database=drop)
    module.observe_pg_cleanup(SimpleNamespace(addfinalizer=finalizers.append), fake)
    if failure == "drop":
        with pytest.raises(ValueError, match="synthetic fixture drop failure"):
            fake._drop_database()
    else:
        fake._drop_database()
    state = qualification()
    state.update(cell="pg-single", pgFixture=module.STATE["pgFixture"])
    assert module.is_qualified(state, 0) is (failure is None)
    finalizers[0]()
    assert fake._connect_admin is connect
    assert fake._drop_database is drop


def test_natural_browser_exit_is_reaped_without_hiding_early_server_exit(monkeypatch):
    module = driver()
    process = SimpleNamespace(pid=123, returncode=0, poll=lambda: 0, wait=lambda timeout: 0)

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(module.os, "killpg", gone)
    module.validate_cleanup([module.stop_owned(process, expected_running=False)])
    with pytest.raises(ValueError):
        module.validate_cleanup([module.stop_owned(process, expected_running=True)])


BRANCH = "codex/uat390-391-controlled-qualification-20261203"
OWNED_PATHS = {
    ".github/workflows/uat390-391-controlled-qualification.yml",
    "Helper_Scripts/ci/uat390_391_hosted.py",
    "Helper_Scripts/ci/test_uat390_391_hosted.py",
    "Helper_Scripts/ci/uat390_391_constraints.txt",
}


def workflow():
    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / ".github/workflows/uat390-391-controlled-qualification.yml").read_text())
    # PyYAML's YAML 1.1 resolver treats the Actions key `on` as boolean True.
    if True in document:
        document["on"] = document.pop(True)
    return document


@pytest.fixture(scope="module")
def frozen_frontend_scripts():
    """Read the package contract from the application's actual pinned Git object."""
    steps = workflow()["jobs"]["journeys"]["steps"]
    checkout = next(step for step in steps if step.get("name") == "Checkout frozen application")
    source_sha = checkout["with"]["ref"]
    assert source_sha == driver().SOURCE_SHA
    git = shutil.which("git")
    if git is None:
        raise RuntimeError("Git is required to inspect the frozen package")
    manifest = subprocess.check_output(
        [git, "show", f"{source_sha}:apps/tldw-frontend/package.json"],
        cwd=fixture_source_root(),
        text=True,
        timeout=10,
    )
    return json.loads(manifest)["scripts"]


def require_advanced_build(command, scripts):
    """Require a declared Next build with the explicit Advanced deployment profile."""
    argv = shlex.split(command)
    if len(argv) != 3 or argv[:2] != ["bun", "run"] or argv[2] not in scripts:
        raise ValueError("Build command must name a script in the frozen package")
    compile_command = shlex.split(scripts[argv[2]].split("&&", 1)[0])
    if compile_command != [
        "cross-env",
        "TLDW_BUILD_PROFILE=development",
        "node",
        "scripts/build-with-profile.mjs",
        "--bundler=turbopack",
    ]:
        raise ValueError("Build must explicitly retain the frozen Advanced profile")


def test_actual_workflow_build_matches_the_frozen_advanced_profile(frozen_frontend_scripts):
    steps = workflow()["jobs"]["journeys"]["steps"]
    step = next(step for step in steps if step.get("name") == "Production build and standalone assets")
    commands = [line.strip() for line in step["run"].splitlines() if line.strip() and not line.lstrip().startswith("#")]
    assert step["working-directory"] == "apps/tldw-frontend"
    require_advanced_build(commands[0], frozen_frontend_scripts)


@pytest.mark.parametrize("script", ("build:advanced", "build:prod", "build"))
def test_build_contract_rejects_missing_or_wrong_profile_scripts(frozen_frontend_scripts, script):
    with pytest.raises(ValueError):
        require_advanced_build(f"bun run {script}", frozen_frontend_scripts)


def trigger_selected(event, branch, changed):
    trigger = workflow()["on"].get(event)
    return (
        isinstance(trigger, dict)
        and any(fnmatch.fnmatchcase(branch, pattern) for pattern in trigger.get("branches", []))
        and any(fnmatch.fnmatchcase(changed, pattern) for pattern in trigger.get("paths", []))
    )


def test_first_push_admits_only_the_two_owned_cells():
    document = workflow()
    assert set(document["jobs"]) == {"diagnostic-controls", "journeys"}
    assert set(document["on"]) == {"push"}
    assert document["on"]["push"]["branches"] == [BRANCH]
    assert set(document["on"]["push"]["paths"]) == OWNED_PATHS
    job = document["jobs"]["journeys"]
    assert job["needs"] == "diagnostic-controls"
    assert set(job["strategy"]["matrix"]["cell"]) == {"sqlite-single", "pg-single"}
    assert job["strategy"]["fail-fast"] is False
    assert document["permissions"] == {"contents": "read"}
    assert " ".join(job["if"].split()) == (
        f"github.event_name == 'push' && github.ref == 'refs/heads/{BRANCH}' && github.run_attempt == 1"
    )
    assert all(trigger_selected("push", BRANCH, path) for path in OWNED_PATHS)


def test_workflow_initial_constraint_reaches_the_actual_metadata_preflight(tmp_path, monkeypatch):
    document = workflow()
    job = document["jobs"]["journeys"]
    steps = job["steps"]
    checkout = next(step for step in steps if step.get("name") == "Checkout only the reviewed diagnostic")
    root = Path(__file__).resolve().parents[2]
    for name in checkout["with"]["sparse-checkout"].splitlines():
        target = tmp_path / checkout["with"]["path"] / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((root / name).read_bytes())
    for key in ("UV_CONSTRAINT", "PIP_CONSTRAINT"):
        monkeypatch.setenv(key, job["env"].get(key, "").replace("${{ github.workspace }}", str(tmp_path)))
    setup = next(step for step in steps if step.get("name") == "Python 3.12 and ordinary backend dependencies")
    assert setup["uses"] == "./.github/actions/setup-python-deps"
    assert setup["with"] == {"python-version": "3.12", "extras": "dev", "use-uv": "true"}
    module = driver()
    monkeypatch.setattr(module.importlib.metadata, "version", lambda _name: "1.45.3")
    module.record_runtime_compatibility(
        tmp_path / checkout["with"]["path"] / "Helper_Scripts/ci/uat390_391_constraints.txt"
    )
    assert module.STATE["runtimeCompatibility"]["compatible"] is True


def test_hosted_controls_qualify_the_entire_helper_before_journey_runtime():
    controls = workflow()["jobs"].get("diagnostic-controls")
    assert controls is not None
    assert " ".join(controls["if"].split()) == (
        f"github.event_name == 'push' && github.ref == 'refs/heads/{BRANCH}' && github.run_attempt == 1"
    )
    assert controls["runs-on"] == "ubuntu-latest" and controls["timeout-minutes"] == 15
    assert "services" not in controls and "strategy" not in controls
    steps = controls["steps"]
    assert len(steps) == 6
    assert steps[0]["with"]["ref"] == "5ed9317ce0a8b82dd20a65cf2ecff777718ca963"
    assert steps[1]["with"]["ref"] == "${{ github.sha }}"
    assert set(steps[1]["with"]["sparse-checkout"].splitlines()) == {
        "Helper_Scripts/ci/uat390_391_hosted.py",
        "Helper_Scripts/ci/test_uat390_391_hosted.py",
        "Helper_Scripts/ci/uat390_391_constraints.txt",
        ".github/workflows/uat390-391-controlled-qualification.yml",
    }
    assert controls["env"]["UAT_SOURCE_ROOT"] == "${{ github.workspace }}"
    assert controls["env"]["UV_CONSTRAINT"] == controls["env"]["PIP_CONSTRAINT"]
    assert controls["env"]["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
    assert "OTEL_SDK_DISABLED" not in controls["env"]
    argv = shlex.split(steps[-1]["run"].split(" || task177_status=$?", 1)[0].replace("\\\n", ""))
    assert argv == [
        "python",
        "-m",
        "pytest",
        "--noconftest",
        "-p",
        "pytest_timeout",
        "--timeout=300",
        "--timeout-method=thread",
        "-p",
        "no:cacheprovider",
        "--tb=no",
        "--show-capture=no",
        "-q",
        ".uat390-391-diagnostic/Helper_Scripts/ci/test_uat390_391_hosted.py",
    ]


@pytest.mark.parametrize(
    "event,branch,path",
    [
        ("workflow_dispatch", BRANCH, "Helper_Scripts/ci/uat390_391_hosted.py"),
        ("pull_request", BRANCH, "Helper_Scripts/ci/uat390_391_hosted.py"),
        ("push", "dev", "Helper_Scripts/ci/uat390_391_hosted.py"),
        ("push", BRANCH + "-other", "Helper_Scripts/ci/uat390_391_hosted.py"),
        ("push", BRANCH, "apps/tldw-frontend/e2e/workflows/journeys/notes-flashcards.spec.ts"),
        ("push", BRANCH, "backlog/tasks/another-task.md"),
    ],
)
def test_unowned_event_branch_or_path_does_not_select_native_jobs(event, branch, path):
    assert trigger_selected(event, branch, path) is False


def test_only_the_original_owned_push_context_reaches_the_driver():
    driver().require_run_context("push", f"refs/heads/{BRANCH}", "1")


@pytest.mark.parametrize(
    "event,ref,attempt",
    [
        ("workflow_dispatch", f"refs/heads/{BRANCH}", "1"),
        ("pull_request", f"refs/heads/{BRANCH}", "1"),
        ("push", "refs/heads/dev", "1"),
        ("push", f"refs/heads/{BRANCH}-other", "1"),
        ("push", f"refs/heads/{BRANCH}", "2"),
        ("push", f"refs/heads/{BRANCH}", ""),
    ],
)
def test_driver_refuses_unowned_context_and_same_head_retry(event, ref, attempt):
    with pytest.raises(ValueError):
        driver().require_run_context(event, ref, attempt)


@pytest.mark.parametrize("mode,teardown_fails", [("importlib", False), ("workflow", False), ("workflow", True)])
def test_same_driver_plugin_and_collection_share_state(tmp_path, mode, teardown_fails):
    """Exercise the actual sparse path and root config without running app code."""
    source = Path(__file__).with_name("uat390_391_hosted.py")
    sparse = tmp_path / ".uat390-391-diagnostic/Helper_Scripts/ci"
    sparse.mkdir(parents=True)
    target = sparse / source.name
    target.write_bytes(source.read_bytes())
    marker = tmp_path / "identity.json"
    # Keep the real driver file unchanged. Replace only its collected callable,
    # whose builtin fixtures do not resolve PG or start any application process.
    (tmp_path / "conftest.py").write_text(
        "import json, os, sys\nfrom pathlib import Path\nimport uat390_391_hosted as plugin\n"
        "def pytest_collection_modifyitems(items):\n"
        "    item = items[0]\n    collected = item.module\n"
        "    Path(os.environ['PROBE_IDENTITY']).write_text(json.dumps(dict(\n"
        "        plugin=plugin.__name__, collected=collected.__name__,\n"
        "        shared=plugin.STATE is collected.STATE)))\n"
        "    def synthetic(request, tmp_path):\n"
        "        collected.STATE.update(browserQualified=True, sourceCleanBefore=True,\n"
        "            sourceCleanAfter=True, cleanup=[dict(returncode=0, escalated=False, groupGone=True)])\n"
        + f"        collected.STATE.update({compatible_runtime_fields()!r})\n"
        "        def fail_teardown():\n            raise ValueError('deliberate teardown failure')\n"
        "        if os.environ['PROBE_TEARDOWN'] == 'fail':\n"
        "            request.addfinalizer(fail_teardown)\n"
        "    item.obj = synthetic\n"
        "def pytest_sessionfinish(session, exitstatus):\n"
        "    if any(name.startswith('tldw_Server_API.app') for name in sys.modules):\n"
        "        raise RuntimeError('application import escaped the pure probe')\n"
    )
    run = next(
        step["run"]
        for step in workflow()["jobs"]["journeys"]["steps"]
        if step.get("name") == "Original journeys with official provisioning"
    )
    selected = re.search(r"--import-mode=(\w+)", run)
    extra = (
        ["--import-mode=importlib"]
        if mode == "importlib"
        else ([f"--import-mode={selected.group(1)}"] if selected else [])
    )
    env = {key: os.environ[key] for key in ("PATH", "HOME") if key in os.environ}
    env.update(
        PYTHONPATH=str(sparse),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONDONTWRITEBYTECODE="1",
        UAT_REPORT_DIR=str(tmp_path / "capsule"),
        PROBE_IDENTITY=str(marker),
        PROBE_TEARDOWN="fail" if teardown_fails else "pass",
    )
    repo = fixture_source_root()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(repo / "pyproject.toml"),
            f"--rootdir={tmp_path}",
            f"--confcutdir={tmp_path}",
            "-p",
            "no:cacheprovider",
            "-p",
            "uat390_391_hosted",
            *extra,
            str(target) + "::test_controlled_journeys",
            "-q",
            "--tb=no",
        ],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        timeout=20,
        check=False,
    )
    identity = json.loads(marker.read_text())
    capsule = json.loads((tmp_path / "capsule/capsule.json").read_text())
    assert result.returncode == (1 if teardown_fails else 0)
    assert identity["shared"] is (mode != "importlib")
    assert capsule["qualified"] is (mode != "importlib" and not teardown_fails)
    assert capsule["phases"][-1]["outcome"] == ("failed" if teardown_fails else "passed")


def _install_probe_database_modules(monkeypatch, exports):
    """Supply only the probe's fixed first-party DB seams; no SDK is replaced."""
    packages = {}
    for name, value in exports.items():
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            key = ".".join(parts[:index])
            if key not in packages:
                packages[key] = ModuleType(key)
                packages[key].__path__ = []
        if isinstance(value, ModuleType):
            packages[name] = value
        else:
            packages[name].__dict__.update(value)
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(packages[parent], child, module)


def _probe_scope_controls(tmp_path, monkeypatch, *, pg, defect=None, failure=None, note_defect=None, note_failure=None):
    """Run the actual probe with real scope semantics and connection-free stores."""
    path = fixture_source_root() / "tldw_Server_API/app/core/DB_Management/scope_context.py"
    spec = importlib.util.spec_from_file_location("uat390_probe_content_scope", path)
    scope = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, scope)
    spec.loader.exec_module(scope)
    calls = []
    note_row = (
        None
        if note_defect == "missing"
        else {
            "id": "different-note" if note_defect == "wrong-id" else "note-owned",
            "client_id": "2" if note_defect == "wrong-owner" else "1",
        }
    )

    def record(operation, *args):
        calls.append((operation, args, scope.get_scope()))

    def opened(operation, value, *args):
        record(operation, *args)
        return value

    def read(operation, *args):
        record(operation, *args)
        if operation == "media.read" and failure is not None:
            raise failure
        current = scope.get_scope()
        owner = 2 if defect == "wrong-owner" else 1
        visible = not pg or (current is not None and (current.is_admin or current.user_id == owner))
        if not visible or (operation == "media.read" and defect == "missing"):
            return None
        if pg and operation != "media.read" and chacha.client_id != "1":
            return None
        if operation == "note.read":
            if note_failure is not None:
                raise note_failure
            if note_row is None or args[0] != note_row["id"] or (pg and chacha.client_id != note_row["client_id"]):
                return None
            return dict(note_row)
        return {"id": args[-1]}

    def reviews(*, deck_id, status):
        row = read("reviews.read", deck_id, status)
        return [row] if row else []

    def media_details(*, db, media_id):
        row = read("media.read", db, media_id)
        return {"media": row, "latest_version": None, "keywords": []} if row else None

    async def close_pool():
        record("auth.close")

    async def get_pool():
        return opened("auth.open", SimpleNamespace(backend_type="postgresql" if pg else "sqlite", close=close_pool))

    backend_types = SimpleNamespace(
        POSTGRESQL=SimpleNamespace(value="postgresql"), SQLITE=SimpleNamespace(value="sqlite")
    )
    expected = backend_types.POSTGRESQL if pg else backend_types.SQLITE
    media = SimpleNamespace(backend_type=expected, close_connection=lambda: record("media.close"))
    chacha = SimpleNamespace(
        backend_type=expected,
        client_id=None,
        get_note_by_id=lambda identity: read("note.read", identity),
        get_conversation_by_id=lambda identity: read("conversation.read", identity),
        flashcard_store=SimpleNamespace(
            get_flashcard=lambda identity: read("card.read", identity), list_flashcard_review_sessions=reviews
        ),
        close_all_connections=lambda: record("chacha.close"),
    )
    shared = SimpleNamespace(backend_type=backend_types.POSTGRESQL)

    def tenant(user_id, client_id):
        # Mirrors the separately source-bound pure canonicalizer calibration.
        record("chacha.tenant", user_id, client_id)
        return str(user_id)

    def chacha_db(user_id, client_id):
        chacha.client_id = client_id
        return opened("chacha.open", chacha, user_id, client_id)

    exports = {
        "tldw_Server_API.app.core.AuthNZ.database": {"get_db_pool": get_pool},
        "tldw_Server_API.app.core.Character_Chat.chacha_db_provider": {
            "create_and_prepare_chacha_db": chacha_db,
            "tenant_client_id": tenant,
        },
        "tldw_Server_API.app.core.DB_Management.DB_Manager": {
            "validate_postgres_content_backend": lambda: record("content.validate"),
            "get_content_backend_instance": lambda: opened("content.shared", shared if pg else None),
            "create_media_database": lambda identity: opened("media.open", media, identity),
            "shutdown_content_backend": lambda: record("content.close"),
        },
        "tldw_Server_API.app.core.DB_Management.backends.base": {"BackendType": backend_types},
        "tldw_Server_API.app.core.DB_Management.media_db.api": {"get_full_media_details": media_details},
        "tldw_Server_API.app.core.DB_Management.media_db.runtime.factory": {
            "assert_postgres_role_cannot_bypass_rls": lambda backend: record("content.role", backend)
        },
        "tldw_Server_API.app.core.DB_Management.scope_context": scope,
        "tldw_Server_API.app.core.Jobs.manager": {
            "JobManager": lambda: opened("jobs.open", SimpleNamespace(backend="postgres" if pg else "sqlite"))
        },
    }
    _install_probe_database_modules(monkeypatch, exports)
    monkeypatch.setenv("TLDW_CONTENT_DB_BACKEND", "postgresql" if pg else "sqlite")
    evidence = {
        "rowan": {
            "F-SOURCE": {"id": "101"},
            "F-DISTRACTOR": {"id": "102"},
            "qaConversationId": "qa-owned",
            "chatConversationId": "chat-owned",
        },
        "study": {
            "noteId": "note-owned",
            "deck": {"id": 201},
            "savedCards": [{"uuid": f"card-owned-{index}"} for index in range(5)],
        },
    }
    evidence_path, result_path = tmp_path / "probe-input.json", tmp_path / "probe-output.json"
    evidence_path.write_text(json.dumps(evidence))
    return SimpleNamespace(
        driver=driver(),
        scope=scope,
        calls=calls,
        media=media,
        evidence=evidence_path,
        result=result_path,
    )


def test_postgres_probe_uses_real_nonadmin_owner_scope(tmp_path, monkeypatch):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=True)
    runtime.driver.probe_main(runtime.evidence, runtime.result)
    observed = {
        (item.user_id, item.is_admin, tuple(item.org_ids), tuple(item.team_ids), item.session_role)
        for _, _, item in runtime.calls
    }
    assert observed == {(1, False, (), (), None)}
    assert [(args[0] is runtime.media, args[1]) for name, args, _ in runtime.calls if name == "media.read"] == [
        (True, 101),
        (True, 102),
    ]
    assert runtime.scope.get_scope() is None


def test_sqlite_probe_positive_readback_is_unchanged(tmp_path, monkeypatch):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=False)
    runtime.driver.probe_main(runtime.evidence, runtime.result)
    result = json.loads(runtime.result.read_text())
    assert result["positiveIdReadback"] is True
    assert {result[key] for key in ("auth", "media", "notesChatFlashcards", "jobs")} == {"sqlite"}
    assert [(name, args) for name, args, _ in runtime.calls if name.endswith(".read") and name != "media.read"] == [
        ("note.read", ("note-owned",)),
        ("conversation.read", ("qa-owned",)),
        ("conversation.read", ("chat-owned",)),
        *[("card.read", (f"card-owned-{index}",)) for index in range(5)],
        ("reviews.read", (201, "completed")),
    ]


def test_probe_scope_controls_require_the_declared_frozen_pure_source(tmp_path, monkeypatch):
    monkeypatch.setenv("UAT_SOURCE_ROOT", str(tmp_path / "missing-frozen-source"))
    with pytest.raises(FileNotFoundError):
        _probe_scope_controls(tmp_path, monkeypatch, pg=True)


@pytest.mark.parametrize("pg,defect", [(False, "missing"), (True, "missing"), (True, "wrong-owner")])
def test_probe_missing_or_foreign_media_still_refuses_readback(tmp_path, monkeypatch, pg, defect):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg, defect=defect)
    with pytest.raises(ValueError, match="^Ingested media was not present in the declared engine$"):
        runtime.driver.probe_main(runtime.evidence, runtime.result)
    assert not runtime.result.exists()
    assert [name for name, _, _ in runtime.calls if name.endswith(".close")] == [
        "media.close",
        "chacha.close",
        "content.close",
    ]
    assert runtime.scope.get_scope() is None


@pytest.mark.parametrize("pg", [False, True])
def test_probe_restores_prior_scope_and_closes_inside_owner_scope_on_error(tmp_path, monkeypatch, pg):
    failure = RuntimeError("synthetic readback failure")
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg, failure=failure)
    with runtime.scope.scoped_context(user_id=7, org_ids=(8,), team_ids=(9,)) as prior:
        with pytest.raises(RuntimeError) as caught:
            runtime.driver.probe_main(runtime.evidence, runtime.result)
        assert caught.value is failure
        assert runtime.scope.get_scope() is prior
    assert [(name, item.user_id, item.is_admin) for name, _, item in runtime.calls if name.endswith(".close")] == [
        ("media.close", 1, False),
        ("chacha.close", 1, False),
        ("content.close", 1, False),
    ]
    assert not runtime.result.exists()


@pytest.mark.parametrize("pg", [False, True])
def test_probe_restores_prior_scope_after_success(tmp_path, monkeypatch, pg):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg)
    with runtime.scope.scoped_context(user_id=7, org_ids=(8,), team_ids=(9,)) as prior:
        runtime.driver.probe_main(runtime.evidence, runtime.result)
        assert runtime.scope.get_scope() is prior
    assert [(args[0], item.user_id, item.is_admin) for name, args, item in runtime.calls if name == "media.open"] == [
        ("1", 1, False)
    ]
    assert runtime.scope.get_scope() is None


@pytest.mark.parametrize("pg", [False, True])
def test_probe_uses_canonical_note_tenant_not_the_diagnostic_label(tmp_path, monkeypatch, pg):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg)
    runtime.driver.probe_main(runtime.evidence, runtime.result)
    assert [args for name, args, _ in runtime.calls if name == "chacha.tenant"] == [(1, None)]
    assert [args for name, args, _ in runtime.calls if name == "chacha.open"] == [(1, "1")]
    assert [(name, args) for name, args, _ in runtime.calls if name == "note.read"] == [("note.read", ("note-owned",))]
    assert json.loads(runtime.result.read_text())["positiveIdReadback"] is True


@pytest.mark.parametrize(
    "pg,defect", [(True, "wrong-owner"), (True, "wrong-id"), (True, "missing"), (False, "wrong-id"), (False, "missing")]
)
def test_probe_still_rejects_foreign_wrong_id_or_missing_note(tmp_path, monkeypatch, pg, defect):
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg, note_defect=defect)
    with runtime.scope.scoped_context(user_id=7, org_ids=(8,), team_ids=(9,)) as prior:
        with pytest.raises(ValueError, match="^Source Note was not present in the declared engine$"):
            runtime.driver.probe_main(runtime.evidence, runtime.result)
        assert runtime.scope.get_scope() is prior
    assert not runtime.result.exists()
    assert [(name, item.user_id, item.is_admin) for name, _, item in runtime.calls if name.endswith(".close")] == [
        ("media.close", 1, False),
        ("chacha.close", 1, False),
        ("content.close", 1, False),
    ]


@pytest.mark.parametrize("pg", [False, True])
def test_note_read_failure_preserves_exception_and_owner_cleanup(tmp_path, monkeypatch, pg):
    failure = RuntimeError("synthetic note-read failure")
    runtime = _probe_scope_controls(tmp_path, monkeypatch, pg=pg, note_failure=failure)
    with runtime.scope.scoped_context(user_id=7, org_ids=(8,), team_ids=(9,)) as prior:
        with pytest.raises(RuntimeError) as caught:
            runtime.driver.probe_main(runtime.evidence, runtime.result)
        assert caught.value is failure
        assert runtime.scope.get_scope() is prior
    assert not runtime.result.exists()
    assert [(name, item.user_id, item.is_admin) for name, _, item in runtime.calls if name.endswith(".close")] == [
        ("media.close", 1, False),
        ("chacha.close", 1, False),
        ("content.close", 1, False),
    ]
