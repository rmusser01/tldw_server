"""Exercise per-request Jobs libpq option negotiation and cache reuse."""

from contextlib import nullcontext
from urllib.parse import parse_qs, urlsplit

import pytest

from tldw_Server_API.app.core.Jobs import pg_util


@pytest.fixture
def probes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Use a fresh cache and record the options sent to a compatible server."""
    import psycopg

    calls: list[str] = []

    def connect(dsn: str):
        calls.append(_options(dsn))
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr(pg_util, "_NEGOTIATED_OPTIONS_CACHE", {})
    return calls


def _options(dsn: str) -> str:
    return parse_qs(urlsplit(dsn).query)["options"][0]


@pytest.mark.parametrize("first,second", [("reports", "work"), ("work", "reports")])
def test_same_server_keeps_each_requested_search_path(probes: list[str], first: str, second: str) -> None:
    base = "postgresql://reader@db.local/jobs"
    for schema in (first, second, first):
        dsn = f"{base}?options=-c%20search_path%3D{schema}&connect_timeout=3"
        assert _options(pg_util.negotiate_pg_dsn(dsn)) == f"-c search_path={schema}"
    equivalent = f"{base}?connect_timeout=3&options=-c%20search_path={first}"
    assert _options(pg_util.negotiate_pg_dsn(equivalent)) == f"-c search_path={first}"
    assert probes == [f"-c search_path={first}", f"-c search_path={second}"]


def test_generated_timeouts_and_database_targets_are_independent(probes: list[str]) -> None:
    for name, ms in [("a", 75), ("a", 200), ("b", 75), ("a", 75)]:
        dsn = pg_util.negotiate_pg_dsn(f"postgresql://db.local/{name}", statement_timeout_ms=ms)
        assert f"statement_timeout={ms} " in _options(dsn)
    assert len(probes) == 3


def test_downgrade_keeps_callers_timeout_and_reuses_only_its_own_result(
    probes: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def legacy(dsn: str):
        options = _options(dsn)
        probes.append(options)
        if "idle_in_transaction_session_timeout" in options:
            raise RuntimeError("unrecognized configuration parameter")
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", legacy)
    for ms in (41, 62, 41):
        dsn = pg_util.negotiate_pg_dsn("postgresql://db.local/jobs", lock_timeout_ms=ms)
        assert _options(dsn) == f"-c statement_timeout=5000 -c lock_timeout={ms}"
    assert len(probes) == 4


def test_failed_negotiation_is_retried_without_retaining_connection_details(
    probes: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def unavailable(dsn: str):
        probes.append(dsn)
        if len(probes) == 1:
            raise RuntimeError("unrecognized configuration parameter")
        if len(probes) == 2:
            raise ConnectionError("server unavailable")
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", unavailable)
    dsn = "postgresql://reader@db.local/jobs?options=-c%20search_path%3Dfixture_schema"
    for _ in range(3):
        assert _options(pg_util.negotiate_pg_dsn(dsn)) == "-c search_path=fixture_schema"
    assert len(probes) == 3
    assert all(isinstance(key, bytes) and isinstance(value, int)
               for key, value in pg_util._NEGOTIATED_OPTIONS_CACHE.items())


def test_explicit_caller_options_are_never_overwritten_on_guc_error(
    probes: list[str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import psycopg

    def reject_guc(dsn: str):
        probes.append(_options(dsn))
        raise RuntimeError("unrecognized configuration parameter \"custom.guc\"")

    monkeypatch.setattr(psycopg, "connect", reject_guc)
    dsn = "postgresql://reader:secret1@db.local/jobs?options=-c%20search_path%3Dtenant_a%20-c%20custom.guc%3D1"
    result = pg_util.negotiate_pg_dsn(dsn)
    assert _options(result) == "-c search_path=tenant_a -c custom.guc=1"
    # Only the caller's explicit options should have been probed (no generated-timeout fallback)
    assert probes == ["-c search_path=tenant_a -c custom.guc=1"]
    assert pg_util._NEGOTIATED_OPTIONS_CACHE == {}


def test_password_rotation_reuses_negotiated_cache_entry(probes: list[str]) -> None:
    dsn1 = "postgresql://reader:pass-one@db.local/jobs?password=q1"
    dsn2 = "postgresql://reader:pass-two@db.local/jobs?password=q2"
    out1 = pg_util.negotiate_pg_dsn(dsn1)
    out2 = pg_util.negotiate_pg_dsn(dsn2)
    assert "pass-one" in out1 and "pass-two" in out2
    assert len(probes) == 1


@pytest.mark.pg_jobs
def test_real_server_sees_requested_session_settings(jobs_pg_dsn: str) -> None:
    import psycopg

    for timezone in ("UTC", "Europe/London", "UTC"):
        dsn = pg_util.negotiate_pg_dsn(pg_util._replace_options(jobs_pg_dsn, f"-c timezone={timezone}"))
        with psycopg.connect(dsn) as conn:
            assert conn.info.parameter_status("TimeZone") == timezone
