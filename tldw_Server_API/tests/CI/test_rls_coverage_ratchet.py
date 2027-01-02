"""New tenant-owned tables must not ship without an RLS policy.

On SQLite each user gets their own database file, so a forgotten
``WHERE user_id = ?`` is harmless. On PostgreSQL every user's rows share one
table and the same query leaks. Today RLS covers a small fraction of the tables
that carry an ownership column, and nothing fails when that fraction shrinks.

This ratchet pins the current set. It may shrink; it may not grow. Covering a
table is expected to make this test tell you to update the baseline.

Runs unconditionally and needs no database -- it is a static scan, because new
tables arrive in pull requests, not in a running cluster.
"""

from pathlib import Path

import pytest
from Helper_Scripts.ci.rls_coverage_ratchet import (
    DEFAULT_BASELINE,
    DEFAULT_EXEMPTIONS,
    OWNERSHIP_COLUMNS,
    CoverageReport,
    RatchetError,
    compare,
    enforce,
    load_baseline,
    load_exemptions,
    scan_source,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _write(sql: str):
    """Write one throwaway .sql file and return the root to scan."""
    import tempfile

    root = Path(tempfile.mkdtemp())
    (root / "schema.sql").write_text(sql)
    return root

APP_ROOT = REPO_ROOT / "tldw_Server_API" / "app"
BASELINE = REPO_ROOT / "Helper_Scripts" / "ci" / "rls_coverage_baseline.txt"


@pytest.fixture(scope="module")
def report() -> CoverageReport:
    return scan_source([APP_ROOT])


def test_no_new_tenant_owned_table_lacks_an_rls_policy(report):
    """The gate. A new uncovered table fails here instead of leaking in prod."""
    baseline = load_baseline(BASELINE)
    exemptions = load_exemptions(DEFAULT_EXEMPTIONS)

    newly_covered = enforce(report, baseline, exemptions)

    if newly_covered:
        listed = ", ".join(sorted(newly_covered))
        pytest.fail(
            f"These tables now have an RLS policy: {listed}. "
            "Remove them from rls_coverage_baseline.txt so the ratchet holds "
            "the new, better position."
        )


def test_scan_finds_the_tables_and_policies_that_exist(report):
    """Guards the scanner itself; a silently empty scan would pass everything."""
    assert len(report.owned_tables) > 100
    assert len(report.policy_tables) > 5
    # Prompt Studio is the reference policy set in the tree.
    assert "prompt_studio_projects" in report.policy_tables


def test_media_original_and_owned_workspace_policies_are_visible(report):
    """Both schema owners must expose all three RLS statements to the scanner."""
    tables = {
        "media_original_enrollments", "media_original_homes", "media_original_log",
        "media_original_receipts", "owned_workspace_changes", "owned_workspace_devices",
        "owned_workspace_items", "owned_workspace_receipts", "owned_workspace_stores",
    }
    assert tables <= report.owned_tables
    assert tables <= report.policy_tables


def test_workspace_startup_receipts_are_covered_without_baseline_exemption(report):
    """Permanent retry tombstones must participate in the standard tenant ratchet."""
    table = "workspace_chat_startup_receipts"
    assert table in report.owned_tables
    assert table in report.policy_tables
    assert table not in load_baseline(BASELINE)
    assert table not in load_exemptions(DEFAULT_EXEMPTIONS)


def test_baseline_only_lists_tables_the_scan_still_finds():
    """A stale baseline entry hides a table that was renamed or dropped."""
    current = scan_source([APP_ROOT])
    stale = load_baseline(BASELINE) - current.owned_tables
    if stale:
        listed = ", ".join(sorted(stale))
        pytest.fail(
            f"Baseline lists tables that no longer carry an ownership column: {listed}. "
            "Remove them from rls_coverage_baseline.txt."
        )


def test_ratchet_rejects_a_newly_uncovered_table():
    """Proves the gate is load-bearing rather than vacuously green."""
    report = CoverageReport(
        owned_tables=frozenset({"already_known", "brand_new_leak"}),
        policy_tables=frozenset(),
    )

    with pytest.raises(RatchetError, match="brand_new_leak"):
        enforce(report, frozenset({"already_known"}))


def test_ratchet_accepts_a_table_that_gained_a_policy():
    report = CoverageReport(
        owned_tables=frozenset({"now_protected"}),
        policy_tables=frozenset({"now_protected"}),
    )

    regressions, improvements = compare(report, frozenset({"now_protected"}))

    assert not regressions
    assert improvements == frozenset({"now_protected"})


def test_ownership_columns_cover_the_conventions_used_in_this_repo():
    for column in ("user_id", "owner_user_id", "client_id", "created_by"):
        assert column in OWNERSHIP_COLUMNS


def test_a_policy_without_enabled_rls_is_not_coverage():
    """A CREATE POLICY on a table with RLS switched off protects nothing.

    The scanner previously counted any policy-shaped text as coverage, so an
    assertion string or a policy created without ENABLE ROW LEVEL SECURITY
    removed a table from the uncovered set while giving no isolation.
    """
    report = scan_source([_write(
        "CREATE TABLE thing (id INT, user_id TEXT);\n"
        "CREATE POLICY thing_iso ON thing USING (true);\n"
    )])

    assert "thing" in report.owned_tables
    assert "thing" not in report.policy_tables
    assert "thing" in report.uncovered


def test_a_policy_with_enabled_rls_is_coverage():
    report = scan_source([_write(
        "CREATE TABLE thing (id INT, user_id TEXT);\n"
        "ALTER TABLE thing ENABLE ROW LEVEL SECURITY;\n"
        "ALTER TABLE thing FORCE ROW LEVEL SECURITY;\n"
        "CREATE POLICY thing_iso ON thing USING (true);\n"
    )])

    assert "thing" in report.policy_tables
    assert "thing" not in report.uncovered


def test_runtime_built_table_names_are_reported_not_ignored():
    """A name composed at runtime cannot be checked, so it must be surfaced."""
    report = scan_source([_write(
        'cur.execute(f"CREATE TABLE {ident(name)} (id INT, user_id TEXT)")\n'
    )])

    assert report.dynamic_table_sites, "a dynamic CREATE TABLE must be reported"


def test_an_unreadable_source_file_fails_instead_of_being_skipped(tmp_path):
    """Partial input must not be able to produce a passing coverage report."""
    root = tmp_path / "src"
    root.mkdir()
    bad = root / "unreadable.sql"
    bad.write_text("CREATE TABLE t (id INT, user_id TEXT);")
    bad.chmod(0o000)
    try:
        with pytest.raises(RatchetError, match="Could not read"):
            scan_source([root])
    finally:
        bad.chmod(0o644)


class TestExemptions:
    """Exemptions are decisions, and a decision without a reason is a guess."""

    def test_every_exemption_carries_a_reason(self) -> None:
        exemptions = load_exemptions(DEFAULT_EXEMPTIONS)
        assert exemptions, "the exemptions file should not be empty"
        for table, reason in exemptions.items():
            assert len(reason) > 40, f"{table} needs a real reason, got {reason!r}"

    def test_a_reasonless_exemption_is_refused(self, tmp_path) -> None:
        path = tmp_path / "exemptions.txt"
        path.write_text("# comment\nsome_table\n", encoding="utf-8")
        with pytest.raises(RatchetError) as exc_info:
            load_exemptions(path)
        assert "no reason" in str(exc_info.value)

    def test_an_unreadable_exemptions_file_fails_loudly(self, tmp_path) -> None:
        """Otherwise a missing file would silently exempt nothing, or everything."""
        with pytest.raises(RatchetError):
            load_exemptions(tmp_path / "does-not-exist.txt")

    def test_exemptions_and_baseline_do_not_overlap(self) -> None:
        """A table listed in both would look like work in progress and a decision."""
        exemptions = set(load_exemptions(DEFAULT_EXEMPTIONS))
        baseline = set(load_baseline(DEFAULT_BASELINE))
        assert not (exemptions & baseline), sorted(exemptions & baseline)

    def test_exempted_table_is_not_reported_as_a_regression(self) -> None:
        """The whole point: an exempted table never fails the guard."""
        report = CoverageReport(
            owned_tables=frozenset({"share_tokens"}), policy_tables=frozenset()
        )
        regressions, _ = compare(
            report, frozenset(), {"share_tokens": "anonymous redemption"}
        )
        assert regressions == frozenset()

    def test_a_table_with_no_exemption_still_fails(self) -> None:
        report = CoverageReport(
            owned_tables=frozenset({"some_new_table"}), policy_tables=frozenset()
        )
        regressions, _ = compare(report, frozenset(), {"share_tokens": "x"})
        assert regressions == frozenset({"some_new_table"})


def test_policy_and_enable_without_force_is_not_owner_safe_coverage():
    report = scan_source([_write(
        "CREATE TABLE owner_bound (id INT, user_id TEXT);\n"
        "CREATE POLICY owner_iso ON owner_bound USING (true);\n"
        "ALTER TABLE owner_bound ENABLE ROW LEVEL SECURITY;\n"
    )])
    assert "owner_bound" in report.uncovered  # nosec B101 - regression assertion


def test_native_accounting_authority_is_explicit_and_does_not_exempt_chat_intents(report):
    """Multi-user accounting and tenant chat intents have different authorities."""
    ledger = "native_chat_quota_reservations"
    intents = "native_chat_quota_intents"
    exemptions = load_exemptions(DEFAULT_EXEMPTIONS)
    assert ledger in report.owned_tables and ledger in exemptions
    assert ledger not in load_baseline(BASELINE)
    assert intents in report.policy_tables and intents not in exemptions


def test_mcp_cross_user_accounting_authority_is_explicit_not_an_rls_baseline_entry(report):
    ledger = "provider_usage_reservations"
    exemptions = load_exemptions(DEFAULT_EXEMPTIONS)
    assert ledger in report.owned_tables and ledger in exemptions
    assert ledger not in load_baseline(BASELINE)
    assert "ADR-087" in exemptions[ledger]


_HELPER_POLICY_MODULE = '''
def build():
    stmts = []

    def add(sql):
        stmts.append(sql)

    def add_tenant_policy(table, predicate):
        add(f"ALTER TABLE IF EXISTS {table} ENABLE ROW LEVEL SECURITY;")
        add(f"ALTER TABLE IF EXISTS {table} FORCE ROW LEVEL SECURITY;")
        add(f"CREATE POLICY {table}_tenant_isolation ON {table} USING ({predicate});")

    def add_policy_only(table):
        add(f"CREATE POLICY {table}_iso ON {table} USING (true);")

    add_tenant_policy("t_direct", "client_id = 'x'")
    for table in ("t_x", "t_y"):
        add_tenant_policy(table, "client_id = 'x'")
    owners = {"t_dict": "client_id = 'x'"}
    for table, predicate in owners.items():
        add_tenant_policy(table, predicate)
    names = ("t_named",)
    for table in names:
        add_tenant_policy(table=table, predicate="client_id = 'x'")
    for table in ("t_inline",):
        add(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        add(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        add(f"CREATE POLICY {table}_iso ON {table} USING (true)")
    add_policy_only("t_unforced")
    return stmts
'''

_HELPER_POLICY_TABLES = ("t_direct", "t_x", "t_y", "t_dict", "t_named", "t_inline", "t_unforced")


def test_policies_built_by_helper_calls_and_loops_are_coverage(tmp_path):
    """Seeded self-test: a regex over source text cannot see these policies.

    ``add_tenant_policy("t", ...)`` and ``for table in (...)`` build the DDL from
    f-string placeholders, so the table name never appears next to CREATE
    POLICY. The scanner has to resolve them through the AST, or every table
    protected this way reads as uncovered and can never leave the baseline.
    """
    (tmp_path / "schema.sql").write_text("".join(
        f"CREATE TABLE {table} (id INT, client_id TEXT);\n" for table in _HELPER_POLICY_TABLES
    ))
    (tmp_path / "policies.py").write_text(_HELPER_POLICY_MODULE)

    report = scan_source([tmp_path])

    for table in ("t_direct", "t_x", "t_y", "t_dict", "t_named", "t_inline"):
        assert table in report.policy_tables, table  # nosec B101 - regression assertion
    # A helper that never enables and forces RLS is still not coverage.
    assert "t_unforced" in report.uncovered  # nosec B101 - regression assertion


def test_an_unresolvable_helper_argument_is_not_coverage(tmp_path):
    """A table name computed at runtime cannot be credited with a policy."""
    (tmp_path / "schema.sql").write_text("CREATE TABLE t_runtime (id INT, client_id TEXT);\n")
    (tmp_path / "policies.py").write_text(
        _HELPER_POLICY_MODULE + "\n\ndef runtime(name):\n    add_tenant_policy(name.lower(), 'x')\n"
    )

    report = scan_source([tmp_path])

    assert "t_runtime" in report.uncovered  # nosec B101 - regression assertion


def test_scanner_resolves_tuple_unpack_genexp_prefix_comp_and_helper_iterables(tmp_path):
    """Static DDL idioms used by production PG schema modules earn coverage; runtime ones do not."""
    tables = (
        "t_unpack_a",
        "t_unpack_b",
        "t_gen_a",
        "t_gen_b",
        "pfx_one",
        "pfx_two",
        "t_helper_a",
        "t_helper_b",
        "t_dynamic_skip",
    )
    (tmp_path / "schema.sql").write_text(
        "".join(f"CREATE TABLE {t} (id INT, owner_id TEXT);\n" for t in tables)
    )
    (tmp_path / "policies.py").write_text(
        '''
PFX_TABLES = tuple("pfx_" + suffix for suffix in ("one", "two"))
HELPER_TABLES = ("t_helper_a", "t_helper_b")


def _protect(ddl, names):
    for table in names:
        ddl.extend((
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
            f"CREATE POLICY p ON {table} USING (owner_id = current_setting('app.current_user_id', true))",
        ))
    return ddl


def build(runtime_names):
    out = []
    for table, col in (("t_unpack_a", "owner_id"), ("t_unpack_b", "owner_id")):
        out.append(f"ALTER TABLE public.{table} ENABLE ROW LEVEL SECURITY")
        out.append(f"ALTER TABLE public.{table} FORCE ROW LEVEL SECURITY")
        out.append(f"CREATE POLICY p ON public.{table} USING ({col} = 'x')")
    gen_tables = ("t_gen_a", "t_gen_b")
    out.extend(
        stmt
        for table in gen_tables
        for stmt in (
            f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY",
            f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY",
            f"CREATE POLICY p ON {table} USING (owner_id = 'x')",
        )
    )
    for table in PFX_TABLES:
        out.append(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        out.append(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        out.append(f"CREATE POLICY p ON {table} USING (owner_id = 'x')")
    _protect(out, HELPER_TABLES)
    _protect(out, runtime_names)
    return out
'''
    )

    report = scan_source([tmp_path])

    for covered in ("t_unpack_a", "t_unpack_b", "t_gen_a", "t_gen_b", "pfx_one", "pfx_two", "t_helper_a", "t_helper_b"):
        assert covered in report.policy_tables, covered  # nosec B101
    assert "t_dynamic_skip" in report.uncovered  # nosec B101


def test_watchlist_defaults_and_exchanged_pg_tables_are_covered(report):
    """Tables with enforced PG policies must resolve as covered without baseline entries."""
    baseline = load_baseline(BASELINE)
    for table in (
        "watchlist_defaults",
        "media_original_homes",
        "owned_workspace_stores",
        "research_chat_devices",
        "research_quick_note_links",
        "research_source_heads",
        "research_studio_files",
    ):
        assert table in report.policy_tables, table  # nosec B101
        assert table not in baseline, table  # nosec B101
