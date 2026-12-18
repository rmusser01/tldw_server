from pathlib import Path


def test_admin_runs_page_routes_to_watchlists_oversight():
    """
    Smoke-test the Admin Runs page wrapper so it delegates to the consolidated
    WatchlistsOversightPage pre-focused on Runs (ADR-141).
    """
    p = Path("apps/tldw-frontend/pages/admin/watchlists-runs.tsx")
    assert p.exists(), "watchlists-runs.tsx not found"
    text = p.read_text(encoding="utf-8")
    assert "@/routes/option-admin-watchlists-runs" in text

    route_file = Path("apps/packages/ui/src/routes/option-admin-watchlists-runs.tsx")
    assert route_file.exists(), "option-admin-watchlists-runs.tsx not found"
    route_text = route_file.read_text(encoding="utf-8")
    assert "WatchlistsOversightPage" in route_text
    assert 'initialView="runs"' in route_text
