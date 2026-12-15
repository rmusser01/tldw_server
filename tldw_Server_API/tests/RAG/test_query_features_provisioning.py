"""Cold router imports and resource policy without locally installed corpora."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _check_cold_router(empty_data_dir: str, allow: bool) -> None:
    from unittest.mock import patch

    import nltk

    nltk.data.path[:] = [empty_data_dir]
    with patch.object(nltk, "download", return_value=False) as download, patch.object(
        nltk.data, "find", wraps=nltk.data.find
    ) as find:
        from tldw_Server_API.app.api.v1.endpoints.rag_unified import router
        from tldw_Server_API.app.core.RAG.rag_service import query_features as features

        assert any(route.path == "/api/v1/rag/search" for route in router.routes)
        assert not features.is_test_mode()
        assert not [c for c in find.call_args_list if any(s in c.args[0] for s in ("stopwords", "wordnet", "punkt"))]
        download.assert_not_called()
        for _ in range(2):
            analyzer = features.QueryAnalyzer()
            assert "comets" in analyzer.analyze_query("Where do comets originate?").key_terms
            assert features.QueryRewriter()._get_synonyms("comet") == []
        resources = [call.args[0] for call in download.call_args_list]
        punkt = "punkt_tab" if hasattr(nltk.tokenize, "PunktTokenizer") else "punkt"
        assert sorted(resources) == (sorted([punkt, "wordnet", "stopwords"]) if allow else [])

        def provision(resource: str, quiet: bool = True) -> bool:
            assert resource == "stopwords"
            dest = Path(empty_data_dir) / "corpora" / resource
            dest.mkdir(parents=True)
            (dest / "english").write_text("comets\n", encoding="utf-8")
            return True

        features._has_stopwords.cache_clear()
        download.reset_mock()
        download.side_effect = provision
        if not allow:
            provision("stopwords")
        assert features.QueryAnalyzer().stop_words == {"comets"}
        assert download.call_count == int(allow)


@pytest.mark.parametrize("allow", [False, True])
def test_cold_router_and_first_query_do_not_require_resource_downloads(tmp_path, allow):
    env = os.environ.copy()
    for key in ("ALLOW_NLTK_DOWNLOADS", "DISABLE_NLTK_DOWNLOADS", "PYTEST_CURRENT_TEST", "TEST_MODE", "TLDW_TEST_MODE"):
        env.pop(key, None)
    if allow:
        env["ALLOW_NLTK_DOWNLOADS"] = "1"
    repo = Path(__file__).resolve().parents[3]
    code = (
        "from tldw_Server_API.tests.RAG.test_query_features_provisioning import _check_cold_router;"
        "import sys; _check_cold_router(sys.argv[1], sys.argv[2] == '1')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path), str(int(allow))],
        env=env,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr[-2200:]
