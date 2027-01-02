"""Offline safety and public-API contracts for the political PDF evaluation CLI."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pymupdf
import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def runner_module():
    if sys.platform == "win32":
        pytest.skip("Political PDF CLI requires Unix fcntl locking and O_NOFOLLOW; native Windows is unsupported")
    return importlib.import_module("Helper_Scripts.Evals.run_political_pdf_eval")


@pytest.fixture
def config_file(tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_TEST_KEY", "offline-auth-secret")
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "The commission proposes keeping the regional offices.")
    pdf = document.tobytes()
    source = tmp_path / "source.pdf"
    source.write_bytes(pdf)
    page_hash = hashlib.sha256(page.get_text().encode()).hexdigest()
    document.close()
    digest = hashlib.sha256(pdf).hexdigest()
    fixture = tmp_path / "cases.json"
    fixture.write_text(json.dumps({"schema_version": 1, "source_sha256": digest, "pdf_pages": 1,
        "cases": [{"id": "R01", "question": "Which offices are proposed?", "source_pages": [
            {"pdf_page": 1, "printed_page": "1", "extracted_page_sha256": page_hash}],
            "expected_source_facts": ["Do not put these expected facts into the prompt."],
            "human_review": {"status": "pending", "decision": None}}]}))
    config = {"schema_version": 1, "api": {"base_url": "http://127.0.0.1:8000", "api_key_env": "EVAL_TEST_KEY"},
        "source": {"path": str(source), "sha256": digest, "pdf_pages": 1, "media_id": 7},
        "cases": str(fixture), "workspace_id": "ws", "retrieval": {"modes": ["text"], "top_k": 3, "hybrid_alpha": 0.5},
        "models": [{"key": "test", "provider": "openai", "model": "test-model", "max_tokens": 1000}],
        "qa": {"contexts": ["reference_pages", "retrieved"], "retrieval_mode": "text"},
        "summary": {"sections": [{"source_id": "source-7", "node_id": "chapter", "navigation_version": "v1"}], "max_tokens": 1000}}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_plan_is_offline_and_verifies_source_pages(runner_module, config_file):
    plan = runner_module.load_plan(config_file)
    assert plan["cases"][0]["id"] == "R01"
    assert plan["checks"]["page_fingerprints_match"] is True
    assert plan["paid_operations"]["qa"] == 2


@pytest.mark.parametrize("page,errors,mode,expected", [
    (1, [], "text", 0),
    (None, [], "text", 1),
    (1, ["Index unavailable"], "text", 1),
    (1, [], "hybrid", 1),
])
def test_offline_page_gate_requires_complete_first_search(runner_module, config_file, tmp_path, page, errors, mode, expected):
    """A successful HTTP response alone cannot pass a retrieval regression."""
    def server(**kwargs):
        return httpx.Response(200, json={"documents": [
            {"content": "Regional offices", "metadata": {"media_id": 7, "page_number": page}}
        ], "errors": errors})

    directory = tmp_path / "run"
    with runner_module.Runner(runner_module.load_plan(config_file), directory, fetch=server) as run:
        run.retrieve(run.plan["cases"][0], "text")
    args = ["report", "--run-dir", str(directory)]
    assert runner_module.main(args) == 0
    assert runner_module.main([*args, "--require-pages", mode]) == expected
    assert runner_module.main([*args, "--require-pages", mode, "--require-pages", "vector"]) == 1


@pytest.mark.parametrize("field,value", [("api_key", "secret"), ("headers", {"Authorization": "secret"})])
def test_config_rejects_embedded_credentials(runner_module, config_file, field, value):
    config = json.loads(config_file.read_text())
    config["api"][field] = value
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        runner_module.load_plan(config_file)


def test_unknown_paid_outcome_never_automatically_repeats(runner_module, config_file, tmp_path, monkeypatch):
    monkeypatch.setenv("EVAL_TEST_KEY", "super-secret")
    calls = []

    def interrupted(**kwargs):
        calls.append(kwargs)
        raise httpx.ReadTimeout("server echoed super-secret")

    plan = runner_module.load_plan(config_file)
    directory = tmp_path / "run"
    with runner_module.Runner(plan, directory, fetch=interrupted) as run:
        first = run.request("qa-test", "qa", "POST", "/api/v1/chat/completions", body={"model": "test"})
        assert first["outcome"] == "unknown"
    with runner_module.Runner(plan, directory, fetch=interrupted, resume=True) as run:
        with pytest.raises(runner_module.UnsafeResume):
            run.request("qa-test", "qa", "POST", "/api/v1/chat/completions", body={"model": "test"})
    assert len(calls) == 1
    assert "super-secret" not in "".join(p.read_text() for p in directory.rglob("*.json*"))


def test_explicit_retry_retains_first_failure_and_resume_reuses_success(runner_module, config_file, tmp_path):
    calls = []

    def responses(**kwargs):
        calls.append(kwargs)
        return httpx.Response(500 if len(calls) == 1 else 200, json={"attempt": len(calls)})

    plan = runner_module.load_plan(config_file)
    directory = tmp_path / "run"
    with runner_module.Runner(plan, directory, fetch=responses) as run:
        assert run.request("op", "qa", "POST", "/chat")["outcome"] == "failed"
    with runner_module.Runner(plan, directory, fetch=responses, resume=True, retry_operations={"op"}) as run:
        assert run.request("op", "qa", "POST", "/chat")["attempt"] == 2
    with runner_module.Runner(plan, directory, fetch=responses, resume=True) as run:
        assert run.body(run.request("op", "qa", "POST", "/chat")) == {"attempt": 2}
    assert len(calls) == 2
    events = [json.loads(line) for line in (directory / "attempts.jsonl").read_text().splitlines()]
    assert [event["outcome"] for event in events if event["event"] == "finished"] == ["failed", "completed"]


def test_started_request_and_identity_drift_block_resume(runner_module, config_file, tmp_path):
    plan = runner_module.load_plan(config_file)
    directory = tmp_path / "run"
    with runner_module.Runner(plan, directory, fetch=lambda **_:
        None) as run:
        run.append({"schema_version": 1, "event": "started", "operation_id": "op", "attempt": 1, "stage": "qa"})
    with runner_module.Runner(plan, directory, resume=True) as run:
        with pytest.raises(runner_module.UnsafeResume):
            run.request("op", "qa", "POST", "/chat")
    changed = dict(plan, git_sha="different")
    with pytest.raises(ValueError, match="identity"):
        with runner_module.Runner(changed, directory, resume=True):
            pass


def test_concurrent_runner_cannot_duplicate_dispatch(runner_module, config_file, tmp_path):
    plan = runner_module.load_plan(config_file)
    with runner_module.Runner(plan, tmp_path / "run"):
        with pytest.raises(runner_module.UnsafeResume):
            with runner_module.Runner(plan, tmp_path / "run", resume=True):
                pass


@pytest.mark.parametrize(("stages", "mode", "ready", "can_search"), [
    (["retrieval", "qa"], "hybrid", False, False),
    (["qa"], "hybrid", False, False),
    (["retrieval"], "vector", False, False),
    (["retrieval"], "vector", True, True),
    (["retrieval"], "text", False, True),
])
def test_eval_checks_target_index_before_search_or_paid_qa(
    runner_module, config_file, tmp_path, stages, mode, ready, can_search,
):
    """Another ready document cannot satisfy a pending PDF's vector prerequisite."""
    config = json.loads(config_file.read_text())
    config["retrieval"]["modes"] = [mode]
    config["qa"]["retrieval_mode"] = mode
    config_file.write_text(json.dumps(config))
    posts = []

    def server(**kwargs):
        path = urlsplit(kwargs["url"]).path
        if path.endswith("/file"):
            return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes())
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "available": True, "navigation_version": "v1",
                                             "nodes": [{"id": "chapter"}]})
        if path == "/api/v1/workspaces/ws/sources/status":
            return httpx.Response(200, json={"workspace_id": "ws", "sources": [
                {"media_id": 8, "readiness": {"vector_ready": True}},
                {"media_id": 7, "readiness": {"vector_ready": ready}},
            ]})
        posts.append(path)
        return httpx.Response(200, json={"results": []})

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        results = run.execute(stages)
    assert posts == (["/api/v1/rag/search"] if can_search else [])
    if not can_search:
        assert results[-1]["operation_id"] == "source-vector-readiness"
        assert results[-1]["outcome"] == "failed"
        assert results[-1]["checks"]["vector_ready"] is False


@pytest.mark.parametrize("provider,budget", [("openai", 1000), ("deepseek", 128000)])
def test_reference_and_retrieved_qa_preserve_public_responses(runner_module, config_file, tmp_path, provider, budget):
    config = json.loads(config_file.read_text())
    config["models"][0].update(provider=provider, max_tokens=budget)
    config_file.write_text(json.dumps(config))
    calls = []

    def server(**kwargs):
        calls.append(kwargs)
        path = kwargs["url"].split(":8000")[1]
        if path.endswith("/file"):
            return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes(), headers={"content-type": "application/pdf"})
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "available": True, "navigation_version": "v1", "nodes": [{"id": "chapter"}]})
        if path == "/api/v1/rag/search":
            assert kwargs["json"]["include_media_ids"] == [7]
            assert kwargs["json"]["enable_generation"] is False
            return httpx.Response(200, json={"results": [{"content": "The regional offices.", "metadata": {"media_id": 7, "page_number": 1}}], "errors": []})
        assert path == "/api/v1/chat/completions"
        assert "expected facts" not in json.dumps(kwargs["json"])
        assert kwargs["json"]["api_provider"] == provider
        assert kwargs["json"]["max_tokens"] == budget
        assert kwargs["json"]["save_to_db"] is False
        content = '{"summary":"Regional offices.","evidence":[{"claim":"Keep offices","source_span_ids":["P1"]}]}'
        return httpx.Response(200, json={"model": "returned-model", "choices": [{"finish_reason": "stop", "message": {"content": content}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        results = run.execute(["source", "retrieval", "qa"])
    qa = [row for row in results if row["stage"] == "qa"]
    assert len(qa) == 2
    assert all(row["checks"]["citation_ids_valid"] for row in qa)
    assert all(row["checks"]["usage_available"] for row in qa)
    assert len([call for call in calls if call["url"].endswith("chat/completions")]) == 2
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report
    report = write_report(tmp_path / "run")
    assert len([row for row in report["operations"] if row["stage"] == "qa"]) == 2


@pytest.mark.parametrize("content,finish_reason", [("{broken", "stop"), ('{"summary":"Partial","evidence":[]}', "length")])
def test_bad_outputs_retained_without_claiming_success(runner_module, content, finish_reason):
    checks = runner_module.completion_checks({"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}, [{"id": "P1"}])
    assert checks["structured_output_valid"] is False
    assert checks["usage_available"] is False


def test_summary_resume_polls_known_job_without_new_paid_submission(runner_module, config_file, tmp_path):
    plan = runner_module.load_plan(config_file)
    directory = tmp_path / "run"
    submissions = []
    artifact = {"id": "summary-1", "status": "failed", "content": "Retained first portion", "version_metadata": {
        "workspaceClient": {"data": {"sectionAnalysis": {"sections": [{"status": "failed", "batches": [
            {"status": "completed", "evidence": []}, {"status": "failed"}]}]}}}}}

    def server(**kwargs):
        if kwargs["method"] == "POST":
            submissions.append(kwargs)
            return httpx.Response(202, json={"job_id": 12, "artifact_id": "summary-1", "status": "queued"})
        if kwargs["url"].endswith("/outputs/12"):
            return httpx.Response(200, json={"job_id": 12, "artifact_id": "summary-1", "status": "failed", "artifact": artifact})
        return httpx.Response(200, json=[artifact])

    with runner_module.Runner(plan, directory, fetch=server) as run:
        run.request("summary:test:submit", "summary", "POST", "/api/v1/workspaces/ws/outputs", body={})
    with runner_module.Runner(plan, directory, fetch=server, resume=True) as run:
        result = run.summarize(plan["config"]["models"][0])
    assert len(submissions) == 1
    assert result["checks"]["job_status"] == "failed"
    assert result["checks"]["completed_portions"] == 1
    assert result["checks"]["failed_portions"] == 1
    assert result["checks"]["artifact_readback_matches"] is True
    assert result["checks"]["usage_available"] is False


@pytest.mark.parametrize("mode", ["complete", "withheld", "unlinked", "empty"])
def test_pack_requires_linked_offline_chapters_even_when_the_manifest_is_valid(runner_module, tmp_path, mode):
    artifact = {"data": {"sectionAnalysis": {"sections": [{"status": "completed"}]}}}
    workspace = {"workspace": {"snapshot": {"generatedArtifacts": [{}, artifact]}}}
    chapter = "artifact-2-section-1.html"
    files = {
        "workspace.json": json.dumps(workspace).encode(), "notes.json": b"[]", "chatbook.zip": b"nested",
        "offline/sources/media-7.pdf": b"source",
        "offline/reports/artifact-2.html": (
            f'<a href="{chapter}">Chapter</a>'.encode() if mode in {"complete", "empty"} else b"Withheld"
        ),
    }
    if mode != "withheld":
        files[f"offline/reports/{chapter}"] = b"" if mode == "empty" else b"Chapter"
    manifest = {"format": "tldw.complete-research-pack", "schemaVersion": 1, "files": [
        {"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for path, data in files.items()
    ]}
    pack = tmp_path / "review.zip"
    with zipfile.ZipFile(pack, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr("research-pack.json", json.dumps(manifest))
    checks = runner_module.pack_checks(pack, hashlib.sha256(b"source").hexdigest())
    assert checks["passed"] is (mode == "complete")
    assert checks["expected_offline_sections"] == 1
    assert checks["linked_offline_sections"] == int(mode == "complete")


def test_pack_hashes_and_original_source_are_verified(runner_module, tmp_path):
    files = {"workspace.json": b"{}", "notes.json": b"[]", "chatbook.zip": b"nested", "offline/sources/media-7.pdf": b"source"}
    manifest = {"format": "tldw.complete-research-pack", "schemaVersion": 1, "sourceWorkspaceId": "ws", "mediaIds": ["7"], "noteIds": [],
        "files": [{"path": path, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()} for path, data in files.items()]}
    pack = tmp_path / "pack.zip"
    with zipfile.ZipFile(pack, "w") as archive:
        for path, data in files.items():
            archive.writestr(path, data)
        archive.writestr("research-pack.json", json.dumps(manifest))
    checks = runner_module.pack_checks(pack, hashlib.sha256(b"source").hexdigest())
    assert checks["verified_file_count"] == 4
    assert checks["original_sha256_matches"] is True
    with zipfile.ZipFile(pack, "a") as archive:
        archive.writestr("../escape", "bad")
    with pytest.raises(ValueError):
        runner_module.pack_checks(pack, hashlib.sha256(b"source").hexdigest())


def test_retrieval_page_coverage_does_not_hide_foreign_scope_or_wide_range(runner_module):
    case = {"source_pages": [{"pdf_page": 7}, {"pdf_page": 8}]}
    body = {"results": [{"content": "Text", "metadata": {"media_id": 8, "page_start": 1, "page_end": 20}}]}
    checks = runner_module.retrieval_checks(body, case, 7, 22)
    assert checks["covered_pages"] == []
    assert checks["source_scope_valid"] is False
    body["results"][0]["metadata"]["media_id"] = 7
    checks = runner_module.retrieval_checks(body, case, 7, 22)
    assert checks["covered_pages"] == [7, 8]
    assert checks["overbroad_ranges"] == [[1, 20]]


def test_failed_check_keeps_raw_response_and_error_diagnostic(runner_module, config_file, tmp_path):
    def broken_check(_):
        raise ValueError("Cannot parse returned shape")

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=lambda **_:
        httpx.Response(200, json={"raw": "failed output"})) as run:
        result = run.request("malformed", "qa", "POST", "/chat", checks=broken_check)
        assert result["outcome"] == "failed"
        assert run.body(result) == {"raw": "failed output"}
        assert result["checks"]["error_type"] == "ValueError"


def test_resume_rejects_unsafe_or_corrupt_journal(runner_module, config_file, tmp_path):
    plan = runner_module.load_plan(config_file)
    directory = tmp_path / "run"
    with runner_module.Runner(plan, directory):
        pass
    (directory / "attempts.jsonl").write_text(json.dumps({"schema_version": 1, "operation_id": "op", "attempt": 1, "stage": "qa", "event": "finished", "outcome": "completed", "response_path": "../private.json"}) + "\n")
    with pytest.raises(ValueError):
        with runner_module.Runner(plan, directory, resume=True):
            pass


def test_retrieval_uses_current_public_request_schema(runner_module, config_file, tmp_path):
    from tldw_Server_API.app.core.RAG.rag_schemas_unified import UnifiedRAGRequest

    def public_schema(**kwargs):
        parsed = UnifiedRAGRequest.model_validate(kwargs["json"])
        assert parsed.fts_level == "chunk"
        assert parsed.enable_text_late_chunking is False
        return httpx.Response(200, json={"mode": parsed.search_mode, "results": []})

    plan = runner_module.load_plan(config_file)
    with runner_module.Runner(plan, tmp_path / "run", fetch=public_schema) as run:
        result = run.retrieve(plan["cases"][0], "text")
        assert result["outcome"] == "completed"
        assert run.body(result)["mode"] == "fts"


def test_summary_can_adopt_verified_existing_job_without_post(runner_module, config_file, tmp_path):
    config = json.loads(config_file.read_text())
    config["summary"]["job_ids"] = {"test": 99}
    config_file.write_text(json.dumps(config))
    artifact = {"id": "summary-99", "artifact_type": "summary", "status": "failed", "content": "First output", "producer_metadata": {"settings": {
        "provider": "openai", "model": "test-model", "max_tokens": 1000, "sections": config["summary"]["sections"]}}}

    def server(**kwargs):
        assert kwargs["method"] == "GET"
        if kwargs["url"].endswith("/outputs/99"):
            return httpx.Response(200, json={"job_id": 99, "artifact_id": "summary-99", "status": "failed", "artifact": artifact})
        return httpx.Response(200, json=[artifact])

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        result = run.summarize(run.config["models"][0])
        assert result["checks"]["adopted_job"] is True
        assert result["checks"]["job_status"] == "failed"


def test_summary_pending_status_is_journaled_without_a_success_claim(runner_module, config_file, tmp_path, monkeypatch):
    config = json.loads(config_file.read_text())
    config["summary"]["wait_seconds"] = 60
    config_file.write_text(json.dumps(config))
    elapsed = [0]

    def sleep(seconds):
        elapsed[0] += seconds

    monkeypatch.setattr(runner_module, "time", SimpleNamespace(monotonic=lambda: elapsed[0], sleep=sleep))
    def server(**kwargs):
        if kwargs["method"] == "POST":
            return httpx.Response(202, json={"job_id": 12, "artifact_id": "summary-1", "status": "queued"})
        return httpx.Response(200, json={"job_id": 12, "artifact_id": "summary-1", "status": "processing"})
    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        result = run.summarize(run.config["models"][0])
        assert result["outcome"] == "pending"
        assert run.events[-1]["outcome"] == "pending"


@pytest.mark.parametrize("wait_seconds,expected_sleeps", [(20, [15, 5]), (4, [4])])
def test_summary_poll_cadence_is_bounded_by_deadline_and_resume_keeps_job(
    runner_module, config_file, tmp_path, monkeypatch, wait_seconds, expected_sleeps
):
    config = json.loads(config_file.read_text())
    config["summary"]["wait_seconds"] = wait_seconds
    config_file.write_text(json.dumps(config))
    elapsed, sleeps, methods = [0], [], []

    def sleep(seconds):
        sleeps.append(seconds)
        elapsed[0] += seconds

    def server(**kwargs):
        methods.append(kwargs["method"])
        if kwargs["method"] == "POST":
            return httpx.Response(202, json={"job_id": 12, "artifact_id": "summary-1", "status": "queued"})
        assert kwargs["url"].endswith("/outputs/12")
        return httpx.Response(200, json={"job_id": 12, "artifact_id": "summary-1", "status": "processing"})

    monkeypatch.setattr(runner_module, "time", SimpleNamespace(monotonic=lambda: elapsed[0], sleep=sleep))
    plan, directory = runner_module.load_plan(config_file), tmp_path / "run"
    for resume in (False, True):
        with runner_module.Runner(plan, directory, fetch=server, resume=resume) as run:
            result = run.summarize(run.config["models"][0])
            assert result["outcome"] == "pending"
    assert sleeps == expected_sleeps * 2
    assert elapsed[0] == wait_seconds * 2
    assert methods.count("POST") == 1
    assert methods.count("GET") == (len(expected_sleeps) + 1) * 2


def test_summary_exact_spans_detect_tampered_quotes_and_missing_coverage(runner_module):
    section = {"node_id": "chapter", "media_id": 7, "start_char": 10, "end_char": 16, "status": "completed", "batches": [
        {"start_char": 10, "end_char": 16, "status": "completed", "evidence": [{"start_char": 10, "end_char": 16, "quote": "Source"}]}]}
    content = {"node_id": "chapter", "media_id": 7, "resolved_start_char": 10, "resolved_end_char": 16, "content": "Source", "coverage_status": "exact"}
    assert runner_module.section_spans_valid([section], {"chapter": content}, 7)
    section["batches"][0]["evidence"][0]["quote"] = "Invented"
    assert not runner_module.section_spans_valid([section], {"chapter": content}, 7)
    section["batches"] = []
    assert not runner_module.section_spans_valid([section], {"chapter": content}, 7)


def test_output_symlink_is_not_followed(runner_module, config_file, tmp_path):
    outside = tmp_path / "outside.jsonl"
    outside.write_text("unchanged")
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "attempts.jsonl").symlink_to(outside)
    with pytest.raises(ValueError):
        with runner_module.Runner(runner_module.load_plan(config_file), directory):
            pass
    assert outside.read_text() == "unchanged"


def test_http_client_call_matches_actual_response_adapter(runner_module, config_file, tmp_path):
    from tldw_Server_API.app.core import http_client

    def adapter_contract(**kwargs):
        inspect.signature(http_client.HttpxAdapter.request).bind(None, **kwargs)
        assert kwargs["retry"].attempts == 1
        assert kwargs["allow_redirects"] is False
        return httpx.Response(200, json={"ok": True})

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=adapter_contract) as run:
        result = run.request("real-adapter-contract", "source", "GET", "/api/v1/health")
        assert result["outcome"] == "completed"


@pytest.mark.parametrize(("cite_second", "disposition"), [
    (False, "available"), (True, "available"), (True, "synthesis_failed"),
    (True, "stopped_before_overview"), (True, "attempt_unconfirmed"), (True, "different_job"),
])
def test_complete_summary_checks_overview_scope_and_exact_evidence(runner_module, config_file, tmp_path, cite_second, disposition):
    config = json.loads(config_file.read_text())
    config["summary"]["sections"].append({"source_id": "source-7", "node_id": "financial", "navigation_version": "v1"})
    config_file.write_text(json.dumps(config))
    sections = []
    sources = {}
    for selection, title, start, quote, evidence_id in [
        (config["summary"]["sections"][0], "First chapter", 0, "Source", "E1.1.1"),
        (config["summary"]["sections"][1], "Financial agencies", 6, "Other source", "E2.1.1"),
    ]:
        end = start + len(quote)
        sections.append({**selection, "title": title, "media_id": 7,
            "start_char": start, "end_char": end, "status": "completed", "batches": [
                {"start_char": start, "end_char": end, "status": "completed", "evidence": [
                    {"id": evidence_id, "start_char": start, "end_char": end, "quote": quote}]}]})
        sources[selection["node_id"]] = {"node_id": selection["node_id"], "navigation_version": "v1", "media_id": 7,
            "resolved_start_char": start, "resolved_end_char": end, "content": quote, "coverage_status": "exact"}
    first = "Offices should stay open [E1.1.1]."
    second = " Agencies propose new rules [E2.1.1]."
    analysis = {"sections": sections, "synthesis": first + (second if cite_second else ""),
        "overview_coverage": {"complete": True, "cited_sections": 2}}
    if disposition == "stopped_before_overview":
        analysis["stopped_error_code"] = "output_truncated"
    if disposition == "synthesis_failed":
        analysis["synthesis_error"] = "The new draft used an unknown evidence reference."
    artifact = {"id": "summary-1", "artifact_type": "summary", "status": "complete",
        "producer_metadata": {"job_id": 13 if disposition == "different_job" else 12},
        "content": f"{analysis['synthesis']}\n\n## Financial agencies\n{second.strip()}",
        "version_metadata": {"workspaceClient": {"data": {"sectionAnalysis": analysis}}}}

    def server(**kwargs):
        path = kwargs["url"]
        if kwargs["method"] == "POST":
            return httpx.Response(202, json={"job_id": 12, "artifact_id": "summary-1", "status": "queued"})
        if "/outputs/12" in path:
            job_status = "cancelled" if disposition == "attempt_unconfirmed" else "completed"
            return httpx.Response(200, json={"job_id": 12, "artifact_id": "summary-1", "status": job_status, "artifact": artifact})
        for node_id, source in sources.items():
            if f"/navigation/{node_id}/content" in path:
                return httpx.Response(200, json=source)
        return httpx.Response(200, json=[artifact])

    passed = cite_second and disposition == "available"
    outcome = "completed" if passed else "failed"
    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        result = run.summarize(run.config["models"][0])
        assert result["outcome"] == outcome
        assert result["checks"]["structural_passed"] is passed
        assert result["checks"]["overview_attempt_status"] == disposition
        assert result["checks"]["overview_coverage"]["complete"] is cite_second
        assert result["checks"]["completed_sections"] == 2
        assert result["checks"]["artifact_readback_matches"] is True
        assert result["checks"]["evidence_spans_valid"] is True
        assert result["checks"]["selected_scope_valid"] is True
        assert result["checks"]["job_elapsed_seconds"] >= 0
        assert run.body(result)["artifact"] == artifact
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report
    report = write_report(tmp_path / "run")
    assert next(row for row in report["operations"] if row["stage"] == "summary")["latest_outcome"] == outcome
    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server, resume=True,
                              retry_operations={"summary:test:submit"}) as run:
        with pytest.raises(runner_module.UnsafeResume, match="known summary job"):
            run.summarize(run.config["models"][0])


@pytest.mark.parametrize("artifact_status", ["complete", "failed"])
@pytest.mark.parametrize("source", ["Exact plain source.", "## Trade\n|Thailand<br>Taiwan|\n|Exports &amp; imports|"])
def test_summary_verifies_intrinsic_text_offsets_independently_of_synthesis_status(
    runner_module, config_file, tmp_path, source, artifact_status
):
    from tldw_Server_API.app.core.Media import navigation

    section = {"source_id": "source-7", "node_id": "chapter", "navigation_version": "v1", "media_id": 7,
        "start_char": 0, "end_char": len(source), "status": "completed", "batches": [
            {"start_char": 0, "end_char": len(source), "status": "completed", "evidence": [
                {"id": "E1.1.1", "start_char": 0, "end_char": len(source), "quote": source}]}]}
    analysis = {"sections": [section], "synthesis": "A summary cites canonical source text [E1.1.1]."}
    if artifact_status == "failed":
        analysis["synthesis_error_code"] = "unknown_evidence_reference"
    artifact = {"id": "summary-1", "artifact_type": "summary", "status": artifact_status,
        "producer_metadata": {"job_id": 12},
        "version_metadata": {"workspaceClient": {"data": {"sectionAnalysis": analysis}}}}

    def server(**kwargs):
        path = kwargs["url"]
        if kwargs["method"] == "POST":
            return httpx.Response(202, json={"job_id": 12, "artifact_id": "summary-1", "status": "queued"})
        if "/outputs/12" in path:
            return httpx.Response(200, json={"job_id": 12, "artifact_id": "summary-1", "status": "completed", "artifact": artifact})
        if "/navigation/chapter/content" in path:
            # Exercise the public endpoint's actual rendering contract: plain HTML
            # display text changes both tags/entities and canonical offset lengths.
            variants, intrinsic = navigation._build_content_variants(source)
            content_format, content = navigation._resolve_requested_content(
                parse_qs(urlsplit(path).query)["format"][0], variants, intrinsic
            )
            return httpx.Response(200, json={"node_id": "chapter", "navigation_version": "v1", "media_id": 7,
                "resolved_start_char": 0, "resolved_end_char": len(source), "coverage_status": "exact",
                "content_format": content_format, "content": content})
        return httpx.Response(200, json=[artifact])

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        result = run.summarize(run.config["models"][0])
        assert result["checks"]["evidence_spans_valid"] is True
        assert result["outcome"] == ("completed" if artifact_status == "complete" else "failed")
        assert run.body(result)["artifact"] == artifact


def test_model_key_suffix_cannot_alias_another_models_summary_submission(runner_module, config_file, tmp_path):
    config = json.loads(config_file.read_text())
    config["models"].append({**config["models"][0], "key": "test-submit"})
    config_file.write_text(json.dumps(config))
    submitted = []
    def server(**kwargs):
        if kwargs["method"] == "POST":
            submitted.append(kwargs["json"])
            return httpx.Response(202, json={"job_id": len(submitted), "artifact_id": f"summary-{len(submitted)}", "status": "queued"})
        if "/outputs/" in kwargs["url"]:
            return httpx.Response(200, json={"job_id": len(submitted), "artifact_id": f"summary-{len(submitted)}", "status": "failed", "artifact": {}})
        return httpx.Response(200, json=[])
    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        results = [run.summarize(model) for model in run.config["models"]]
        assert len(submitted) == 2
        assert all(result["stage"] == "summary" for result in results)
        assert len({result["operation_id"] for result in results}) == 2


def test_summary_rejects_unrepresentable_reasoning_setting_before_post(runner_module, config_file, tmp_path):
    plan = runner_module.load_plan(config_file)
    model = {**plan["config"]["models"][0], "reasoning_effort": "none"}
    calls = []
    with runner_module.Runner(plan, tmp_path / "run", fetch=lambda **kw:
        calls.append(kw)) as run:
        with pytest.raises(ValueError, match="reasoning"):
            run.summarize(model)
    assert not calls


def test_oversized_retrieved_context_is_rejected_before_paid_generation(runner_module, config_file, tmp_path):
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import BATCH_CHARS

    calls = []
    def server(**kwargs):
        calls.append(kwargs)
        return httpx.Response(200, json={"documents": [{"id": "media_7_chunk_1", "content": "x" * (BATCH_CHARS + 1),
            "metadata": {"source": "media_db", "media_id": "7", "page_spans": [{"page_number": 1, "start_char": 0, "end_char": BATCH_CHARS + 1}]}}], "errors": []})
    plan = runner_module.load_plan(config_file)
    with runner_module.Runner(plan, tmp_path / "run", fetch=server) as run:
        with pytest.raises(ValueError, match="context.*budget"):
            run.answer(plan["cases"][0], plan["config"]["models"][0], "retrieved")
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/rag/search")


@pytest.mark.parametrize("second_start,accepted", [(0, True), (11_000, False)])
def test_context_budget_counts_a_repeated_passage_once(runner_module, config_file, tmp_path, monkeypatch, second_start, accepted):
    """Search can return one paragraph several times, but the writer receives it once."""
    size = 13_000
    content = "".join(f"Sentence {number:06}. " for number in range(1500))
    monkeypatch.setattr(runner_module.Runner, "canonical_source", lambda self: {
        "source_id": "source", "navigation_version": "v1", "content": content,
        "page_map": [{"start_char": 0, "end_char": len(content)}]})
    hits = [{"content": content[start:start + size], "metadata": {"start_char": start, "end_char": start + size}}
            for start in (0, second_start)]
    monkeypatch.setattr(runner_module.Runner, "retrieve", lambda *_: {
        "outcome": "completed", "checks": {"source_scope_valid": True, "covered_pages": [1]}})
    monkeypatch.setattr(runner_module.Runner, "body", lambda *_: {"documents": hits})
    plan = runner_module.load_plan(config_file)
    with runner_module.Runner(plan, tmp_path / "run") as run:
        if accepted:
            passages, _ = run.canonical_qa_passages(plan["cases"][0], "retrieved")
            assert (passages[0]["start_char"], passages[-1]["end_char"]) == (0, size)
        else:
            # Overlapping hits that still cover too much source text once merged.
            hits.append({"content": content[13_000:26_000], "metadata": {"start_char": 13_000, "end_char": 26_000}})
            with pytest.raises(ValueError, match="context.*budget"):
                run.canonical_qa_passages(plan["cases"][0], "retrieved")


def test_whole_book_identity_is_not_relaxed_to_pass_media_scope(runner_module):
    checks = runner_module.retrieval_checks({"documents": [{"id": "1", "content": "Whole book",
        "metadata": {"source": "media_db", "source_id": "1", "source_type": "media_db", "page_map": [{"page_number": 906}]}}]},
        {"source_pages": [{"pdf_page": 906}]}, 1, 922)
    assert checks["source_scope_valid"] is False
    assert checks["covered_pages"] == []


@pytest.fixture
def strict_config(config_file):
    config = json.loads(config_file.read_text())
    config["verification"] = {"required": True, "provider": "openai", "model": "test-verifier"}
    config_file.write_text(json.dumps(config))
    return config_file


def _strict_receipt(text, evidence, status="supported"):
    import re
    findings, cursor = [], 0
    for index, paragraph in enumerate(text.split("\n\n"), 1):
        start = text.index(paragraph, cursor)
        end = start + len(paragraph)
        findings.append({"id": f"C{index}", "text": paragraph, "start": start, "end": end,
            "evidence_ids": re.findall(r"\[(P\d+|E\d+\.\d+\.\d+)\]", paragraph), "status": status, "reason": "Cited-source check"})
        cursor = end
    count = len(findings)
    evaluated = count if status in {"supported", "unsupported", "contradicted"} else 0
    return {"version": 1, "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "provider": "openai", "model": "test-verifier",
        "verdict": "supported" if status == "supported" else "needs_revision" if status in {"unsupported", "contradicted", "uncited"} else "unverified",
        "coverage": {"total": count, "evaluated": evaluated, "supported": count if status == "supported" else 0,
            "uncovered": count - evaluated, "complete": count > 0 and evaluated == count}, "findings": findings,
        "evidence": {row["id"]: {"text_sha256": hashlib.sha256(row["quote"].encode()).hexdigest()} for row in evidence}, "limits": {}, "context": {}}


@pytest.mark.parametrize("name,count", [("consistency", 12), ("recovery", 16), ("paired_pilot", 8), ("comparison_evidence", 8), ("attribution_conditions", 8), ("sentence_scope", 8), ("precision_roles", 12)])
def test_consistency_panel_has_distinct_paired_controls(name, count):
    from pathlib import Path

    panel = Path(__file__).parents[3] / f"Helper_Scripts/Evals/configs/political_pdf_{name}.v1.json"
    cases = json.loads(panel.read_text())["cases"]
    assert len({row["id"] for row in cases}) == len(cases) == count
    for positive, negative in zip(cases[::2], cases[1::2]):
        assert positive["text"] != negative["text"]
        assert positive["evidence"] == negative["evidence"]
        assert positive["expected_statuses"] == ["supported"]
        assert negative["expected_statuses"] == ["unsupported", "contradicted"]


def test_pdf_input_is_repeatable_without_bridge_text_or_duplicate_evidence(runner_module):
    source = "The board approves. Others object. Omitted. Separate point."
    left = (0, source.index("object"))
    right = (source.index("Others"), source.index(" Omitted"))
    separate = (source.index("Separate"), len(source))
    fragments = [right, separate, left, right]
    for order in [fragments, list(reversed(fragments))]:
        spans = runner_module.ordered_qa_ranges(order)
        assert [source[a:b] for a, b in spans] == ["The board approves. Others object.", "Separate point."]
    assert runner_module.ordered_qa_ranges([(5, 9), (0, 5)]) == [(0, 5), (5, 9)]


@pytest.mark.parametrize("gap", [" ", "\n", "\n\n", "\r\n"])
def test_canonical_soft_wrap_keeps_both_ids_and_exact_quotes(runner_module, gap):
    from tldw_Server_API.app.core.Research_Workspace.source_briefs import writer_sources

    lead = "The youngest plants are"
    rest = "sensitive to cold."
    content = lead + gap + rest
    page = {"start_char": 0, "end_char": len(content)}
    hits = [(0, len(lead)), (content.index(rest), len(content))]
    ranges = runner_module.restore_hit_whitespace(hits, content, [page], len(content))
    spans = {f"P{i}": {"text": content[a:b], "start_char": a, "end_char": b, "source_id": "b", "navigation_version": "v1"}
             for i, (a, b) in enumerate(ranges, 1)}
    sources = {key: row["text"] for key, row in spans.items()}
    assert writer_sources("Explain cold sensitivity", [{"source": "P2"}], sources, spans=spans) == {
        "P1": lead + gap, "P2": rest,
    }
    assert hits[0] == (0, len(lead))


@pytest.mark.parametrize("gap,split,spare", [
    (" x", False, 5), ("\n\n\n", False, 5), ("\f", False, 5), ("\n", True, 5), ("\n\n", False, 1),
])
def test_retrieval_never_restores_missing_words_or_crosses_pages_or_budget(runner_module, gap, split, spare):
    content = "ice" + gap + "forms"
    hits = [(0, 3), (3 + len(gap), len(content))]
    pages = [{"start_char": a, "end_char": b} for a, b in (hits if split else [(0, len(content))])]
    assert runner_module.restore_hit_whitespace(hits, content, pages, 8 + spare) == hits


def test_repeated_qa_separates_input_changes_from_decision_changes_and_unfinished_checks():
    from Helper_Scripts.Evals.qa_stability import compare

    first = dict.fromkeys(("a", "b", "c", "d", "omitted"), ("one", "request", True))
    second = {"a": ("two", "request", False), "b": ("two", "different", False),
              "c": ("two", "request", None), "d": ("two", "request", True)}
    result = compare(first, second)
    assert result["same_input_decisions"] == 2
    assert result["approval_changes"] == ["a"]
    assert result["different_input"] == ["b"]
    assert result["incomplete"] == ["c"]
    assert result["agreement"] == 0.5
    with pytest.raises(ValueError, match="independent"):
        compare(first, first)
    with pytest.raises(ValueError, match="subset"):
        compare(first, {"extra": second["a"]})
    assert compare(first, {"c": second["c"]})["agreement"] is None


def test_consistency_reports_stable_errors_and_keeps_incomplete_pairs_separate():
    from Helper_Scripts.Evals.claims_consistency import compare

    a = {"pass": ("p", "supported"), "fail": ("f", "unsupported"), "flip": ("x", "unsupported"),
         "miss": ("m", "error"), "right": ("r", "unsupported")}
    b = {**a, "fail": ("f", "contradicted"), "flip": ("x", "supported"), "miss": ("m", "supported")}
    expected = {key: key in {"fail", "flip"} for key in a}
    result = compare(a, b, expected=expected)
    assert result["incomplete"] == ["miss"]
    assert result["approval_flips"] == 1
    assert result["stable_errors"] == ["fail", "pass"]
    assert result["first_errors"] == {"false_approvals": ["pass"], "false_rejections": ["fail", "flip"]}
    assert result["second_errors"] == {"false_approvals": ["miss", "pass"], "false_rejections": ["fail"]}
    with pytest.raises(ValueError, match="expected"):
        compare(a, b, expected={})


def test_consistency_counts_approval_flips_separately_from_errors_and_label_changes():
    from Helper_Scripts.Evals.claims_consistency import compare

    left = {"a": ("one", "supported"), "b": ("two", "unsupported"),
            "c": ("three", "contradicted"), "d": ("four", "supported"), "e": ("five", "supported")}
    right = {"a": ("one", "unsupported"), "b": ("two", "supported"),
             "c": ("three", "unsupported"), "d": ("four", "error"), "e": ("five", "supported")}
    result = compare(left, right)
    assert result["evaluated_pairs"] == 4
    assert result["approval_flips"] == 2
    assert result["became_approved"] == ["b"]
    assert result["became_rejected"] == ["a"]
    assert result["changed_rejection_label"] == ["c"]
    assert result["incomplete"] == ["d"]
    assert result["approval_agreement"] == 0.5
    assert compare({"d": left["d"]}, {"d": right["d"]})["approval_agreement"] is None
    for mismatched in ({}, {**right, "b": ("different", "supported")}, {"b": right["b"]}):
        with pytest.raises(ValueError):
            compare(left, mismatched)


@pytest.mark.parametrize("status", ["supported", "unsupported", "contradicted", "uncited", "error"])
def test_strict_qa_uses_canonical_owned_ranges_and_retains_real_verifier_receipts(runner_module, strict_config, tmp_path, status):
    config = json.loads(strict_config.read_text())
    canonical = "Canonical commission: retain regional offices only if funded."
    calls = []
    def server(**kwargs):
        calls.append(kwargs)
        path, body = kwargs["url"].split(":8000")[1], kwargs.get("json", {})
        if path.endswith("/file"):
            return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes())
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "available": True, "navigation_version": "v1", "nodes": [{"id": "chapter"}]})
        if "/versions?" in path:
            return httpx.Response(200, json=[{"media_id": 7, "version_number": 1, "content": canonical,
                "safe_metadata": {"page_map_content_hash": hashlib.sha256(canonical.encode()).hexdigest(),
                    "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
        if path.endswith("/sources"):
            return httpx.Response(200, json=[{"id": "source-7", "workspace_id": "ws", "media_id": 7}])
        if path == "/api/v1/rag/search":
            return httpx.Response(200, json={"results": [{"content": canonical,
                "metadata": {"media_id": 7, "page_number": 1, "start_char": 0, "end_char": len(canonical)}}], "errors": []})
        if path == "/api/v1/research-workspace/citations/context":
            assert body == {"workspace_id": "ws", "evidence": [{"id": "P1", "source_id": "source-7",
                "quote": canonical, "start_char": 0, "end_char": len(canonical), "navigation_version": "v1"}]}
            return httpx.Response(200, json={"context": "Verified heading for P1: Ada"})
        if path == "/api/v1/chat/completions":
            prompt = body["messages"][0]["content"]
            assert "Verified heading for P1: Ada" in prompt
            assert canonical in prompt
            assert "The commission proposes keeping" not in prompt
            assert "cite" in prompt.lower()
            assert body["response_format"] == {"type": "json_object"}
            assert "Return valid JSON only" in prompt
            assert "every summary sentence" in prompt and "including limitations" in prompt
            assert "separate bracketed IDs" in prompt
            content = json.dumps({"summary": "Retain offices only if funded [P1].", "evidence": [{"claim": "Retain offices only if funded", "author": "Alice", "interpretation": "A conditional proposal", "limitations": "Funding required", "source_span_ids": ["P1"]}]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
        assert path == "/api/v1/research-workspace/citations/verify"
        assert body["workspace_id"] == "ws"
        assert body["api_provider"] == "openai" and body["model"] == "test-verifier"
        assert body["text"] == "Retain offices only if funded [P1].\n\nRetain offices only if funded Attributed to: Alice. Interpretation: A conditional proposal. Limitations: Funding required. [P1]"
        assert body["evidence"] == [{"id": "P1", "source_id": "source-7", "quote": canonical,
            "start_char": 0, "end_char": len(canonical), "navigation_version": "v1"}]
        return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], status))

    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "run", fetch=server) as run:
        results = run.execute(["qa"])
    generation = [row for row in results if row["stage"] == "qa"]
    verification = [row for row in results if row["stage"] == "qa_verification"]
    assert len(generation) == len(verification) == 2
    assert all(row["outcome"] == "completed" for row in generation)
    assert all(row["checks"]["strict_verification"]["integrity_valid"] for row in verification)
    assert all(row["checks"]["passed"] is (status == "supported") for row in verification)
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report
    report = write_report(tmp_path / "run")
    from Helper_Scripts.Evals.qa_stability import observations
    probes = observations(tmp_path / "run")
    assert len(probes) == 2
    expected = None if status in {"error", "uncited"} else status == "supported"
    assert all(row[2] is expected for row in probes.values())
    from Helper_Scripts.Evals.pdf_corpus_review import packet

    manifest = json.loads((tmp_path / "run/manifest.json").read_text())
    (tmp_path / "panel.json").write_text(json.dumps({"documents": {"run": manifest["config_sha256"]}}))
    review = packet(tmp_path)
    # Reviewer hints stay out of the prompt and must not invalidate same-input comparisons.
    manifest["cases"][0]["review_parts"] = {"optional": ["updated hint"]}
    (tmp_path / "run/manifest.json").write_text(json.dumps(manifest))
    assert observations(tmp_path / "run") == probes
    assert review["rows"]["run:test:R01"]["supported"] is expected
    assert review["summary"]["test"]["answer_completeness"] is None
    assert review["summary"]["test"]["questions"] == 1
    assert len([op for op in report["operations"] if op["stage"] == "qa_verification"]) == 2
    assert sum(call["url"].endswith("/citations/verify") for call in calls) == 2


def test_strict_verifier_unknown_outcome_resumes_without_regenerating_answer(runner_module, strict_config, tmp_path):
    # Reuse the existing immutable ledger contract for a paid verifier operation.
    plan = runner_module.load_plan(strict_config)
    calls = []
    def timeout(**kwargs):
        calls.append(kwargs)
        raise httpx.ReadTimeout("Lost strict verifier response")
    with runner_module.Runner(plan, tmp_path / "run", fetch=timeout) as run:
        event = run.request("qa-verification:test:R01:reference_pages", "qa_verification", "POST", "/api/v1/research-workspace/citations/verify", body={"text": "Claim [P1]"})
        assert event["outcome"] == "unknown"
    with runner_module.Runner(plan, tmp_path / "run", fetch=timeout, resume=True) as run:
        with pytest.raises(runner_module.UnsafeResume):
            run.request("qa-verification:test:R01:reference_pages", "qa_verification", "POST", "/api/v1/research-workspace/citations/verify", body={"text": "Claim [P1]"})
    assert len(calls) == 1


@pytest.mark.parametrize("status", ["supported", "unsupported", "error"])
def test_strict_summary_generation_status_is_separate_from_all_report_coverage(runner_module, strict_config, tmp_path, status):
    text, quote = "Claim [E1.1.1]", "Source"
    evidence = [{"id": "E1.1.1", "quote": quote, "claim": "Claim", "start_char": 0, "end_char": len(quote)}]
    report = {**_strict_receipt(text, evidence, status), "model": "test-model"}
    section = {"source_id": "source-7", "node_id": "chapter", "navigation_version": "v1", "media_id": 7,
        "start_char": 0, "end_char": len(quote), "status": "completed", "content": text, "claim_verification": report,
        "batches": [{"start_char": 0, "end_char": len(quote), "status": "completed", "evidence": evidence,
            "verification_text": text, "claim_verification": report}]}
    analysis = {"sections": [section], "synthesis": text, "synthesis_verification": report}
    artifact = {"id": "summary", "artifact_type": "summary", "status": "complete", "content": text,
        "producer_metadata": {"job_id": 12},
        "version_metadata": {"workspaceClient": {"data": {"sectionAnalysis": analysis}}}}
    def server(**kwargs):
        path = kwargs["url"]
        if kwargs["method"] == "POST":
            return httpx.Response(202, json={"job_id": 12})
        if "/outputs/12" in path:
            return httpx.Response(200, json={"job_id": 12, "status": "completed", "artifact": artifact})
        if "/navigation/chapter/content" in path:
            return httpx.Response(200, json={"node_id": "chapter", "navigation_version": "v1", "media_id": 7,
                "resolved_start_char": 0, "resolved_end_char": len(quote), "content": quote, "coverage_status": "exact"})
        return httpx.Response(200, json=[artifact])
    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "run", fetch=server) as run:
        result = run.summarize(run.config["models"][0])
    assert result["checks"]["structural_passed"] is True
    assert result["checks"]["job_status"] == "completed"
    assert result["checks"]["passed"] is (status == "supported")
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report
    metrics = next(row for row in write_report(tmp_path / "run")["operations"] if row["stage"] == "summary")["attempts"][0]["metrics"]["strict_verification"]
    assert metrics["expected_reports"] == {"batches": 1, "chapters": 1, "overview": 1}
    assert metrics["all_claims_supported"] is (status == "supported")


@pytest.mark.parametrize("status", ["unsupported", "supported", "error"])
def test_fixed_source_audited_regression_uses_actual_verifier_without_generation(runner_module, strict_config, tmp_path, status):
    config = json.loads(strict_config.read_text())
    canonical = "The source requires purchasing at least 64 new interceptors."
    case = {"id": "number-regression", "text": "Maintain 64 existing interceptors [P1]",
        "evidence": [{"id": "P1", "quote": canonical}], "expected_statuses": ["unsupported", "contradicted"],
        "label_provenance": "agent_source_audit", "human_review": {"status": "pending", "decision": None}}
    fixture = tmp_path / "regressions.json"
    fixture.write_text(json.dumps({"schema_version": 1, "source_sha256": config["source"]["sha256"], "cases": [case]}))
    config["verification_regressions"] = {"path": str(fixture), "sha256": hashlib.sha256(fixture.read_bytes()).hexdigest()}
    strict_config.write_text(json.dumps(config))
    posts = []
    def server(**kwargs):
        path = kwargs["url"]
        if path.endswith("/sources"):
            return httpx.Response(200, json=[{"id": "source-7", "workspace_id": "ws", "media_id": 7}])
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "navigation_version": "v1"})
        if "/versions?" in path:
            return httpx.Response(200, json=[{"media_id": 7, "content": canonical, "safe_metadata": {
                "page_map_content_hash": hashlib.sha256(canonical.encode()).hexdigest(),
                "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
        assert path.endswith("/citations/verify") and kwargs["method"] == "POST"
        body = kwargs["json"]
        assert body["text"] == case["text"]
        assert body["evidence"][0]["quote"] == canonical
        assert body["evidence"][0]["source_id"] == "source-7"
        posts.append(body)
        return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], status))
    plan = runner_module.load_plan(strict_config)
    assert plan["verification_regressions_sha256"] == config["verification_regressions"]["sha256"]
    with runner_module.Runner(plan, tmp_path / "run", fetch=server) as run:
        result = run.verification_regression(case, run.config["models"][0])
    assert result["checks"]["passed"] is (status == "unsupported")
    assert result["checks"]["strict_verification"]["all_claims_supported"] is (status == "supported")
    with runner_module.Runner(plan, tmp_path / "run", fetch=server, resume=True) as run:
        assert run.verification_regression(case, run.config["models"][0]) == result
    assert len(posts) == 1
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report
    observed = next(row for row in write_report(tmp_path / "run")["operations"] if row["stage"] == "verification_regression")
    assert observed["attempts"][0]["metrics"]["regression_expectation_met"] is (status == "unsupported")
    from Helper_Scripts.Evals.claims_consistency import compare_runs

    with pytest.raises(ValueError, match="duplicate ledger"):
        compare_runs(tmp_path / "run", tmp_path / "run")
    with runner_module.Runner(plan, tmp_path / "second", fetch=server) as run:
        run.verification_regression(case, run.config["models"][0])
    assert len(posts) == 2
    comparison = compare_runs(tmp_path / "run", tmp_path / "second")
    assert comparison["evaluated_pairs"] == int(status in {"supported", "unsupported", "contradicted"})
    assert comparison["approval_flips"] == 0
    assert len(comparison["stable_errors"]) == int(status == "supported")
    assert comparison["stable_errors"] == comparison["first_errors"]["false_approvals"]
    assert comparison["first_errors"] == comparison["second_errors"]

    # A copied first attempt is still the same observation after reserialization or a retry.
    first_log = tmp_path / "run" / "attempts.jsonl"
    second_log = tmp_path / "second" / "attempts.jsonl"
    rows = [json.loads(line) for line in first_log.read_text().splitlines()]
    retry = [dict(row, attempt=2) for row in rows if row["stage"] == "verification_regression"]
    for records in (rows, rows + retry):
        second_log.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
        assert first_log.read_bytes() != second_log.read_bytes()
        with pytest.raises(ValueError, match="duplicate ledger"):
            compare_runs(tmp_path / "run", tmp_path / "second")
    fixture.write_text(fixture.read_text() + " ")
    with pytest.raises(ValueError, match="fingerprint"):
        runner_module.load_plan(strict_config)


@pytest.fixture
def calibration_fixture(strict_config, tmp_path):
    config = json.loads(strict_config.read_text())
    fixture_path = tmp_path / "calibration.json"
    fixture = {"schema_version": 1, "source_sha256": config["source"]["sha256"], "cases": [{
        "id": "fixed-01", "text": "The commission issued notice [E1.1, 2].",
        "evidence": [{"id": "E1.1", "quote": "Hearing record.", "start_char": 16, "end_char": 31,
                      "page": 1, "attribution_context": "Reviewer-only heading"},
                     {"id": "2", "quote": "Added notice."}],
    }]}

    def save():
        fixture_path.write_text(json.dumps(fixture))
        config["verification_calibration"] = {"path": str(fixture_path),
            "sha256": hashlib.sha256(fixture_path.read_bytes()).hexdigest()}
        strict_config.write_text(json.dumps(config))
        return config

    return fixture, save


@pytest.mark.parametrize("mutation", [
    "different_source", "label", "duplicate_case", "duplicate_locator", "unknown_citation", "unused_locator",
    "two_units", "citation_without_claim", "partial_offsets", "bad_page", "bad_context",
])
def test_calibration_fixture_requires_unlabeled_claims_with_exact_citation_vocabulary(
    runner_module, calibration_fixture, mutation,
):
    fixture, save = calibration_fixture
    case = fixture["cases"][0]
    if mutation == "different_source":
        fixture["source_sha256"] = "0" * 64
    elif mutation == "label":
        case["expected_statuses"] = ["supported"]
    elif mutation == "duplicate_case":
        fixture["cases"].append(case)
    elif mutation == "duplicate_locator":
        case["evidence"].append(case["evidence"][0])
    elif mutation == "unknown_citation":
        case["text"] = "The commission issued notice [E1.1, 3]."
    elif mutation == "unused_locator":
        case["text"] = "The commission issued notice [E1.1]."
    elif mutation == "two_units":
        case["text"] = "The commission met [E1.1]. It issued notice [2]."
    elif mutation == "citation_without_claim":
        case["text"] = "[E1.1, 2]"
    elif mutation == "partial_offsets":
        case["evidence"][0].pop("end_char")
    elif mutation == "bad_page":
        case["evidence"][0]["page"] = True
    else:
        case["evidence"][0]["attribution_context"] = 1
    with pytest.raises(ValueError, match="[Cc]alibration|Unsupported configuration fields"):
        runner_module.load_verification_calibration(save())


def _calibration_source(config, path):
    canonical = "Hearing record. Hearing record. Added notice."
    if path.endswith("/file"):
        return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes())
    if path.endswith("/sources"):
        return httpx.Response(200, json=[{"id": "source-7", "workspace_id": "ws", "media_id": 7}])
    if path.endswith("/navigation"):
        return httpx.Response(200, json={"media_id": 7, "available": True,
            "navigation_version": "v1", "nodes": [{"id": "chapter"}]})
    if "/versions?" in path:
        return httpx.Response(200, json=[{"media_id": 7, "content": canonical, "safe_metadata": {
            "page_map_content_hash": hashlib.sha256(canonical.encode()).hexdigest(),
            "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
    pytest.fail(f"Unexpected source request {path}")


@pytest.mark.parametrize(("status", "available"), [("unsupported", True), ("contradicted", True), ("error", False)])
def test_calibration_keeps_the_verdict_separate_from_availability_and_never_sends_reviewer_context(
    runner_module, strict_config, calibration_fixture, tmp_path, status, available,
):
    fixture, save = calibration_fixture
    config = save()
    case = fixture["cases"][0]
    posts = []

    def server(**kwargs):
        path = kwargs["url"]
        if kwargs["method"] == "GET":
            return _calibration_source(config, path)
        assert path.endswith("/research-workspace/citations/verify")
        body = kwargs["json"]
        assert body["text"] == case["text"]
        assert (body["api_provider"], body["model"], body["workspace_id"]) == ("openai", "test-verifier", "ws")
        assert body["evidence"] == [
            {"id": "E1.1", "quote": "Hearing record.", "start_char": 16, "end_char": 31,
             "source_id": "source-7", "navigation_version": "v1"},
            {"id": "2", "quote": "Added notice.", "start_char": 32, "end_char": 45,
             "source_id": "source-7", "navigation_version": "v1"},
        ]
        receipt = _strict_receipt(body["text"].removesuffix("."), body["evidence"], status)
        receipt["findings"][0]["evidence_ids"] = ["E1.1", "2"]
        receipt["text_sha256"] = hashlib.sha256(body["text"].encode()).hexdigest()
        posts.append(body)
        return httpx.Response(200, json=receipt)

    plan = runner_module.load_plan(strict_config)
    assert plan["verification_calibration_sha256"] == config["verification_calibration"]["sha256"]
    assert plan["paid_operations"]["verification_calibration"] == 1
    assert plan["paid_operations"]["verification_regressions"] == 0
    run_dir = tmp_path / "run"
    with runner_module.Runner(plan, run_dir, fetch=server) as run:
        result = run.execute(["verification_calibration"])[-1]
    assert result["stage"] == "verification_calibration" and result["case_id"] == case["id"]
    assert result["outcome"] == ("completed" if available else "failed")
    assert result["checks"]["verification_available"] is available
    assert result["checks"]["strict_verification"]["finding_status_counts"] == {status: 1}
    request = json.loads((run_dir / result["request_path"]).read_text())
    assert request["context_evidence"]["evidence"][0] == {
        "id": "E1.1", "page": 1, "attribution_context": "Reviewer-only heading"}
    with runner_module.Runner(plan, run_dir, fetch=server, resume=True) as run:
        assert run.execute(["verification_calibration"])[-1] == result
    assert len(posts) == 1


@pytest.mark.parametrize("location", ["ambiguous", "wrong_frozen_offsets"])
def test_calibration_checks_every_exact_quote_before_the_first_paid_case(
    runner_module, strict_config, calibration_fixture, tmp_path, location,
):
    fixture, save = calibration_fixture
    row = {"id": "P1", "quote": "Hearing record."}
    if location == "wrong_frozen_offsets":
        row.update(start_char=1, end_char=16)
    fixture["cases"].append({"id": "fixed-02", "text": "The commission met [P1]", "evidence": [row]})
    config = save()

    def server(**kwargs):
        assert kwargs["method"] == "GET"
        return _calibration_source(config, kwargs["url"])

    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "run", fetch=server) as run:
        with pytest.raises(ValueError, match="canonical source excerpt"):
            run.execute(["verification_calibration"])
        assert all(event["stage"] != "verification_calibration" for event in run.events)


def test_strict_unknown_check_reuses_generated_answer_before_stopping_resume(runner_module, strict_config, tmp_path):
    plan, posts = runner_module.load_plan(strict_config), []
    raw = {"choices": [{"message": {"content": json.dumps({"summary": "Claim [P1]", "evidence": [{"claim": "Claim", "source_span_ids": ["P1"]}]})}}]}
    def provider(**kwargs):
        posts.append(kwargs["url"])
        if kwargs["url"].endswith("/chat/completions"):
            return httpx.Response(200, json=raw)
        raise httpx.ReadTimeout("Lost verifier response")
    def answer(run):
        return run.request("qa:test:R01:reference_pages", "qa", "POST", "/api/v1/chat/completions", body={},
            metadata={"model_key": "test", "case_id": "R01", "context": "reference_pages"},
            context_evidence={"passages": [{"id": "P1", "text": "Exact source.", "source_id": "source-7", "start_char": 0, "end_char": 13, "navigation_version": "v1"}]})
    with runner_module.Runner(plan, tmp_path / "run", fetch=provider) as run:
        generated = answer(run)
        assert run.verify_answer(generated, run.config["models"][0])["outcome"] == "unknown"
    with runner_module.Runner(plan, tmp_path / "run", fetch=provider, resume=True) as run:
        assert answer(run) == generated
        with pytest.raises(runner_module.UnsafeResume):
            run.verify_answer(generated, run.config["models"][0])
    assert len(posts) == 2


@pytest.mark.parametrize("problem", ["wrong_media", "stale_hash", "ambiguous_enrollment", "unmatched_retrieval"])
def test_canonical_source_mismatch_stops_before_any_paid_request(runner_module, strict_config, tmp_path, problem):
    canonical = "Canonical source."
    def server(**kwargs):
        path = kwargs["url"]
        if path.endswith("/sources"):
            row = {"id": "source-7", "workspace_id": "ws", "media_id": 7}
            return httpx.Response(200, json=[row, {**row, "id": "other"}] if problem == "ambiguous_enrollment" else [row])
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "navigation_version": "v1"})
        if "/versions?" in path:
            return httpx.Response(200, json=[{"media_id": 8 if problem == "wrong_media" else 7, "content": canonical, "safe_metadata": {
                "page_map_content_hash": "stale" if problem == "stale_hash" else hashlib.sha256(canonical.encode()).hexdigest(),
                "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
        assert path.endswith("/rag/search")
        return httpx.Response(200, json={"results": [{"content": "Not canonical", "metadata": {"media_id": 7, "page_number": 1}}]})
    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "run", fetch=server) as run:
        with pytest.raises(ValueError):
            run.answer(run.plan["cases"][0], run.config["models"][0], "retrieved")
        assert not any(row["stage"] in {"qa", "qa_verification"} for row in run.events)


def test_summary_can_explicitly_resume_saved_sections_through_public_job(runner_module, config_file, tmp_path):
    config = json.loads(config_file.read_text())
    config["summary"]["resume_artifact_ids"] = {"test": "saved-summary"}
    config_file.write_text(json.dumps(config))
    submitted = []

    def server(**kwargs):
        if kwargs["method"] == "POST":
            submitted.append(kwargs["json"])
            return httpx.Response(202, json={"job_id": 73, "artifact_id": "saved-summary"})
        return httpx.Response(200, json={"job_id": 73, "artifact_id": "saved-summary", "status": "failed",
                                         "artifact": {"id": "saved-summary", "status": "failed"}})

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        run.summarize(run.config["models"][0])
    assert len(submitted) == 1
    assert submitted[0]["resume_artifact_id"] == "saved-summary"
    assert "resume_artifact_ids" not in submitted[0]["settings"]


def test_retrieval_cannot_pass_on_lexical_hits_after_vector_failure(runner_module):
    case = {"source_pages": [{"pdf_page": 7}]}
    body = {"results": [{"content": "Text", "metadata": {"media_id": 7, "page_start": 7, "page_end": 7}}],
            "errors": ["Vector search unavailable. Use text search."]}
    checks = runner_module.retrieval_checks(body, case, 7, 22)
    assert checks["covered_pages"] == [7]
    assert checks["passed"] is False


@pytest.mark.parametrize("count", [119, 120, 180, 181])
def test_focused_summary_prose_budget(runner_module, count):
    from tldw_Server_API.app.core.Research_Workspace.section_summaries import build_section_extraction_prompt

    question = "Explain the proposal in 120–180 words."
    prompt, passages = build_section_extraction_prompt("QA", question, "Example.", focused_qa=True)
    assert "aim for 150" in prompt
    summary = "1. " + "word " * count + "[P1]."
    answer = {"summary": summary, "evidence": [{"claim": "word " * 70, "source_span_ids": ["P1"]}]}
    body = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(answer)}}]}
    checked = runner_module.completion_checks(body, passages, question)
    assert checked["summary_word_count"] == count
    assert checked["structured_output_valid"]
    assert checked["passed"] is (120 <= count <= 180)
    assert "summary_word_count" not in runner_module.completion_checks(body, passages, "Discuss 120–180 pages.")


@pytest.mark.parametrize("repeat", [False, True])
def test_recovery_journal_only_rechecks_incomplete_findings(
    runner_module, strict_config, tmp_path, monkeypatch, repeat,
):
    from argparse import Namespace

    from Helper_Scripts.Evals import recover_political_pdf_checks as recovery

    plan = runner_module.load_plan(strict_config)
    old = tmp_path / "first"
    target = tmp_path / "recovery"
    text = "Only with approval."
    quote = {"id": "P1", "quote": text, "start_char": 0, "end_char": len(text),
             "source_id": "old", "navigation_version": "v1"}
    with runner_module.Runner(plan, old) as run:
        for status in ("supported", "unsupported", "error", "not_checked"):
            claim = f"Condition {status} [P1]"
            if repeat:
                claim += f"\n\nCondition {status}. [P1]"
            run.request(status, "qa_verification", "POST", "/verify", body={
                "evidence": [quote], "text": claim, "api_provider": "openai", "model": "test-verifier",
            }, local=lambda claim=claim, status=status: _strict_receipt(claim, [quote], status))
    journal = (old / "attempts.jsonl").read_bytes()
    args = Namespace(config=strict_config, previous=[old], output=target, execute=False, resume=False)
    origins = []
    monkeypatch.setattr("Helper_Scripts.common.repo_utils.configure_local_egress", origins.append)
    recovery.run(args)
    assert not target.exists() and not origins
    monkeypatch.setattr(runner_module.Runner, "source", lambda self: [{"outcome": "completed"}])
    current = {"source_id": "new", "navigation_version": "v2", "content": text}
    monkeypatch.setattr(runner_module.Runner, "canonical_source", lambda self: current)
    calls = []
    request = runner_module.Runner.request

    def dispatch(self, *params, **kwargs):
        body = kwargs["body"]
        assert body["evidence"] == [dict(quote, source_id="new", navigation_version="v2")]

        def reply():
            calls.append(body["text"])
            return _strict_receipt(body["text"], body["evidence"], "error" if len(calls) == 2 else "supported")

        return request(self, *params, **kwargs, local=reply)

    monkeypatch.setattr(runner_module.Runner, "request", dispatch)
    args.execute = True
    with pytest.raises(ValueError, match="incomplete check"):
        recovery.run(args)
    args.resume = True
    recovery.run(args)
    recovery.run(args)
    assert origins == [plan["config"]["api"]["base_url"]] * 3
    assert calls == ["Condition not_checked [P1]", "Condition error [P1]", "Condition error [P1]"]
    events = [json.loads(line) for line in (target / "attempts.jsonl").read_text().splitlines()]
    finished = [e for e in events if e["event"] == "finished" and e["stage"] == "finding_retry"]
    assert len(finished) == 3
    assert all(e["prior_finding"] == "C1" for e in finished)
    if repeat:
        assert all(e["prior_finding_ids"] == ["C1", "C2"] for e in finished)
    assert journal == (old / "attempts.jsonl").read_bytes()
    with pytest.raises(ValueError, match="source text changed"):
        recovery.rebind([quote], ["P1"], {**current, "content": "Something else"})


@pytest.mark.parametrize("status", ["supported", "unsupported", "error", "missing_condition"])
def test_brief_pipeline_limits_repairs_and_preserves_first_verification(
    runner_module, strict_config, tmp_path, monkeypatch, status,
):
    """The optional planning and repair calls have separate, resumable receipts."""
    verdict = "supported" if status == "missing_condition" else status
    needs_review = status in ("unsupported", "missing_condition")
    config = json.loads(strict_config.read_text())
    config["qa"].update(brief_pipeline=True, contexts=["reference_pages"])
    strict_config.write_text(json.dumps(config))
    fixture = Path(config["cases"])
    bank = json.loads(fixture.read_text())
    bank["cases"][0]["question"] = "Write a short summary for beginners."
    fixture.write_text(json.dumps(bank))
    plan = runner_module.load_plan(strict_config)
    assert plan["paid_operations"]["qa_plan"] == plan["paid_operations"]["qa_repair_max"] == 1
    source = "The board may retain offices only if funded."
    passages = [{"id": "P1", "text": source, "start_char": 0, "end_char": len(source),
                 "source_id": "source-7", "navigation_version": "v1"}]
    monkeypatch.setattr(runner_module.Runner, "source", lambda self: [])
    if status == "unsupported":
        passages.append(dict(passages[0], id="P2", text="Unrelated data", start_char=60, end_char=74))
    monkeypatch.setattr(runner_module.Runner, "canonical_qa_passages", lambda *args: (passages, [1]))
    calls = []

    def server(**kwargs):
        body = kwargs["json"]
        calls.append(kwargs["url"])
        if calls[-1].endswith("/context"):
            ids = [p["id"] for p in body["evidence"]]
            return httpx.Response(200, json={"context": "Verified byline for " + ", ".join(ids)})
        if calls[-1].endswith("/verify"):
            return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], verdict))
        prompt = body["messages"][0]["content"]
        assert "Do not put these expected facts" not in prompt
        assert "Verified byline" in prompt and source in prompt
        if status == "unsupported":
            assert ("P2" in prompt) == ("claims array" in prompt)
        if "claims array" in prompt:
            value = {"claims": [{"source": "P1", "actor": "The board", "action": "may retain offices",
                                 "condition": "only if funded", "role": "point"}]}
        else:
            claim = source[:-1] if status == "supported" or "Keep supported" in prompt else "The board may retain offices"
            value = {"summary": claim + " [P1].", "evidence": [{"claim": claim, "source_span_ids": ["P1"]}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})

    for resume in (False, True):
        with runner_module.Runner(plan, tmp_path / "run", fetch=server, resume=resume) as run:
            results = run.execute(["qa"])
            stages = {r["stage"]: r for r in results}
            assert stages["qa_verification"]["outcome"] == ("completed" if verdict == "supported" else "failed")
            assert ("only if funded" in run.body(stages["qa"])["choices"][0]["message"]["content"]) == (status == "supported")
            assert ("qa_repair_verification" in stages) == needs_review
            if needs_review:
                assert stages["qa"]["checks"]["brief_warnings"][0]["kind"] == "condition"
                assert "only if funded" in run.body(stages["qa_repair"])["choices"][0]["message"]["content"]
                assert stages["qa_repair_verification"]["outcome"] == ("completed" if verdict == "supported" else "failed")
    assert len(calls) == (7 if status == "unsupported" else 6 if needs_review else 4)


@pytest.mark.parametrize("reply", ["fixed", "unchanged", "supported"])
def test_general_answers_get_one_sentence_rewrite_beside_the_first_attempt(
    runner_module, strict_config, tmp_path, monkeypatch, reply,
):
    """Only a changed sentence is checked again. The first answer and verdict stay on record."""
    config = json.loads(strict_config.read_text())
    config["qa"].update(brief_pipeline=True, contexts=["reference_pages"])
    strict_config.write_text(json.dumps(config))
    plan = runner_module.load_plan(strict_config)
    cases = len(plan["cases"])
    assert plan["paid_operations"]["qa_repair_max"] == plan["paid_operations"]["qa_repair_verification_max"] == cases
    source = "The board may retain offices only if funded."
    passages = [{"id": "P1", "text": source, "start_char": 0, "end_char": len(source),
                 "source_id": "source-7", "navigation_version": "v1"}]
    monkeypatch.setattr(runner_module.Runner, "source", lambda self: [])
    monkeypatch.setattr(runner_module.Runner, "canonical_qa_passages", lambda *args: (passages, [1]))
    wrong = "The board may retain offices"
    prompts = []

    def server(**kwargs):
        body = kwargs["json"]
        if kwargs["url"].endswith("/context"):
            return httpx.Response(200, json={"context": "Verified byline"})
        if kwargs["url"].endswith("/verify"):
            good = reply == "supported" or "only if funded" in body["text"]
            return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"],
                                                            "supported" if good else "unsupported"))
        prompts.append(body["messages"][0]["content"])
        if '"rewrites"' in prompts[-1]:
            value = {"rewrites": [{"id": 1, "text": source if reply == "fixed" else wrong}]}
        else:
            value = {"summary": wrong + " [P1]", "evidence": [{"claim": wrong, "source_span_ids": ["P1"]}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})

    for resume in (False, True):
        with runner_module.Runner(plan, tmp_path / "run", fetch=server, resume=resume) as run:
            stages = {r["stage"]: r for r in run.execute(["qa"])}
            first = json.loads(run.body(stages["qa"])["choices"][0]["message"]["content"])
            assert first["summary"] == wrong + " [P1]"
            assert ("qa_rewrite" in stages) == (reply != "supported")
            assert ("qa_repair" in stages) == ("qa_repair_verification" in stages) == (reply == "fixed")
            if reply == "fixed":
                revised = json.loads(run.body(stages["qa_repair"])["choices"][0]["message"]["content"])
                assert revised == {"summary": source[:-1] + " [P1]",
                                   "evidence": [{"claim": source[:-1], "source_span_ids": ["P1"]}]}
                assert stages["qa_verification"]["outcome"] == "failed"
                assert stages["qa_repair_verification"]["outcome"] == "completed"
                assert stages["qa_repair_verification"]["checks"]["revision_adopted"] is True
                assert "revision_adopted" not in stages["qa_verification"]["checks"]
                assert "Verified byline" in prompts[-1]
    assert len(prompts) == cases * (1 if reply == "supported" else 2)


@pytest.mark.parametrize("mutation", ["none", "unselected", "heading", "question", "claim", "writer"])
def test_fixed_briefs_share_one_outline_and_stop_before_dispatch_on_drift(
    runner_module, strict_config, tmp_path, monkeypatch, mutation,
):
    config = json.loads(strict_config.read_text())
    config["qa"].update(brief_pipeline=True, contexts=["retrieved"])
    fixture = Path(config["cases"])
    bank = json.loads(fixture.read_text())
    bank["cases"][0]["question"] = "Write a short summary of the housing policy."
    fixture.write_text(json.dumps(bank))
    strict_config.write_text(json.dumps(config))
    passages = [{"id": key, "source_id": "unit", "navigation_version": "rev1",
                 "start_char": offset, "end_char": offset + len(text), "text": text}
                for key, offset, text in [("P1", 0, "The plan opens in autumn."),
                                          ("P2", 64, "Residents may apply if eligible.")]]
    monkeypatch.setattr(runner_module.Runner, "canonical_qa_passages", lambda *_: (passages, [1]))
    monkeypatch.setattr(runner_module.Runner, "source", lambda *_: [])
    heading = "Public housing"
    writers = []
    planners = []

    def server(**kwargs):
        body = kwargs["json"]
        if kwargs["url"].endswith("/context"):
            return httpx.Response(200, json={"context": heading})
        if kwargs["url"].endswith("/verify"):
            return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"]))
        prompt = body["messages"][0]["content"]
        assert "Do not put these expected facts" not in prompt
        if "claims array" in prompt:
            planners.append(prompt)
            value = {"claims": [{"role": "point", "source": "P2", "actor": "Residents", "action": "may apply",
                                 "condition": "if eligible"}]}
        else:
            writers.append(body["messages"])
            value = {"summary": "Residents may apply if eligible [P2].",
                     "evidence": [{"claim": "Residents may apply if eligible", "source_span_ids": ["P2"]}]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})

    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "prepare", fetch=server) as run:
        frozen = run.freeze_briefs()
    assert len(planners) == 1 and not writers
    if mutation == "unselected":
        passages[0]["navigation_version"] = "rev2"
    if mutation == "heading":
        heading = "Private property"
    if mutation == "question":
        bank["cases"][0]["question"] += " Explain exceptions."
        fixture.write_text(json.dumps(bank))
    if mutation == "claim":
        frozen["R01"]["claims"][0]["condition"] = "if approved"
    if mutation == "writer":
        frozen["R01"]["writer_sha256"] = "0" * 64
    config["qa"]["frozen_briefs"] = frozen
    config["models"].append(dict(config["models"][0], key="b", provider="deepseek", model="second"))
    strict_config.write_text(json.dumps(config))
    plan = runner_module.load_plan(strict_config)
    assert plan["paid_operations"]["qa_plan"] == 0
    for i in range(3):
        with runner_module.Runner(plan, tmp_path / f"repeat-{i}", fetch=server) as run:
            if mutation == "none":
                run.execute(["qa"])
            else:
                with pytest.raises(runner_module.UnsafeResume, match="Frozen"):
                    run.execute(["qa"])
    assert len(planners) == 1
    assert len(writers) == (6 if mutation == "none" else 0)
    assert all(messages == writers[0] and "P1" not in messages[0]["content"] for messages in writers)


def test_frozen_briefs_require_exact_short_case_set_and_strict_mode(runner_module, strict_config):
    config = json.loads(strict_config.read_text())
    for enabled in (False, True):
        config["qa"].update(contexts=["retrieved"], brief_pipeline=enabled, frozen_briefs={"unexpected": {}})
        strict_config.write_text(json.dumps(config))
        with pytest.raises(ValueError, match="Frozen"):
            runner_module.load_plan(strict_config)


@pytest.mark.parametrize("budget", [128000, 128001, 0, True, 12.5, "500", None])
def test_explicit_writer_budget_respects_chat_admission(runner_module, config_file, budget):
    """Plan the full allowance without silently clipping it or admitting non-integers."""
    config = json.loads(config_file.read_text())
    config["models"][0].update(provider="deepseek", model="deepseek-flash", max_tokens=budget)
    config_file.write_text(json.dumps(config))
    if budget == 128000:
        from tldw_Server_API.app.core.Chat.chat_validators import validate_max_tokens

        model = runner_module.load_plan(config_file)["config"]["models"][0]
        assert validate_max_tokens(model["max_tokens"]) == 128000
    else:
        with pytest.raises(ValueError):
            runner_module.load_plan(config_file)


def test_strict_comparison_prompts_review_the_exact_passages_given_to_verification(
    runner_module, strict_config, tmp_path, monkeypatch,
):
    """Keep prompts, structured evidence and verifier locators bound to the same two duties."""
    fixture = Path(json.loads(strict_config.read_text())["cases"])
    bank = json.loads(fixture.read_text())
    bank["cases"][0]["question"] = "Compare the duties of the two port officials."
    fixture.write_text(json.dumps(bank))
    plan = runner_module.load_plan(strict_config)
    claims = ["The pilot must dock ships", "The warden must log entries only if staffed"]
    passages = [{"id": f"P{i}", "text": text, "start_char": 50 * i, "end_char": 50 * i + len(text),
                 "source_id": "source-7", "navigation_version": "v1"} for i, text in enumerate(claims, 1)]
    monkeypatch.setattr(runner_module.Runner, "canonical_qa_passages", lambda *_: (passages, [1]))
    monkeypatch.setattr(runner_module.Runner, "source", lambda *_: [])
    verified = []

    def server(**kwargs):
        body = kwargs["json"]
        if kwargs["url"].endswith("/context"):
            return httpx.Response(200, json={"context": "Verified heading"})
        if kwargs["url"].endswith("/verify"):
            verified.append([(v["id"], v["quote"]) for v in body["evidence"]])
            return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"]))
        prompt = body["messages"][0]["content"]
        check = prompt.split("Coverage check after reading")[1]
        assert "P1, P2" in check and "Linked clauses in P2" in check
        assert all(prompt.count(text) == 1 for text in claims)
        value = {"summary": " ".join(f"{v['text']} [{v['id']}]." for v in passages),
                 "evidence": [{"claim": v["text"], "source_span_ids": [v["id"]]} for v in passages]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(value)}}]})

    with runner_module.Runner(plan, tmp_path / "run", fetch=server) as run:
        run.execute(["qa"])
    # The strict fixture runs both reference-page and retrieved contexts.
    assert verified == [[("P1", claims[0]), ("P2", claims[1])]] * 2


@pytest.mark.parametrize("keep", [None, 12])
def test_search_reranks_a_wider_pool_only_when_configured(runner_module, config_file, tmp_path, keep):
    """Earlier frozen settings keep their search; the new setting keeps the best of a wider pool."""
    config = json.loads(config_file.read_text())
    config["retrieval"].update({"top_k": 80, "rerank_top_k": keep, "rerank_keep_top": 8} if keep else {})
    config_file.write_text(json.dumps(config))
    sent = []

    def server(**kwargs):
        sent.append(kwargs["json"])
        return httpx.Response(200, json={"documents": []})

    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run", fetch=server) as run:
        run.retrieve(run.plan["cases"][0], "text")
    assert sent[0]["enable_reranking"] is bool(keep)
    assert [sent[0].get(key) for key in ("top_k", "rerank_top_k", "rerank_keep_top")] == (
        [80, 12, 8] if keep else [3, None, None]
    )


@pytest.mark.parametrize("limits", [{"rerank_top_k": 4}, {"rerank_keep_top": 2}, {"rerank_top_k": 2, "rerank_keep_top": 3}])
def test_rerank_limits_must_fit_the_pool(runner_module, config_file, limits):
    config = json.loads(config_file.read_text())
    config["retrieval"].update(limits)
    config_file.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Invalid retrieval configuration"):
        runner_module.load_plan(config_file)


def test_a_retried_answer_is_checked_again(runner_module, strict_config, tmp_path):
    """A saved check belongs to the text it read, and an unchanged run still sends nothing twice."""
    config = json.loads(strict_config.read_text())
    config["qa"]["contexts"] = ["reference_pages"]
    strict_config.write_text(json.dumps(config))
    canonical = "Canonical commission: retain regional offices only if funded."
    answers = ["Retain offices only if funded [P1].", "Close every regional office at once [P1]."]
    checked = []

    def server(**kwargs):
        path, body = kwargs["url"].split(":8000")[1], kwargs.get("json", {})
        if path.endswith("/file"):
            return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes())
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "available": True, "navigation_version": "v1",
                                             "nodes": [{"id": "chapter"}]})
        if "/versions?" in path:
            return httpx.Response(200, json=[{"media_id": 7, "version_number": 1, "content": canonical, "safe_metadata": {
                "page_map_content_hash": hashlib.sha256(canonical.encode()).hexdigest(),
                "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
        if path.endswith("/sources"):
            return httpx.Response(200, json=[{"id": "source-7", "workspace_id": "ws", "media_id": 7}])
        if path.endswith("/citations/context"):
            return httpx.Response(200, json={"context": "Verified heading for P1: Ada"})
        if path.endswith("/chat/completions"):
            summary = answers.pop(0)
            content = json.dumps({"summary": summary, "evidence": [
                {"claim": summary.replace(" [P1].", ""), "source_span_ids": ["P1"]}]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
        checked.append(body["text"])
        return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], "supported"))

    plan, latest = runner_module.load_plan(strict_config), {}
    for options in ({}, {"resume": True}, {"resume": True, "retry_operations": {"qa:test:R01:reference_pages"}}):
        with runner_module.Runner(plan, tmp_path / "run", fetch=server, **options) as run:
            latest = {row["operation_id"]: row for row in run.execute(["qa"])}
    assert not answers
    assert len(checked) == 2 and "Close every" in checked[1]
    assert latest["qa:test:R01:reference_pages"]["attempt"] == 2
    assert latest["qa-verification:test:R01:reference_pages"]["attempt"] == 2


@pytest.mark.parametrize("retried", ["retrieval:R01:text", "qa-source-version"])
def test_a_retried_input_is_answered_again(runner_module, strict_config, tmp_path, retried):
    """An answer belongs to the passages that it read."""
    config = json.loads(strict_config.read_text())
    config["qa"]["contexts"] = ["retrieved"]
    strict_config.write_text(json.dumps(config))
    first, second = "The commission keeps regional offices.", "The board closes the northern depot."
    canonical = first + "\n\n" + second
    hits, answered = [first, second], []

    def server(**kwargs):
        path, body = kwargs["url"].split(":8000")[1], kwargs.get("json", {})
        if path.endswith("/file"):
            return httpx.Response(200, content=Path(config["source"]["path"]).read_bytes())
        if path.endswith("/navigation"):
            return httpx.Response(200, json={"media_id": 7, "available": True, "navigation_version": "v1",
                                             "nodes": [{"id": "chapter"}]})
        if "/versions?" in path:
            return httpx.Response(200, json=[{"media_id": 7, "version_number": 1, "content": canonical, "safe_metadata": {
                "page_map_content_hash": hashlib.sha256(canonical.encode()).hexdigest(),
                "page_map": [{"page_number": 1, "start_char": 0, "end_char": len(canonical)}]}}])
        if path.endswith("/sources"):
            return httpx.Response(200, json=[{"id": "source-7", "workspace_id": "ws", "media_id": 7}])
        if path.endswith("/rag/search"):
            text = hits.pop(0)
            start = canonical.index(text)
            return httpx.Response(200, json={"documents": [{"content": text, "metadata": {
                "media_id": 7, "page_number": 1, "start_char": start, "end_char": start + len(text)}}]})
        if path.endswith("/citations/context"):
            return httpx.Response(200, json={"context": "Verified heading for P1: Ada"})
        if path.endswith("/chat/completions"):
            answered.append(body["messages"][0]["content"])
            content = json.dumps({"summary": "An answer [P1].", "evidence": [
                {"claim": "An answer", "source_span_ids": ["P1"]}]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
        return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], "supported"))

    plan, latest = runner_module.load_plan(strict_config), {}
    for options in ({}, {"resume": True}, {"resume": True, "retry_operations": {retried}}, {"resume": True}):
        with runner_module.Runner(plan, tmp_path / "run", fetch=server, **options) as run:
            latest = {row["operation_id"]: row for row in run.execute(["qa"])}
    assert len(answered) == 2 and first in answered[0]
    assert (second if retried.startswith("retrieval") else first) in answered[1]
    assert latest["qa:test:R01:retrieved"]["attempt"] == latest["qa-verification:test:R01:retrieved"]["attempt"] == 2


@pytest.mark.parametrize(("name", "value"), [
    ("DATABASE_PASSWORD", "swordfish"), ("DATABASE_PASSWORD", "s3cr3t!"), ("DATABASE_PASSWORD", "8461973025"),
    ("SESSION_SECRET", "hunter"), ("SEARCH_API_KEY", "abcdefgh"),
])
def test_short_passwords_are_removed_from_evidence(runner_module, config_file, tmp_path, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    monkeypatch.setenv("REQUIRE_PASSWORD", "true")
    monkeypatch.setenv("PASSWORD_MIN_LENGTH", "2030")
    with runner_module.Runner(runner_module.load_plan(config_file), tmp_path / "run") as run:
        event = run.request("op", "source", "GET", "/x", local=lambda: {"text": f"true in 2030: app:{value}@db"})
        assert run.body(event) == {"text": "true in 2030: app:[REDACTED]@db"}


@pytest.mark.parametrize("value", ["30", "false", "argon"])
def test_ordinary_settings_with_secret_names_do_not_change_evidence(
    runner_module, config_file, tmp_path, monkeypatch, value,
):
    monkeypatch.setenv("ACCESS_TOKEN_SETTING", value)
    monkeypatch.setenv("DATABASE_PASSWORD", "tr0ub4dor-3")
    text = f"By 2030 the {value} commission keeps 30 offices. tr0ub4dor-3"
    plan = {**runner_module.load_plan(config_file), "note": text}
    for resume in (False, True):
        with runner_module.Runner(plan, tmp_path / "run", fetch=lambda **_: None, resume=resume) as run:
            event = run.request("op", "source", "GET", "/x", local=lambda: {"text": text})
            assert run.body(event) == {"text": text.replace("tr0ub4dor-3", "[REDACTED]")}


def test_changed_evidence_files_are_refused(runner_module, config_file, tmp_path):
    from Helper_Scripts.Evals.political_pdf_eval_report import write_report

    plan = runner_module.load_plan(config_file)
    with runner_module.Runner(plan, tmp_path / "run") as run:
        event = run.request("op", "source", "GET", "/x", local=lambda: {"text": "original"})
    write_report(tmp_path / "run")
    path = tmp_path / "run" / event["response_path"]
    path.write_text(path.read_text().replace("original", "improved"))
    with pytest.raises(ValueError, match="changed after it was recorded"):
        write_report(tmp_path / "run")
    with pytest.raises(ValueError, match="changed after it was recorded"), \
            runner_module.Runner(plan, tmp_path / "run", resume=True):
        pass


def test_recovery_resumes_after_an_http_failure(runner_module, strict_config, tmp_path, monkeypatch):
    from argparse import Namespace

    from Helper_Scripts.Evals import recover_political_pdf_checks as recovery

    from tldw_Server_API.app.core import http_client

    text = "Only with approval."
    quote = {"id": "P1", "quote": text, "start_char": 0, "end_char": len(text),
             "source_id": "old", "navigation_version": "v1"}
    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "first") as run:
        for status in ("error", "not_checked"):
            claim = f"Condition {status} [P1]"
            run.request(status, "qa_verification", "POST", "/verify", body={
                "evidence": [quote], "text": claim, "api_provider": "openai", "model": "test-verifier",
            }, local=lambda claim=claim, status=status: _strict_receipt(claim, [quote], status))
    monkeypatch.setattr("Helper_Scripts.common.repo_utils.configure_local_egress", lambda origin: None)
    monkeypatch.setattr(runner_module.Runner, "source", lambda self: [{"outcome": "completed"}])
    monkeypatch.setattr(runner_module.Runner, "canonical_source", lambda self: {
        "source_id": "new", "navigation_version": "v2", "content": text})
    calls = []

    def fetch(**kwargs):
        body = kwargs["json"]
        calls.append(body["text"])
        if len(calls) == 2:
            return httpx.Response(503, json={"detail": "busy"})
        return httpx.Response(200, json=_strict_receipt(body["text"], body["evidence"], "supported"))

    monkeypatch.setattr(http_client, "fetch", fetch)
    args = Namespace(config=strict_config, previous=[tmp_path / "first"], output=tmp_path / "recovery",
                     execute=True, resume=False)
    with pytest.raises(ValueError, match="HTTP failure"):
        recovery.run(args)
    args.resume = True
    recovery.run(args)
    assert len(calls) == 3 and calls[1] == calls[2] != calls[0]


def test_recovery_retries_its_source_check_and_refuses_changed_evidence(
    runner_module, strict_config, tmp_path, monkeypatch,
):
    from argparse import Namespace

    from Helper_Scripts.Evals import recover_political_pdf_checks as recovery

    from tldw_Server_API.app.core import http_client

    text = "Only with approval."
    quote = {"id": "P1", "quote": text, "start_char": 0, "end_char": len(text),
             "source_id": "old", "navigation_version": "v1"}
    with runner_module.Runner(runner_module.load_plan(strict_config), tmp_path / "first") as run:
        event = run.request("error", "qa_verification", "POST", "/verify", body={
            "evidence": [quote], "text": "Condition [P1]", "api_provider": "openai", "model": "test-verifier",
        }, local=lambda: _strict_receipt("Condition [P1]", [quote], "error"))
    monkeypatch.setattr("Helper_Scripts.common.repo_utils.configure_local_egress", lambda origin: None)
    sent = []

    def fetch(**kwargs):
        sent.append(kwargs["url"])
        return httpx.Response(503, json={"detail": "busy"})

    monkeypatch.setattr(http_client, "fetch", fetch)
    args = Namespace(config=strict_config, previous=[tmp_path / "first"], output=tmp_path / "recovery",
                     execute=True, resume=False)
    for args.resume in (False, True):
        sent.clear()
        with pytest.raises(ValueError, match="Source preflight failed"):
            recovery.run(args)
        assert len(sent) == 2

    path = tmp_path / "first" / event["request_path"]
    path.write_text(path.read_text().replace("Condition [P1]", "Condition [P1] "))
    args.execute = False
    with pytest.raises(ValueError, match="changed after it was recorded"):
        recovery.run(args)
