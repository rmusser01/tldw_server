"""Exercise provider output through quiz generation, storage and ordinary attempt grading."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.endpoints import quizzes
from tldw_Server_API.app.core.Claims_Extraction.artifact_verification import ArtifactVerificationResult
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.chacha.operation_scope import ChaChaOperationMiddleware
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.core.DB_Management.media_db.repositories.media_repository import MediaRepository
from tldw_Server_API.app.services import quiz_generator as generator
from tldw_Server_API.app.services.osce_generator import build_osce_generation_prompt

pytestmark = pytest.mark.integration
OPTIONS = ["Amber", "Blue", "Cyan", "Dune"]


@pytest.fixture(params=["sqlite", "postgres"])
def quiz_store(request, tmp_path):
    backend = None
    if request.param == "postgres":
        backend = DatabaseBackendFactory.create_backend(request.getfixturevalue("pg_database_config"))
    db = CharactersRAGDB(tmp_path / "quizzes.db", client_id="73015", backend=backend)
    try:
        yield db
    finally:
        db.close_all_connections()
        if backend is not None:
            backend.get_pool().close_all()


@pytest.fixture
def media_store(tmp_path):
    db = MediaDatabase(str(tmp_path / "media.db"), client_id="73015")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.fixture
def generate(quiz_store, media_store, monkeypatch):
    app = FastAPI()
    app.add_middleware(ChaChaOperationMiddleware)
    app.include_router(quizzes.router, prefix="/api/v1")
    app.dependency_overrides[quizzes.get_chacha_db_for_user] = lambda: quiz_store
    app.dependency_overrides[quizzes.get_media_db_for_user] = lambda: media_store
    observed = {}
    questions = []

    async def provider(**kwargs):
        observed["prompt"] = kwargs["prompt"]
        return json.dumps({"questions": questions})

    async def verify(**kwargs):
        observed["documents"] = kwargs["source_documents"]
        return ArtifactVerificationResult(verdict="grounded", report={}, unit_results=[])

    monkeypatch.setattr(generator, "is_test_mode", lambda: False)
    monkeypatch.setattr(generator, "_call_quiz_generation_llm", provider)
    monkeypatch.setattr(generator, "verify_generated_artifact_against_sources", verify)
    with TestClient(app) as client:

        def call(sources, rows, **settings):
            questions[:] = rows
            observed.clear()
            response = client.post(
                "/api/v1/quizzes/generate",
                json={"sources": sources, "num_questions": len(rows), **settings},
            )
            return response, observed

        yield call


def choice(**changes):
    return {"question_type": "multiple_choice", "question_text": "Which mineral?", "options": OPTIONS, **changes}


def note(db, title, content):
    return {"source_type": "note", "source_id": db.add_note(title=title, content=content)}


def test_bad_provider_keys_never_create_a_quiz(quiz_store, generate):
    source = note(quiz_store, "Samples", "The mineral is blue.")
    valid = choice(correct_answer=1, source_citations=[source])
    for invalid in (
        choice(),
        choice(correct_answer=9),
        choice(correct_answer="unlisted"),
        choice(correct_answer="E", options=OPTIONS + ["Elm"]),
        choice(correct_answer=1.5),
        choice(correct_answer=True),
        choice(correct_answer="Blue", options=["Blue", "BLUE", "Cyan"]),
        choice(correct_answer="B", options=["B", "Rose", "Lime"]),
        choice(correct_answer=1, options=["Amber", "", "Blue"]),
        {"question_type": "true_false"},
        {"question_type": "true_false", "correct_answer": "uncertain"},
        {"question_type": "fill_blank"},
        {"question_type": "fill_blank", "correct_answer": "  "},
        {"question_type": "fill_blank", "correct_answer": {"answer": "blue"}},
    ):
        bad = {"question_text": "The mineral is ___.", "source_citations": [source], **invalid}
        response, observed = generate([source], [valid, bad])
        assert response.status_code == 400, (invalid, response.text)  # nosec B101 - pytest assertion
        assert "documents" not in observed  # nosec B101 - pytest assertion
    assert quiz_store.list_quizzes()["count"] == 0  # nosec B101 - pytest assertion


def test_legacy_answer_aliases_round_trip_through_grading(quiz_store, generate):
    source = note(quiz_store, "Samples", "The mineral is blue.")
    rows, answers = [], []
    for kind, pairs in (
        ("multiple_choice", [(0, 0), (2, 2), (2.0, 2), ("2", 2), ("b", 1), (" cYaN ", 2)]),
        (
            "true_false",
            [(True, "true"), ("YES", "true"), (1, "true"), ("n", "false"), (False, "false"), ("0", "false")],
        ),
        ("fill_blank", [(" blue ", "blue")]),
    ):
        for value, expected in pairs:
            rows.append(
                {
                    **choice(correct_answer=value, source_citations=[{"quote": "blue"}]),
                    "question_text": "Sample ___",
                    "question_type": kind,
                }
            )
            answers.append(expected)
    response, _ = generate([source], rows)
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    quiz_id = response.json()["quiz"]["id"]
    questions = quiz_store.list_questions(quiz_id, include_answers=True, limit=None)["items"]
    assert [q["correct_answer"] for q in questions] == answers  # nosec B101 - pytest assertion
    attempt = quiz_store.start_attempt(quiz_id)
    grade = quiz_store.submit_attempt(
        attempt["id"], [{"question_id": q["id"], "user_answer": a} for q, a in zip(questions, answers, strict=True)]
    )
    assert grade["score"] == grade["total_possible"] == len(answers)  # nosec B101 - pytest assertion


def test_citations_and_claims_use_only_presented_evidence(quiz_store, generate):
    sources = [note(quiz_store, label, (label + " text ") * 1600) for label in ("First", "Second", "Omitted")]
    first, second, omitted = sources
    excluded = {**omitted, "chunk_id": omitted["source_id"]}
    for citation in (
        excluded,
        {},
        None,
        {"quote": "First"},
        {"source_type": "note"},
        {"source_id": first["source_id"]},
        {**first, "chunk_id": second["source_id"]},
        {**second, "chunk_id": "unknown"},
    ):
        response, observed = generate(sources, [choice(correct_answer="B", source_citations=[first, citation])])
        assert response.status_code == 422, (citation, response.text)  # nosec B101 - pytest assertion
        assert "documents" not in observed  # nosec B101 - pytest assertion
    assert quiz_store.list_quizzes()["count"] == 0  # nosec B101 - pytest assertion
    response, observed = generate(
        sources, [choice(correct_answer="B", source_citations=[first, {**second, "chunk_id": second["source_id"]}])]
    )
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    prompt = observed["prompt"]
    assert omitted["source_id"] not in prompt  # nosec B101 - pytest assertion
    assert "Omitted text" not in prompt  # nosec B101 - pytest assertion
    assert [doc.metadata["source_id"] for doc in observed["documents"]] == [first["source_id"], second["source_id"]]  # nosec B101 - pytest assertion
    assert all(doc.content in prompt for doc in observed["documents"])  # nosec B101 - pytest assertion
    assert response.json()["quiz"]["source_bundle_json"] == sources  # nosec B101 - pytest assertion


def test_numeric_source_identity_matches_evidence_in_planned_generation(quiz_store, media_store, generate):
    media_id, _, _ = MediaRepository.from_legacy_db(media_store).add_media_with_keywords(
        title="Mineral", media_type="document", content="The mineral is blue.", keywords=[]
    )
    source = {"source_type": "media", "source_id": str(media_id).zfill(3)}
    identity = {"source_type": "media", "source_id": str(media_id)}
    conflicting = choice(
        correct_answer="B", source_citations=[{**identity, "chunk_id": str(media_id), "media_id": media_id + 1}]
    )
    rejection, observed = generate([source], [conflicting])
    assert rejection.status_code == 422, rejection.text  # nosec B101 - pytest assertion
    assert "documents" not in observed  # nosec B101 - pytest assertion
    assert quiz_store.list_quizzes()["count"] == 0  # nosec B101 - pytest assertion
    row = choice(correct_answer="B", source_citations=[{**identity, "chunk_id": str(media_id), "media_id": media_id}])
    response, observed = generate(
        [source], [row], question_plan=[{"question_type": "multiple_choice", "count": 1, "option_count": 4}]
    )
    assert response.status_code == 200, response.text  # nosec B101 - pytest assertion
    assert json.dumps(identity) in observed["prompt"]  # nosec B101 - pytest assertion
    question = quiz_store.list_questions(response.json()["quiz"]["id"], include_answers=True)["items"][0]
    assert question["correct_answer"] == 1  # nosec B101 - pytest assertion
    assert question["source_citations"][0]["media_id"] == media_id  # nosec B101 - pytest assertion
    assert question["source_citations"][0]["source_id"] == str(media_id)  # nosec B101 - pytest assertion


@pytest.mark.parametrize("limit", ["resolver", "header"])
def test_unseen_sources_never_authorize_citations(quiz_store, generate, monkeypatch, limit):
    first = note(quiz_store, "One", "First fact.")
    second = note(quiz_store, "Two", "Second fact.")
    if limit == "resolver":
        resolve = generator.resolve_quiz_sources
        monkeypatch.setattr(generator, "resolve_quiz_sources", lambda *args, **kw: resolve(*args, max_items=1, **kw))
    else:

        def header(source, label):
            identifier = source["source_id"]
            return f"Source: note:{identifier} (chunk: {identifier}) [{label}]"

        allowance = len(header(first, "One") + "\nTitle: One\n\nFirst fact.\n\n" + header(second, "Two") + "\n")
        monkeypatch.setattr(generator, "MAX_CONTENT_CHARS", allowance)
    response, observed = generate([first, second], [choice(correct_answer=1, source_citations=[second])])
    assert response.status_code == 422, response.text  # nosec B101 - pytest assertion
    assert second["source_id"] not in observed["prompt"]  # nosec B101 - pytest assertion
    assert quiz_store.list_quizzes()["count"] == 0  # nosec B101 - pytest assertion


def test_osce_caller_receives_plain_evidence_text():
    source = {"source_type": "note", "source_id": "study-note"}
    prompt = build_osce_generation_prompt(
        evidence=[{**source, "text": "A fictional scenario."}],
        normalized_sources=[source],
        num_stations=1,
        difficulty="medium",
        focus_topics=[],
    )
    content = prompt.partition("Source evidence:\n")[2].partition("\n\nRequirements:")[0]
    assert content == "Source: note:study-note\nA fictional scenario."  # nosec B101 - pytest assertion


def test_deck_citation_uses_a_card_from_the_presented_part_of_the_deck(quiz_store, media_store, generate):
    deck_id = quiz_store.flashcard_store.add_deck(name="Minerals")
    source = {"source_type": "flashcard_deck", "source_id": str(deck_id)}
    for color in ("Amber", "Blue", "Cyan"):
        quiz_store.flashcard_store.add_flashcard(
            {"deck_id": deck_id, "front": color, "back": (color + " example ") * 1500}
        )
    evidence = generator.resolve_quiz_sources([source], db=quiz_store, media_db=media_store)
    first, _, omitted = evidence
    for item, expected in ((omitted, 422), (first, 200)):
        citation = {**source, "chunk_id": item["chunk_id"]}
        response, observed = generate([source], [choice(correct_answer=1, source_citations=[citation])])
        assert response.status_code == expected, response.text  # nosec B101 - pytest assertion
        assert omitted["chunk_id"] not in observed["prompt"]  # nosec B101 - pytest assertion
    assert quiz_store.list_quizzes()["count"] == 1  # nosec B101 - pytest assertion
