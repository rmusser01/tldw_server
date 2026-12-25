import json
import uuid
from contextlib import contextmanager

import pytest

from tldw_Server_API.app.api.v1.schemas.quizzes import QuizGenerateSource, QuizSourceType
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError
from tldw_Server_API.app.core.DB_Management.media_db.native_class import MediaDatabase
from tldw_Server_API.app.services import quiz_source_resolver as resolver_mod
from tldw_Server_API.app.services.quiz_source_resolver import resolve_quiz_sources


@pytest.fixture(scope="function")
def quizzes_db(tmp_path):
    db_path = tmp_path / "quiz_sources.db"
    db = CharactersRAGDB(str(db_path), client_id=f"test-{uuid.uuid4().hex[:6]}")
    yield db
    db.close_connection()


@pytest.fixture(scope="function")
def media_db(tmp_path):
    db_path = tmp_path / "media_sources.db"
    db = MediaDatabase(str(db_path), client_id=f"test-{uuid.uuid4().hex[:6]}")
    yield db
    db.close_connection()


def _create_attempt_with_missed_question(quizzes_db: CharactersRAGDB) -> tuple[int, int]:
    quiz_id = quizzes_db.create_quiz(name="Renal Quiz")
    question_id = quizzes_db.create_question(
        quiz_id=quiz_id,
        question_type="multiple_choice",
        question_text="Which structure filters blood?",
        correct_answer=1,
        options=["Loop of Henle", "Glomerulus", "Collecting duct"],
        explanation="The glomerulus performs initial blood filtration.",
        source_citations=[{"source_type": "note", "source_id": "renal-note", "quote": "Glomeruli filter blood."}],
        points=2,
    )
    quizzes_db.create_question(
        quiz_id=quiz_id,
        question_type="multiple_choice",
        question_text="Which structure concentrates urine?",
        correct_answer=0,
        options=["Loop of Henle", "Glomerulus", "Collecting duct"],
        explanation="The Loop of Henle builds the medullary gradient.",
        points=1,
    )
    attempt = quizzes_db.start_attempt(quiz_id)
    quizzes_db.submit_attempt(
        int(attempt["id"]),
        answers=[
            {"question_id": question_id, "user_answer": 2, "time_spent_ms": 1400},
        ],
    )
    return int(attempt["id"]), question_id


def test_resolves_note_source_to_evidence_chunks(quizzes_db: CharactersRAGDB, media_db: MediaDatabase):
    note_id = quizzes_db.add_note(title="Cell Theory", content="All living things are made of cells.")

    evidence = resolve_quiz_sources(
        [{"source_type": "note", "source_id": note_id}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert evidence[0]["source_type"] == "note"
    assert evidence[0]["source_id"] == note_id
    assert evidence[0]["text"]


def test_resolves_flashcard_deck_to_card_evidence_chunks(
    quizzes_db: CharactersRAGDB,
    media_db: MediaDatabase,
):
    deck_id = quizzes_db.flashcard_store.add_deck(name="Biology")
    quizzes_db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Mitochondria", "back": "Powerhouse of the cell"})
    quizzes_db.flashcard_store.add_flashcard({"deck_id": deck_id, "front": "Ribosome", "back": "Synthesizes proteins"})

    evidence = resolve_quiz_sources(
        [{"source_type": "flashcard_deck", "source_id": str(deck_id)}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert len(evidence) >= 2


def test_resolves_flashcard_card_source(quizzes_db: CharactersRAGDB, media_db: MediaDatabase):
    card_uuid = quizzes_db.flashcard_store.add_flashcard({"front": "ATP", "back": "Cell energy currency"})

    evidence = resolve_quiz_sources(
        [{"source_type": "flashcard_card", "source_id": card_uuid}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert evidence[0]["source_id"] == card_uuid


def test_deduplicates_duplicate_source_entries(quizzes_db: CharactersRAGDB, media_db: MediaDatabase):
    note_id = quizzes_db.add_note(title="DNA", content="DNA stores genetic information.")

    evidence = resolve_quiz_sources(
        [
            {"source_type": "note", "source_id": note_id},
            {"source_type": "note", "source_id": note_id},
        ],
        db=quizzes_db,
        media_db=media_db,
    )

    assert len(evidence) == 1
    assert evidence[0]["source_type"] == "note"
    assert evidence[0]["source_id"] == note_id


def test_quiz_generate_source_accepts_quiz_attempt_source_types():
    attempt_source = QuizGenerateSource(source_type=QuizSourceType.QUIZ_ATTEMPT, source_id="12")
    question_source = QuizGenerateSource(source_type=QuizSourceType.QUIZ_ATTEMPT_QUESTION, source_id="12:4")

    assert attempt_source.source_type == QuizSourceType.QUIZ_ATTEMPT
    assert question_source.source_type == QuizSourceType.QUIZ_ATTEMPT_QUESTION


def test_resolve_quiz_attempt_source_includes_missed_question_evidence(
    quizzes_db: CharactersRAGDB,
    media_db: MediaDatabase,
):
    attempt_id, _question_id = _create_attempt_with_missed_question(quizzes_db)

    evidence = resolve_quiz_sources(
        [{"source_type": "quiz_attempt", "source_id": str(attempt_id)}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert evidence[0]["source_type"] == "quiz_attempt"
    assert evidence[0]["source_id"] == str(attempt_id)
    assert "Question:" in evidence[0]["text"]
    assert "User answer:" in evidence[0]["text"]
    assert "Correct answer:" in evidence[0]["text"]
    assert "Explanation:" in evidence[0]["text"]


def test_resolve_quiz_attempt_question_source_includes_user_answer_and_citations(
    quizzes_db: CharactersRAGDB,
    media_db: MediaDatabase,
):
    attempt_id, question_id = _create_attempt_with_missed_question(quizzes_db)

    evidence = resolve_quiz_sources(
        [{"source_type": "quiz_attempt_question", "source_id": f"{attempt_id}:{question_id}"}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert len(evidence) == 1
    assert evidence[0]["source_type"] == "quiz_attempt_question"
    assert evidence[0]["source_id"] == f"{attempt_id}:{question_id}"
    assert "Which structure filters blood?" in evidence[0]["text"]
    assert "User answer: 2" in evidence[0]["text"]
    assert "Correct answer: 1" in evidence[0]["text"]
    assert "Source citations:" in evidence[0]["text"]


def test_resolves_media_source_from_latest_transcription_fallback(
    monkeypatch,
    quizzes_db: CharactersRAGDB,
    media_db: MediaDatabase,
):
    monkeypatch.setattr(
        media_db,
        "get_media_by_id",
        lambda media_id, include_deleted=False, include_trash=False: {
            "id": media_id,
            "title": "Renal Lecture",
            "content": "",
        },
    )
    monkeypatch.setattr(
        resolver_mod,
        "get_latest_transcription",
        lambda db, media_id: "Filtered transcript fallback.",
    )

    evidence = resolve_quiz_sources(
        [{"source_type": "media", "source_id": "7"}],
        db=quizzes_db,
        media_db=media_db,
    )

    assert evidence[0]["source_type"] == "media"
    assert evidence[0]["source_id"] == "7"
    assert evidence[0]["label"] == "Renal Lecture"
    assert evidence[0]["text"] == "Filtered transcript fallback."


def _instrument_deck_reader(monkeypatch, read_page):
    @contextmanager
    def open_cursor(_db, _deck, _chars):
        class Cursor:
            offset = 0

            def fetchmany(self, limit):
                rows = read_page(offset=self.offset, limit=limit)
                self.offset += len(rows)
                return rows

        yield Cursor()

    monkeypatch.setattr(resolver_mod, "deck_evidence_cursor", open_cursor)


@pytest.mark.asyncio
async def test_generation_stops_formatting_large_deck_at_prompt_boundary(monkeypatch, quizzes_db, media_db):
    from tldw_Server_API.app.services import quiz_generator

    deck = quizzes_db.flashcard_store.add_deck(name="Science")
    calls = []
    formatted = []
    raw_front = "é" * 16000

    quizzes_db.execute_query(
        """
        WITH RECURSIVE indexes(n) AS (VALUES(0) UNION ALL SELECT n + 1 FROM indexes WHERE n < 10000)
        INSERT INTO flashcards (uuid, deck_id, front, back, created_at)
        SELECT 'c' || n, ?, CASE WHEN n < 2 THEN ? ELSE 'Short' END, '', '2026-01-01' FROM indexes
        """,
        (deck, raw_front), commit=True,
    )
    real_cursor = resolver_mod.deck_evidence_cursor

    @contextmanager
    def measured_cursor(*args):
        with real_cursor(*args) as cursor:
            class Reader:
                def fetchmany(self, limit):
                    page = cursor.fetchmany(limit)
                    calls.append((limit, len(page)))
                    return page
            yield Reader()

    original_build = resolver_mod._build_flashcard_text

    def record(card, *args, **kwargs):
        formatted.append(card["uuid"])
        return original_build(card, *args, **kwargs)

    class ReachedProvider(Exception):
        pass

    async def capture(**kwargs):
        prefix = f"Source: flashcard_deck:{deck} (chunk: c0) [Science]\nFront: "
        second = f"\n\nSource: flashcard_deck:{deck} (chunk: c1) [Science]\nFront: "
        expected = (prefix + raw_front[:11993] + "..." + second + raw_front)[:15000]
        assert expected in kwargs["prompt"]
        raise ReachedProvider

    monkeypatch.setattr(resolver_mod, "deck_evidence_cursor", measured_cursor)
    monkeypatch.setattr(resolver_mod, "_build_flashcard_text", record)
    monkeypatch.setattr(quiz_generator, "_call_quiz_generation_llm", capture)
    with pytest.raises(ReachedProvider):
        await quiz_generator.generate_quiz_from_sources(
            db=quizzes_db, media_db=media_db, sources=[{"source_type": "flashcard_deck", "source_id": str(deck)}],
        )
    assert calls == [(16, 16)]
    assert formatted == ["c0", "c1"]


def test_remaining_item_budget_preserves_card_order_and_validates_later_sources(monkeypatch, quizzes_db, media_db):
    deck = quizzes_db.flashcard_store.add_deck(name="Budget")
    calls = []

    def list_cards(**kwargs):
        start, limit = kwargs["offset"], kwargs["limit"]
        calls.append((start, limit))
        return [{"front": str(i) if i >= 4 else ""} for i in range(start, min(start + limit, 10))]

    _instrument_deck_reader(monkeypatch, list_cards)
    source = {"source_type": "flashcard_deck", "source_id": str(deck)}
    note = {"source_type": "note", "source_id": quizzes_db.add_note(title="N", content="A")}
    items = resolve_quiz_sources([note, source], db=quizzes_db, media_db=media_db, max_items=3)
    assert [(x["chunk_id"], x["label"]) for x in items[1:]] == [(f"{deck}-4", "Budget"), (f"{deck}-5", "Budget")]
    assert calls == [(0, 2), (2, 2), (4, 2)]
    with pytest.raises(ValueError, match="not found"):
        resolve_quiz_sources([source, {"source_type": "note", "source_id": "missing"}],
                             db=quizzes_db, media_db=media_db, max_items=1)


def test_bounded_attempt_pages_read_snapshot_in_missed_order_and_validate_specific_question(quizzes_db, media_db, monkeypatch):
    quiz_id = quizzes_db.create_quiz(name="Attempt")
    ids = [quizzes_db.create_question(quiz_id=quiz_id, question_type="true_false", question_text=f"Q{i}",
                                      correct_answer=True) for i in range(9)]
    attempt = quizzes_db.start_attempt(quiz_id)["id"]
    quizzes_db.submit_attempt(attempt, answers=[
        {"question_id": qid, "user_answer": i < 6} for i, qid in reversed(list(enumerate(ids)))
    ])

    def eager_read(*args, **kwargs):
        pytest.fail("resolver loaded the complete attempt snapshot")

    monkeypatch.setattr(quizzes_db, "get_attempt", eager_read)
    source = {"source_type": "quiz_attempt", "source_id": str(attempt)}
    items = resolve_quiz_sources([source], db=quizzes_db, media_db=media_db, max_items=2)
    assert [x["chunk_id"] for x in items] == [f"{attempt}:{qid}" for qid in ids[6:8]]
    exact = {"source_type": "quiz_attempt_question", "source_id": f"{attempt}:{ids[2]}"}
    assert "Is correct: True" in resolve_quiz_sources([exact], db=quizzes_db, media_db=media_db)[0]["text"]
    with pytest.raises(ValueError, match="question .* not found"):
        resolve_quiz_sources([source, dict(exact, source_id=f"{attempt}:999999")],
                             db=quizzes_db, media_db=media_db, max_items=1)


@pytest.mark.asyncio
async def test_deterministic_generation_keeps_sample_beyond_production_prompt(quizzes_db, media_db, monkeypatch):
    from tldw_Server_API.app.services import quiz_generator

    monkeypatch.setenv("TEST_MODE", "1")
    deck = quizzes_db.flashcard_store.add_deck(name="Samples")
    reads = []

    def list_cards(**kwargs):
        start, limit = kwargs["offset"], kwargs["limit"]
        reads.append((start, limit))
        return [{"uuid": str(i), "front": f"Card-{i} " + "X" * 13000}
                for i in range(start, min(start + limit, 9))]

    _instrument_deck_reader(monkeypatch, list_cards)
    result = await quiz_generator.generate_quiz_from_sources(
        db=quizzes_db, media_db=media_db, num_questions=3,
        sources=[{"source_type": "flashcard_deck", "source_id": str(deck)}],
    )
    for i, question in enumerate(result["questions"]):
        assert f"Card-{i}" in question["source_citations"][0]["quote"]
    assert reads == [(0, 3)]


@pytest.mark.parametrize("runtime", ["sqlite", "postgres"])
def test_snapshot_pages_keep_original_questions_and_duplicate_answer_selection(runtime, request, quizzes_db):
    from tldw_Server_API.app.core.DB_Management.chacha.quiz_attempt_evidence import attempt_evidence_cursor

    db = quizzes_db if runtime == "sqlite" else CharactersRAGDB(
        ":memory:", client_id="evidence-owner", backend=request.getfixturevalue("pg_restricted_backend"),
    )
    try:
        deck = db.flashcard_store.add_deck(name="SQL projection")
        card = db.flashcard_store.add_flashcard({"deck_id": deck, "front": "A", "back": "B"})
        cards = resolve_quiz_sources([{"source_type": "flashcard_deck", "source_id": str(deck)}],
                                     db=db, media_db=None, max_items=1)
        assert cards[0]["chunk_id"] == card and cards[0]["text"] == "Front: A\nBack: B"
        quiz_id = db.create_quiz(name="Snapshot")
        ids = [
            db.create_question(quiz_id=quiz_id, question_type="true_false", question_text=f"Original {n}",
                               correct_answer=True)
            for n in range(4)
        ]
        attempt = db.start_attempt(quiz_id)["id"]

        def page(*, question_id=None, limit=2, offset=0):
            with attempt_evidence_cursor(db, attempt, question_id=question_id, max_text_chars=12000) as cursor:
                if offset:
                    cursor.fetchmany(offset)
                return [
                    (json.loads(row["question"]), json.loads(row["answer"]) if row["answer"] else None)
                    for row in cursor.fetchmany(limit) if row["question"] is not None
                ]

        assert [q["id"] for q, _ in page(offset=2)] == ids[2:]
        assert page(offset=4) == []
        duplicate = {"question_id": ids[1], "user_answer": False}
        valid = [{"question_id": ids[1], "user_answer": True}, {"question_id": ids[3], "user_answer": False}]
        with pytest.raises(InputError, match="distinct question"):
            db.submit_attempt(attempt, answers=[duplicate, *valid])
        assert db.get_attempt(attempt)["completed_at"] is None

        # Only historical snapshots can contain duplicates. Preserve grading on
        # the valid answers and inject the earlier incorrect response on disk.
        graded = db.submit_attempt(attempt, answers=valid)["answers"]
        legacy = [{**graded[0], "user_answer": False, "is_correct": False}, *graded]
        db.execute_query("UPDATE quiz_attempts SET answers = ? WHERE id = ?",
                         (json.dumps(legacy), attempt), commit=True)
        db.update_question(ids[3], {"question_text": "Revised", "expected_version": 1})
        selected = page()
        assert [(q["id"], q["question_text"], a["is_correct"]) for q, a in selected] == [
            (ids[3], "Original 3", False),
        ]
        assert page(question_id=ids[1])[0][1]["is_correct"] is False
        assert page(question_id=999999) == []
        with attempt_evidence_cursor(db, 999999, question_id=None, max_text_chars=12000) as cursor:
            assert not cursor.fetchmany(1)

        # Before paging the normal reader accepted malformed text as a missing
        # field and preserved insertion order in structured matching answers.
        mapping = {"longer-first": "first", "a": "second"}
        questions = [{"id": 7, "question_text": "Match", "correct_answer": mapping, "options": ["X" * 150000]}]
        db.execute_query("UPDATE quiz_attempts SET questions_snapshot = ?, answers = ? WHERE id = ?",
                         (json.dumps(questions), "{broken", attempt), commit=True)
        evidence = resolve_quiz_sources([{"source_type": "quiz_attempt", "source_id": str(attempt)}],
                                        db=db, media_db=None)
        assert evidence[0]["text"].endswith(f"Correct answer: {mapping}")
        with attempt_evidence_cursor(db, attempt, question_id=None, max_text_chars=32) as cursor:
            [row] = cursor.fetchmany(2)
        assert len(row["question"]) < 300 and "options" not in row["question"]
        for invalid in ("{}", "not JSON"):
            db.execute_query("UPDATE quiz_attempts SET questions_snapshot = ? WHERE id = ?",
                             (invalid, attempt), commit=True)
            assert page() == []
    finally:
        if db is not quizzes_db:
            db.close_connection()


@pytest.mark.asyncio
async def test_osce_still_checks_sources_outside_deterministic_sample(quizzes_db, media_db, monkeypatch):
    from tldw_Server_API.app.services import quiz_generator

    monkeypatch.setenv("TEST_MODE", "1")
    first = quizzes_db.add_note(title="First", content="A biopsy provides a tissue sample for analysis.")
    last = quizzes_db.add_note(title="Last", content="Assess symptoms at regular intervals.")
    sources = [{"source_id": note, "source_type": "note"} for note in (first, last)]
    result = await quiz_generator.generate_quiz_from_sources(
        db=quizzes_db, media_db=media_db, sources=sources, num_stations=1, generation_profile="osce_scenario",
    )
    assert len(result["osce_stations"]) == 1
    with pytest.raises(ValueError, match="not found"):
        await quiz_generator.generate_quiz_from_sources(
            db=quizzes_db, media_db=media_db, generation_profile="osce_scenario",
            sources=[*sources, {"source_type": "note", "source_id": "absent-note"}],
        )


@pytest.mark.parametrize("budget", [1, 6, 39, 40, 53, 99, 500, "header", "first_char"])
def test_budget_matches_formatted_prefix_including_headers_and_separators(quizzes_db, media_db, budget, monkeypatch):
    from tldw_Server_API.app.services.quiz_generator import _build_content_from_evidence

    deck = quizzes_db.flashcard_store.add_deck(name="  🐦  ")
    for front in ("a", " b c ", "a\nb"):
        quizzes_db.flashcard_store.add_flashcard({"deck_id": deck, "front": front, "back": "Beta"})
    source = [{"source_type": "flashcard_deck", "source_id": str(deck)}]
    all_items = resolve_quiz_sources(source, db=quizzes_db, media_db=media_db)
    header = _build_content_from_evidence(all_items[:1]).split("\n", 1)[0] + "\n"
    if budget == "header":
        budget = len(header)
    elif budget == "first_char":
        budget = len(header) + 1
    bounded = resolve_quiz_sources(source, db=quizzes_db, media_db=media_db, max_content_chars=budget)
    monkeypatch.setattr("tldw_Server_API.app.services.quiz_generator.MAX_CONTENT_CHARS", budget)
    if budget <= len(header):
        for items in (all_items, bounded):
            with pytest.raises(ValueError, match="no usable content"):
                _build_content_from_evidence(items)
        return
    rendered = _build_content_from_evidence(bounded)
    assert rendered == _build_content_from_evidence(all_items)
    assert len(rendered) <= budget
    if budget == len(header) + 1:
        assert rendered == header + all_items[0]["text"][0]

def test_bounded_sources_match_the_eager_render_at_every_budget(quizzes_db, media_db, monkeypatch):
    """Every budget, so separators and later headers are boundaries too, not just the first header."""
    from tldw_Server_API.app.services.quiz_generator import _build_content_from_evidence

    deck = quizzes_db.flashcard_store.add_deck(name="  🐦  ")
    for front in ("a", " b c ", "a\nb"):
        quizzes_db.flashcard_store.add_flashcard({"deck_id": deck, "front": front, "back": "Beta"})
    source = [{"source_type": "flashcard_deck", "source_id": str(deck)}]
    all_items = resolve_quiz_sources(source, db=quizzes_db, media_db=media_db)
    full = _build_content_from_evidence(all_items)
    for budget in range(1, len(full) + 2):
        bounded = resolve_quiz_sources(source, db=quizzes_db, media_db=media_db, max_content_chars=budget)
        monkeypatch.setattr("tldw_Server_API.app.services.quiz_generator.MAX_CONTENT_CHARS", budget)
        try:
            eager = _build_content_from_evidence(all_items)
        except ValueError as exc:
            assert "no usable content" in str(exc), budget
            with pytest.raises(ValueError, match="no usable content"):
                _build_content_from_evidence(bounded)
            continue
        rendered = _build_content_from_evidence(bounded)
        assert rendered == eager, budget
        assert len(rendered) <= budget, budget

@pytest.mark.asyncio
async def test_osce_checks_chunkless_quote_against_cards_beyond_prompt(quizzes_db, media_db, monkeypatch):
    from tldw_Server_API.app.services import osce_generator, quiz_generator

    deck = quizzes_db.flashcard_store.add_deck(name="Science")
    cards = [
        {"uuid": "a", "front": "Repeated quote. " + "A" * 12000},
        {"uuid": "b", "front": "B" * 11000},
        {"uuid": "c", "front": "Repeated quote. Hidden tail."},
    ]

    def list_cards(**kwargs):
        return cards[kwargs["offset"]:kwargs["offset"] + kwargs["limit"]]

    _instrument_deck_reader(monkeypatch, list_cards)
    source = {"source_type": "flashcard_deck", "source_id": str(deck)}

    async def ambiguous_station(**kwargs):
        assert "Hidden tail." not in kwargs["prompt"]
        station = osce_generator._build_test_mode_station(
            evidence=[{**source, "text": "Repeated quote."}], station_index=1,
        )
        return {"stations": [station]}

    monkeypatch.setattr(quiz_generator, "_call_quiz_generation_llm", ambiguous_station)
    with pytest.raises(osce_generator.OsceCitationError, match="ambiguous citation evidence"):
        await quiz_generator.generate_quiz_from_sources(
            db=quizzes_db, media_db=media_db, sources=[source], generation_profile="osce_scenario",
        )


def test_deck_cursor_bounds_large_fields_and_preserves_python_whitespace(quizzes_db):
    from tldw_Server_API.app.core.DB_Management.chacha.quiz_evidence_read import deck_evidence_cursor

    store = quizzes_db.flashcard_store
    deck = store.add_deck(name="Large fields")
    front = "\u2003" * 40000 + "Alpha" + " " * 300 + "Beta"
    store.add_flashcard({"deck_id": deck, "front": front, "back": "ß" * 40000, "notes": "N" * 50000})
    with deck_evidence_cursor(quizzes_db, deck, 24) as cursor:
        [row] = cursor.fetchmany(2)
    selected = dict(row)
    assert set(selected) == {"uuid", "front", "back", "notes", "extra"}
    assert selected["front"] == front.strip()[:25] and len(selected["back"]) == len(selected["notes"]) == 25
    items = resolve_quiz_sources([{"source_type": "flashcard_deck", "source_id": str(deck)}],
                                 db=quizzes_db, media_db=None, max_chars_per_item=24)
    assert items[0]["text"] == ("Front: " + front.strip())[:24] + "..."


def test_deck_cursor_keeps_snapshot_across_concurrent_reschedule(quizzes_db, tmp_path, monkeypatch):
    store = quizzes_db.flashcard_store
    deck = store.add_deck(name="Paging")
    ids = [store.add_flashcard({"deck_id": deck, "front": f"Card {i}", "back": "Back"}) for i in range(18)]
    for i, card in enumerate(ids, start=1):
        quizzes_db.execute_query("UPDATE flashcards SET due_at = ? WHERE uuid = ?", (f"2025-06-{i:02}", card),
                                commit=True)
    original = resolver_mod.deck_evidence_cursor
    other = CharactersRAGDB(str(tmp_path / "quiz_sources.db"), client_id="writer")
    reads = []

    @contextmanager
    def rescheduling_cursor(*args):
        with original(*args) as cursor:
            class Reader:
                def fetchmany(self, limit):
                    page = cursor.fetchmany(limit)
                    reads.append(len(page))
                    if len(reads) == 1:
                        other.execute_query("UPDATE flashcards SET due_at = ? WHERE uuid = ?",
                                            ("2026-01-01", ids[0]), commit=True)
                    return page
            yield Reader()

    monkeypatch.setattr(resolver_mod, "deck_evidence_cursor", rescheduling_cursor)
    try:
        items = resolve_quiz_sources([{"source_type": "flashcard_deck", "source_id": str(deck)}],
                                     db=quizzes_db, media_db=None, max_items=19)
        assert reads == [16, 2] and [item["chunk_id"] for item in items] == ids
    finally:
        other.close_connection()


def test_attempt_projection_avoids_large_fields_and_charges_only_rendered_text(quizzes_db, monkeypatch):
    from tldw_Server_API.app.core.DB_Management.chacha.quiz_attempt_evidence import attempt_evidence_cursor
    from tldw_Server_API.app.services import quiz_generator

    quiz_id = quizzes_db.create_quiz(name="Projection")
    attempt = quizzes_db.start_attempt(quiz_id)["id"]
    source = [{"source_type": "quiz_attempt", "source_id": str(attempt)}]
    long = "Z" * 150000
    ids = [1, 2, 3]
    questions = [{"id": i, "question_text": long, "options": [long], "source_citations": [{"quote": long}]}
                 for i in ids]
    answers = [{"question_id": i, "user_answer": [long], "is_correct": False} for i in ids]
    quizzes_db.execute_query("UPDATE quiz_attempts SET questions_snapshot = ?, answers = ? WHERE id = ?",
                             (json.dumps(questions), json.dumps(answers), attempt), commit=True)
    with attempt_evidence_cursor(quizzes_db, attempt, question_id=None, max_text_chars=24) as cursor:
        [row] = cursor.fetchmany(1)
    assert row["answer"] is None and len(row["question"]) < 100

    small = [{"id": i, "question_text": "Question", "correct_answer": ""} for i in ids]
    quizzes_db.execute_query("UPDATE quiz_attempts SET questions_snapshot = ?, answers = ? WHERE id = ?",
                             (json.dumps(small), "[]", attempt), commit=True)
    original = resolve_quiz_sources(source, db=quizzes_db, media_db=None)
    assert original[0]["text"] == "Question: Question\nCorrect answer:"
    bounded = resolve_quiz_sources(source, db=quizzes_db, media_db=None, max_content_chars=90)
    monkeypatch.setattr(quiz_generator, "MAX_CONTENT_CHARS", 90)
    assert quiz_generator._build_content_from_evidence(original) == quiz_generator._build_content_from_evidence(bounded)


def test_pre16_pg_array_validation_recovers_only_invalid_json():
    from unittest.mock import MagicMock

    from psycopg.errors import InsufficientPrivilege, InvalidTextRepresentation

    from tldw_Server_API.app.core.DB_Management.chacha.quiz_attempt_evidence import _postgres_snapshot_arrays

    db = MagicMock()
    db.get_connection.return_value._connection.info.server_version = 150000
    conn = db.transaction.return_value.__enter__.return_value
    raw = conn._connection
    raw.info.transaction_status.name = "INTRANS"
    cursor = raw.cursor.return_value.__enter__.return_value
    cursor.execute.side_effect = [None, InvalidTextRepresentation()]
    cursor.fetchone.return_value = {"kind": "array"}
    assert _postgres_snapshot_arrays(db, 7) == ("CAST(qa.questions_snapshot AS json)", "NULL::json")
    assert raw.transaction.call_count == 2
    db.transaction.assert_called_with(preserve_existing=True)
    cursor.execute.side_effect = InsufficientPrivilege()
    with pytest.raises(InsufficientPrivilege):
        _postgres_snapshot_arrays(db, 7)


@pytest.mark.parametrize("question_id", [None, 8])
def test_pg_statement_translation_preserves_ordered_json_and_bindings(monkeypatch, question_id):
    from unittest.mock import MagicMock

    from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
    from tldw_Server_API.app.core.DB_Management.chacha import quiz_attempt_evidence
    from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext

    db = MagicMock()
    db.backend_type = BackendType.POSTGRESQL
    db.client_id = "evidence-owner"
    db.get_connection.return_value._connection.info.server_version = 180000
    captured = []

    @contextmanager
    def prepare(_db, query, params):
        captured.append(ChaChaContext.prepare_statement(db, query, params))
        yield None

    monkeypatch.setattr(quiz_attempt_evidence, "evidence_cursor", prepare)
    with quiz_attempt_evidence.attempt_evidence_cursor(db, 4, question_id=question_id, max_text_chars=15):
        pass
    [(sql, bindings)] = captured
    assert "IS JSON ARRAY" in sql and "json_array_elements" in sql and "jsonb" not in sql
    assert "quiz.client_id = %s" in sql and "WITH ORDINALITY" in sql
    assert bindings[:-1] == (4, "evidence-owner", *((question_id,) if question_id else ()), 15)


def test_database_sorts_attempt_positions_before_formatting_snapshot_payloads(quizzes_db):
    from tldw_Server_API.app.core.DB_Management.chacha.quiz_attempt_evidence import attempt_evidence_cursor

    quiz_id = quizzes_db.create_quiz(name="Projection order")
    attempt = quizzes_db.start_attempt(quiz_id)["id"]
    questions = [{"id": i, "question_text": f"Question-{i}-" + "X" * 300} for i in range(100)]
    quizzes_db.execute_query("UPDATE quiz_attempts SET questions_snapshot = ? WHERE id = ?",
                             (json.dumps(questions), attempt), commit=True)
    measured = set()

    def observed_trim(value, spaces):
        if value is None:
            return None
        measured.add(value)
        return value.strip(spaces)

    conn = quizzes_db.get_connection()
    conn.create_function("trim", 2, observed_trim)
    try:
        with attempt_evidence_cursor(quizzes_db, attempt, question_id=None, max_text_chars=30) as cursor:
            assert [json.loads(row["question"])["id"] for row in cursor.fetchmany(2)] == [0, 1]
            # sqlite3's cursor can step one row ahead after returning a page.
            assert 2 <= len(measured) <= 3
            assert [json.loads(row["question"])["id"] for row in cursor.fetchmany(2)] == [2, 3]
            assert 4 <= len(measured) <= 5
    finally:
        conn.create_function("trim", 2, None)
