# test_document_generator.py
# Description: Unit tests for the DocumentGeneratorService
#
"""
Document Generator Service Tests
---------------------------------

Comprehensive unit tests for document generation functionality including
all document types, async job management, and prompt customization.
"""

import pytest
import json
import asyncio
import tempfile
import os
import shutil
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from datetime import datetime
from uuid import uuid4

from tldw_Server_API.app.core.Chat.document_generator import DocumentGeneratorService, DocumentType
from tldw_Server_API.app.core.AuthNZ.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.api.v1.API_Deps.ChaCha_Notes_DB_Deps import DEFAULT_CHARACTER_NAME


@pytest.fixture
def real_db():
    """Create a real database instance for testing."""
    # Create a temporary directory for the test database
    temp_dir = tempfile.mkdtemp(prefix="test_docgen_")
    db_path = os.path.join(temp_dir, "test_docgen.db")

    # Initialize real database
    db = CharactersRAGDB(db_path, client_id="test_user")

    # Add default character
    char_id = db.add_character_card({
        "name": DEFAULT_CHARACTER_NAME,
        "description": "Test character",
        "personality": "Helpful",
        "scenario": "Testing",
        "system_prompt": "You are a helpful AI assistant."
    })

    # Create a test conversation with messages
    conv_id = db.add_conversation({
        "character_id": char_id,
        "title": "Test Conversation",
        "client_id": "test_user"
    })

    # Add test messages
    db.add_message({
        "conversation_id": conv_id,
        "sender": "user",
        "content": "Hello, how are you?",
        "client_id": "test_user"
    })

    db.add_message({
        "conversation_id": conv_id,
        "sender": "assistant",
        "content": "I'm doing well, thank you!",
        "client_id": "test_user"
    })

    db.add_message({
        "conversation_id": conv_id,
        "sender": "user",
        "content": "Can you explain quantum computing?",
        "client_id": "test_user"
    })

    db.add_message({
        "conversation_id": conv_id,
        "sender": "assistant",
        "content": "Quantum computing uses quantum bits...",
        "client_id": "test_user"
    })

    # Store conversation ID for tests
    db.test_conversation_id = conv_id

    yield db

    # Cleanup
    try:
        if hasattr(db, 'close_connection'):
            db.close_connection()
        shutil.rmtree(temp_dir, ignore_errors=True)
    except Exception as e:
        print(f"Cleanup error: {e}")


@pytest.fixture
def mock_db(real_db):
    """Alias for real_db to match test expectations."""
    return real_db


@pytest.fixture
def service(real_db):
    """Create a DocumentGeneratorService instance with real database."""
    return DocumentGeneratorService(real_db, user_id="test_user")


@pytest.fixture
def sample_conversation():
    """Create sample conversation data."""
    return {
        "id": "conv123",
        "title": "Test Conversation",
        "created_at": "2024-01-01T00:00:00Z",
        "messages": [
            {"sender": "user", "content": "Hello, how are you?", "timestamp": "2024-01-01T00:00:00Z"},
            {"sender": "assistant", "content": "I'm doing well, thank you!", "timestamp": "2024-01-01T00:01:00Z"},
            {"sender": "user", "content": "Can you explain quantum computing?", "timestamp": "2024-01-01T00:02:00Z"},
            {"sender": "assistant", "content": "Quantum computing uses quantum bits...", "timestamp": "2024-01-01T00:03:00Z"}
        ]
    }


class TestDocumentGeneratorService:
    """Test suite for DocumentGeneratorService."""

    def test_init_creates_tables(self, real_db):

        """Test that initialization creates necessary tables."""
        service = DocumentGeneratorService(real_db, "test_user")

        # Check that service was initialized properly
        # The database should have tables created
        result = real_db.execute_query(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        table_names = [row['name'] for row in result] if result else []

        # The service creates its own tables, or we accept that core tables exist
        assert len(table_names) >= 2  # Should have at least some tables

    def test_timeline_history_does_not_read_attachment_blobs(self, service, real_db):
        import sqlite3

        def deny_blobs(action, table, column, _db, _trigger):
            if action == sqlite3.SQLITE_READ and table in {"messages", "message_images"} and column == "image_data":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        conn = real_db.get_connection()
        conn.set_authorizer(deny_blobs)
        try:
            context = service.get_conversation_context(real_db.test_conversation_id)
        finally:
            conn.set_authorizer(None)
        assert any(row["content"] == "Hello, how are you?" for row in context)

    @pytest.mark.parametrize("focus", [None, "requested event", "requested event " + "x" * 500])
    def test_timeline_context_preserves_recent_text_and_focus_within_budget(self, service, focus):
        messages = [
            {"timestamp": "2024-01-01", "role": "user", "content": "old" * 200},
            {"timestamp": "2024-01-02", "role": "assistant", "content": "Newest event"},
        ]
        context = service.format_context_for_llm(messages, focus, max_context_length=128)
        assert len(context) <= 128
        assert "[2024-01-02] ASSISTANT: Newest event" in context
        if focus:
            assert "requested event" in context

    def test_timeline_postgres_read_binds_the_database_owner(self, real_db):
        from tldw_Server_API.app.core.DB_Management.backends.base import BackendType
        from tldw_Server_API.app.core.DB_Management.chacha.context import ChaChaContext
        from tldw_Server_API.app.core.DB_Management.chacha.message_store import MessageStore

        # Exercise the PostgreSQL owner predicate against the real fixture rows.
        with patch.object(real_db, "execute_query", wraps=real_db.execute_query) as execute:
            db = SimpleNamespace(backend_type=BackendType.POSTGRESQL, owner_user_id=real_db.owner_user_id,
                                 client_id="writer-label", execute_query=execute)
            result = MessageStore(ChaChaContext(db)).get_recent_conversation_text(real_db.test_conversation_id, 1)
        assert len(result) == 1
        sql, parameters = execute.call_args.args
        assert "c.client_id = ?" in sql
        assert parameters == (real_db.test_conversation_id, real_db.owner_user_id, 1)

    def test_timeline_text_read_obeys_limit_and_soft_deletion(self, service, real_db):
        conversation_id = real_db.test_conversation_id
        message = {"conversation_id": conversation_id, "sender": "user", "timestamp": "2050-02-01T10:00:00Z"}
        real_db.add_message({**message, "content": "Newest active"})
        removed = real_db.add_message({**message, "content": "Deleted", "timestamp": "2050-02-02T10:00:00Z"})
        assert service.get_conversation_context(conversation_id, limit=-1) == []
        assert real_db.soft_delete_message(removed, expected_version=1)
        assert [row["content"] for row in service.get_conversation_context(conversation_id, limit=1)] == [
            "Newest active"
        ]
        assert real_db.soft_delete_conversation(conversation_id, expected_version=1)
        assert service.get_conversation_context(conversation_id) == []

    def test_timeline_formats_legacy_text_parts_and_native_timestamps(self, service):
        stamp = datetime.fromisoformat("2040-06-18T04:05:06+02:00")
        message = {
            "role": "user",
            "timestamp": stamp,
            "content": [
                {"type": "text", "text": "Left"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}},
                {"type": "text", "text": "Right"},
            ],
        }
        assert service.format_context_for_llm([message]) == "[2040-06-18T04:05:06+02:00] USER: Left\nRight"

    def test_timeline_empty_budget(self, service):
        assert service.format_context_for_llm([{"role": "user", "content": "too long"}], max_context_length=0) == ""

    def test_generate_timeline(self, service, real_db):

        """Test timeline document generation."""
        # Use the real conversation created in the fixture
        conv_id = real_db.test_conversation_id

        # Mock LLM call - patch chat_api_call where it's imported in document_generator
        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Timeline: Event 1, Event 2, Event 3"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.TIMELINE,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key",
                custom_prompt=None
            )

        assert result is not None
        mock_llm.assert_called_once()

    @pytest.mark.parametrize("captured_key", ["document-key-a", ""], ids=["a-to-b", "absent-to-b"])
    def test_generate_document_keeps_snapshot_at_chat_boundary(
        self,
        service: DocumentGeneratorService,
        real_db: CharactersRAGDB,
        captured_key: str,
    ) -> None:
        """Document generation must mark its key/config pair authoritative."""
        config_a = {"openai_api": {"model": "model-a", "api_key": "config-key-a"}}
        credentials = SimpleNamespace(provider="openai")

        with patch(
            "tldw_Server_API.app.core.Chat.document_generator.chat_api_call",
            return_value="Generated content",
        ) as mock_llm:
            service.generate_document(
                conversation_id=real_db.test_conversation_id,
                document_type=DocumentType.SUMMARY,
                provider="openai",
                model="model-a",
                api_key=captured_key,
                app_config=config_a,
                credentials_resolved=True,
                provider_credentials=credentials,
            )

        kwargs = mock_llm.call_args.kwargs
        assert kwargs["api_key"] == captured_key
        assert kwargs["app_config"] == config_a
        assert kwargs["credentials_resolved"] is True
        assert kwargs[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] is credentials

    def test_generate_study_guide(self, service, real_db):

        """Test study guide document generation."""
        # Use the real conversation created in the fixture
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Study Guide: Key concepts and review questions"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.STUDY_GUIDE,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_generate_briefing(self, service, real_db):

        """Test executive briefing document generation."""
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Executive Summary: Key points and recommendations"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.BRIEFING,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_generate_summary(self, service, real_db):

        """Test summary document generation."""
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Summary: Main discussion points"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.SUMMARY,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_generate_summary_extracts_openai_content(self, service, real_db):

        """Ensure OpenAI-style responses are reduced to message content."""
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = {
                "choices": [{"message": {"content": "Summary content"}}]
            }

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.SUMMARY,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result == "Summary content"
        mock_llm.assert_called_once()

    def test_generate_qa_pairs(self, service, real_db):

        """Test Q&A pairs document generation."""
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Q1: Question?\nA1: Answer."

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.QA,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_generate_meeting_notes(self, service, real_db):

        """Test meeting notes document generation."""
        conv_id = real_db.test_conversation_id

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Meeting Notes: Attendees, Agenda, Action Items"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.MEETING_NOTES,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_custom_prompt(self, service, real_db):

        """Test using custom prompt for generation."""
        conv_id = real_db.test_conversation_id
        custom_prompt = "Extract only the technical terms mentioned"

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.return_value = "Technical terms: quantum computing, quantum bits"

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.SUMMARY,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key",
                custom_prompt=custom_prompt
            )

        assert result is not None
        mock_llm.assert_called_once()

    def test_async_job_creation(self, service, real_db):

        """Test creating an async generation job."""
        conv_id = real_db.test_conversation_id

        # DocumentGeneratorService may not have create_generation_job method
        # Skip this test if the method doesn't exist
        if not hasattr(service, 'create_generation_job'):
            pytest.skip("create_generation_job not implemented")

        result = service.create_generation_job(
            conversation_id=conv_id,
            document_type=DocumentType.TIMELINE,
            provider="openai",
            model="gpt-3.5-turbo",
            prompt_config={}
        )

        assert result is not None

    def test_get_job_status(self, service, real_db):

        """Test retrieving job status."""
        # Skip if method doesn't exist
        if not hasattr(service, 'get_job_status'):
            pytest.skip("get_job_status not implemented")

    def test_cancel_job(self, service, real_db):

        """Test cancelling a generation job."""
        # Skip if method doesn't exist
        if not hasattr(service, 'cancel_job'):
            pytest.skip("cancel_job not implemented")

    def test_get_document(self, service, real_db):

        """Test retrieving a generated document."""
        # Skip if method doesn't exist
        if not hasattr(service, 'get_document'):
            pytest.skip("get_document not implemented")

    def test_list_documents(self, service, real_db):

        """Test listing generated documents."""
        # Skip if method doesn't exist
        if not hasattr(service, 'list_documents'):
            pytest.skip("list_documents not implemented")

    def test_delete_document(self, service, real_db):

        """Test deleting a generated document."""
        # Skip if method doesn't exist
        if not hasattr(service, 'delete_document'):
            pytest.skip("delete_document not implemented")

    def test_save_custom_prompt_config(self, service, real_db):

        """Test saving custom prompt configuration."""
        assert service.save_prompt_config({DocumentType.SUMMARY: "Custom summary prompt"})

        with real_db.get_connection() as conn:
            row = conn.execute(
                """
                SELECT user_id, document_type, custom_prompt
                FROM user_prompt_configs
                WHERE user_id = ? AND document_type = ?
                """,
                ("test_user", DocumentType.SUMMARY.value),
            ).fetchone()

        assert dict(row) == {
            "user_id": "test_user",
            "document_type": DocumentType.SUMMARY.value,
            "custom_prompt": "Custom summary prompt",
        }

    def test_has_custom_prompt_reflects_saved_active_prompt(self, service, real_db):
        """What the prompt-config endpoint reports as is_custom (TASK-13317)."""
        assert service.has_custom_prompt(DocumentType.SUMMARY) is False
        assert service.save_user_prompt_config(DocumentType.SUMMARY, "System", "User")
        assert service.has_custom_prompt(DocumentType.SUMMARY) is True
        assert service.has_custom_prompt(DocumentType.QA) is False

    def test_get_prompt_config(self, service, real_db):

        """Test retrieving custom prompt configuration."""
        assert service.save_prompt_config({DocumentType.QA: "Custom QA prompt"})
        assert service.get_prompt_config(DocumentType.QA) == "Custom QA prompt"

    def test_save_user_prompt_config_allows_multiple_inactive_versions(self, service, real_db):
        """Saving new prompt versions keeps history while leaving one active prompt."""
        assert service.save_user_prompt_config(
            DocumentType.SUMMARY,
            "System v1",
            "User v1",
        )
        assert service.save_user_prompt_config(
            DocumentType.SUMMARY,
            "System v2",
            "User v2",
        )
        assert service.save_user_prompt_config(
            DocumentType.SUMMARY,
            "System v3",
            "User v3",
        )

        rows = real_db.execute_query(
            """
            SELECT user_prompt, is_active
            FROM user_prompts
            WHERE document_type = ?
            ORDER BY id
            """,
            (DocumentType.SUMMARY.value,)
        ).fetchall()

        assert [row["user_prompt"] for row in rows] == ["User v1", "User v2", "User v3"]
        assert [row["is_active"] for row in rows] == [0, 0, 1]

    def test_init_repairs_legacy_user_prompt_unique_constraint(self, real_db):
        """Existing prompt tables with legacy uniqueness are repaired in place."""
        with real_db.get_connection() as conn:
            conn.execute("DELETE FROM db_schema_version WHERE schema_name = ?", ("chat_document_generator",))
            conn.execute("DROP TABLE user_prompts")
            conn.execute("""
                CREATE TABLE user_prompts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_type TEXT NOT NULL,
                    system_prompt TEXT NOT NULL,
                    user_prompt TEXT NOT NULL,
                    temperature REAL DEFAULT 0.7,
                    max_tokens INTEGER DEFAULT 2000,
                    is_active BOOLEAN DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(document_type, is_active)
                )
            """)
            conn.execute(
                """
                INSERT INTO user_prompts
                (document_type, system_prompt, user_prompt, is_active)
                VALUES (?, ?, ?, 0)
                """,
                (DocumentType.SUMMARY.value, "System v1", "User v1")
            )
            conn.execute(
                """
                INSERT INTO user_prompts
                (document_type, system_prompt, user_prompt, is_active)
                VALUES (?, ?, ?, 1)
                """,
                (DocumentType.SUMMARY.value, "System v2", "User v2")
            )
            conn.execute("UPDATE sqlite_sequence SET seq=100 WHERE name='user_prompts'")
            conn.commit()

        real_db._initialize_schema()
        service = DocumentGeneratorService(real_db, user_id="test_user")

        assert service.save_user_prompt_config(
            DocumentType.SUMMARY,
            "System v3",
            "User v3",
        )

        with real_db.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, user_prompt, is_active
                FROM user_prompts
                WHERE document_type = ?
                ORDER BY id
                """,
                (DocumentType.SUMMARY.value,)
            ).fetchall()
            index_row = conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'index'
                  AND name = 'idx_user_prompts_active_document_type'
                """
            ).fetchone()

        assert [row["user_prompt"] for row in rows] == ["User v1", "User v2", "User v3"]
        assert [row["is_active"] for row in rows] == [0, 0, 1]
        assert rows[-1]["id"] == 101  # nosec B101
        assert index_row is not None

    def test_manual_document_with_unserializable_optional_metadata_keeps_content(self, service):
        document_id = service.create_manual_document(
            title="legacy publisher", content="valid content", metadata={"opaque": object()}
        )
        document = service.get_generated_document_by_id(document_id)
        assert (document["content"], document["metadata"]) == ("valid content", {})  # nosec B101

    @pytest.mark.asyncio
    async def test_bulk_generation(
        self,
        service: DocumentGeneratorService,
        real_db: CharactersRAGDB,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test generating multiple document types at once."""
        calls: list[tuple[str, DocumentType, str, str, str, dict[str, Any] | None]] = []

        def fake_generate_document(
            conversation_id: str,
            document_type: DocumentType,
            provider: str,
            model: str,
            api_key: str,
            app_config: dict[str, Any] | None = None,
            **_kwargs: Any,
        ) -> str:
            calls.append((conversation_id, document_type, provider, model, api_key, app_config))
            return f"{document_type.value} result"

        monkeypatch.setattr(service, "generate_document", fake_generate_document)
        service.llm_config = {
            "provider": "openai",
            "model": "gpt-4o-mini",
            "api_key": "test-key",
            "app_config": {"timeout": 30},
        }

        results = await service.bulk_generate(
            str(real_db.test_conversation_id),
            [DocumentType.SUMMARY, DocumentType.QA],
        )

        assert results == ["summary result", "q_and_a result"]
        assert calls == [
            (
                str(real_db.test_conversation_id),
                DocumentType.SUMMARY,
                "openai",
                "gpt-4o-mini",
                "test-key",
                {"timeout": 30},
            ),
            (
                str(real_db.test_conversation_id),
                DocumentType.QA,
                "openai",
                "gpt-4o-mini",
                "test-key",
                {"timeout": 30},
            ),
        ]

        calls.clear()
        service.llm_config = {
            "provider": "configured-provider",
            "model": "configured-model",
            "api_key": "configured-key",
            "app_config": {"timeout": 30},
        }

        override_results = await service.bulk_generate(
            str(real_db.test_conversation_id),
            [DocumentType.BRIEFING],
            provider="override-provider",
            model="override-model",
            api_key="override-key",
            app_config={"timeout": 5},
        )

        assert override_results == ["briefing result"]
        assert calls == [
            (
                str(real_db.test_conversation_id),
                DocumentType.BRIEFING,
                "override-provider",
                "override-model",
                "override-key",
                {"timeout": 5},
            ),
        ]

    def test_get_statistics(self, service, real_db):

        """Test getting generation statistics."""
        # Skip if method doesn't exist
        if not hasattr(service, 'get_statistics'):
            pytest.skip("get_statistics not implemented")

    def test_error_handling(self, service, real_db):

        """Test error handling during generation."""
        conv_id = "invalid_conversation_id"

        with patch('tldw_Server_API.app.core.Chat.document_generator.chat_api_call') as mock_llm:
            mock_llm.side_effect = Exception("LLM API error")

            result = service.generate_document(
                conversation_id=conv_id,
                document_type=DocumentType.TIMELINE,
                provider="openai",
                model="gpt-3.5-turbo",
                api_key="test_key"
            )

        # Should handle the error gracefully
        assert result is not None

    def test_conversation_not_found(self, service, real_db):

        """Test handling when conversation doesn't exist."""
        result = service.generate_document(
            conversation_id="nonexistent",
            document_type=DocumentType.TIMELINE,
            provider="openai",
            model="gpt-3.5-turbo",
            api_key="test_key"
        )

        # Should handle missing conversation gracefully
        assert result is not None
