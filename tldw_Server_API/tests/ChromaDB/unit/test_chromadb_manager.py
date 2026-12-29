"""
Unit tests for ChromaDBManager class.

Tests cover all public methods with mocked dependencies.
Focus on business logic, error handling, and edge cases.
"""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, call, patch

import pytest
from chromadb.errors import InternalError

from tldw_Server_API.app.core.DB_Management.chroma_read_validation import ChromaPreflightLimits, ReadBudget
from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl
from tldw_Server_API.app.core.Embeddings.chroma_storage import ChromaStorageError, StorageSession
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager


@pytest.mark.unit
class TestChromaDBManagerInit:
    """Test ChromaDBManager initialization and setup."""

    def test_init_with_valid_user_id(self):

        """Test initialization with valid user ID."""
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        manager = ChromaDBManager(
            user_id="valid_user_123",
            user_embedding_config={"USER_DB_BASE_DIR": base_dir, "embedding_config": {}, "chroma_client_settings": {"backend": "stub"}},
            client=MagicMock(),
        )
        assert manager.user_id == "valid_user_123"
        assert manager.user_embedding_config.get("USER_DB_BASE_DIR") == base_dir

    def test_init_with_invalid_user_id(self):

        """Test initialization rejects invalid user IDs."""
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        # Test path traversal attempt
        with pytest.raises(ValueError, match="Invalid user_id"):
            ChromaDBManager(
                user_id="../malicious",
                user_embedding_config={"USER_DB_BASE_DIR": base_dir}
            )

        # Test special characters
        with pytest.raises(ValueError, match="Invalid user_id"):
            ChromaDBManager(
                user_id="user$#@!",
                user_embedding_config={"USER_DB_BASE_DIR": base_dir}
            )

    def test_init_creates_user_directory(self):

        """Test initialization creates user-specific directory."""
        import os
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        manager = ChromaDBManager(
            user_id="test_user",
            user_embedding_config={"USER_DB_BASE_DIR": base_dir, "chroma_client_settings": {"backend": "stub"}},
            client=MagicMock(),
        )
        assert os.path.isdir(str(manager.user_chroma_path))

    def test_init_with_custom_base_path(self):

        """Test initialization with custom base path."""
        import pathlib
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        manager = ChromaDBManager(
            user_id="test_user",
            user_embedding_config={"USER_DB_BASE_DIR": base_dir, "chroma_client_settings": {"backend": "stub"}},
            client=MagicMock(),
        )
        # Normalize both to avoid /private path prefix differences on macOS
        resolved_base = str(pathlib.Path(base_dir).resolve())
        resolved_user_path = str(pathlib.Path(str(manager.user_chroma_path)).resolve())
        assert resolved_user_path.startswith(resolved_base)

    def test_init_with_stub_backend_records_cache_key(self):

        """Test stub backend init uses base dir in stub cache key."""
        import tempfile

        from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl

        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        with cdl._TEST_STUB_CLIENTS_LOCK:
            cdl._TEST_STUB_CLIENTS.clear()

        ChromaDBManager(
            user_id="stub_user",
            user_embedding_config={
                "USER_DB_BASE_DIR": base_dir,
                "chroma_client_settings": {"backend": "stub"},
            },
        )

        expected_key = f"stub_user::{base_dir}"
        with cdl._TEST_STUB_CLIENTS_LOCK:
            assert expected_key in cdl._TEST_STUB_CLIENTS

    def test_init_accepts_uppercase_embedding_config(self):

        """Ensure EMBEDDING_CONFIG is normalized into embedding_config."""
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        manager = ChromaDBManager(
            user_id="upper_cfg_user",
            user_embedding_config={
                "USER_DB_BASE_DIR": base_dir,
                "EMBEDDING_CONFIG": {"embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
                "chroma_client_settings": {"backend": "stub"},
            },
            client=MagicMock(),
        )
        assert manager.embedding_config.get("embedding_model") == "sentence-transformers/all-MiniLM-L6-v2"

    def test_init_accepts_raw_embedding_config(self):

        """Ensure raw embedding config is wrapped when embedding_config is missing."""
        import tempfile
        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        manager = ChromaDBManager(
            user_id="raw_cfg_user",
            user_embedding_config={
                "USER_DB_BASE_DIR": base_dir,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_provider": "huggingface",
                "chroma_client_settings": {"backend": "stub"},
            },
            client=MagicMock(),
        )
        assert manager.embedding_config.get("embedding_model") == "sentence-transformers/all-MiniLM-L6-v2"

    def test_init_fallback_to_stub_records_cache_key(self):

        """Test stub fallback init uses base dir in stub cache key."""
        import tempfile

        from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl

        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        with cdl._TEST_STUB_CLIENTS_LOCK:
            cdl._TEST_STUB_CLIENTS.clear()

        with patch(
            "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chromadb.PersistentClient",
            side_effect=RuntimeError("boom"),
        ):
            ChromaDBManager(
                user_id="fallback_user",
                user_embedding_config={
                    "USER_DB_BASE_DIR": base_dir,
                    "chroma_client_settings": {"backend": "persistent", "allow_stub_fallback": True},
                },
            )

        expected_key = f"fallback_user::{base_dir}"
        with cdl._TEST_STUB_CLIENTS_LOCK:
            assert expected_key in cdl._TEST_STUB_CLIENTS

    def test_init_shares_inert_client_handles_without_retaining_live_sdk(self):

        """Managers share coordination, but no SDK lives beyond its store lock."""
        import tempfile

        from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl

        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        persistent_client = MagicMock()
        persistent_client.close = MagicMock()

        with patch(
            "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chromadb.PersistentClient",
            return_value=persistent_client,
        ) as mock_persistent:
            manager1 = cdl.ChromaDBManager(
                user_id="cached_user",
                user_embedding_config={
                    "USER_DB_BASE_DIR": base_dir,
                    "embedding_config": {},
                    "chroma_client_settings": {
                        "backend": "persistent",
                        "allow_stub_fallback": True,
                    },
                },
            )
            manager2 = cdl.ChromaDBManager(
                user_id="cached_user",
                user_embedding_config={
                    "USER_DB_BASE_DIR": base_dir,
                    "embedding_config": {},
                    "chroma_client_settings": {
                        "backend": "persistent",
                        "allow_stub_fallback": True,
                    },
                },
            )
            assert manager2.client is manager1.client
            assert manager1._lock is manager2._lock
            assert manager1._lock.sdk is None
            persistent_client.close.assert_called_once()
            manager1.close()
            persistent_client.close.assert_called_once()
            manager2.close()

        assert mock_persistent.call_count == 1
        persistent_client.close.assert_called_once()

    def test_init_does_not_reuse_cached_persistent_client_after_last_close(self):

        """Closing the final manager should evict the cached client so the next init reopens it."""
        import tempfile

        from tldw_Server_API.app.core.Embeddings import ChromaDB_Library as cdl

        base_dir = tempfile.mkdtemp(prefix="chroma_user_base_")
        first_client = MagicMock()
        first_client.close = MagicMock()
        second_client = MagicMock()
        second_client.close = MagicMock()

        with patch(
            "tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chromadb.PersistentClient",
            side_effect=[first_client, second_client],
        ) as mock_persistent:
            manager1 = cdl.ChromaDBManager(
                user_id="cached_user",
                user_embedding_config={
                    "USER_DB_BASE_DIR": base_dir,
                    "embedding_config": {},
                    "chroma_client_settings": {
                        "backend": "persistent",
                        "allow_stub_fallback": True,
                    },
                },
            )
            manager1.close()

            manager2 = cdl.ChromaDBManager(
                user_id="cached_user",
                user_embedding_config={
                    "USER_DB_BASE_DIR": base_dir,
                    "embedding_config": {},
                    "chroma_client_settings": {
                        "backend": "persistent",
                        "allow_stub_fallback": True,
                    },
                },
            )
            manager2.close()

        assert mock_persistent.call_count == 2
        assert manager2.client is None
        first_client.close.assert_called_once()


@pytest.mark.unit
class TestCollectionManagement:
    """Test collection management operations."""

    def test_get_or_create_collection_new(self, chromadb_manager, mock_chroma_client):

        """Test creating a new collection."""
        collection_name = "test_collection"
        metadata = {"description": "Test collection"}

        collection = chromadb_manager.get_or_create_collection(
            collection_name=collection_name,
            collection_metadata=metadata
        )

        mock_chroma_client.get_or_create_collection.assert_called_once()
        assert collection is not None

    def test_get_or_create_collection_existing(self, chromadb_manager, mock_chroma_client):

        """Test getting an existing collection."""
        collection_name = "existing_collection"

        # Simulate existing collection
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        collection = chromadb_manager.get_or_create_collection(collection_name)
        assert collection == mock_collection

    @pytest.mark.parametrize("name", ["", "  ", "..", "../outside", "a\\b", "bad\nname", "bad\x00name"])
    def test_get_or_create_collection_with_invalid_name(self, chromadb_manager, mock_chroma_client, name):
        """Invalid explicit names must never select the default collection."""
        with pytest.raises(ValueError, match="collection name"):
            chromadb_manager.get_or_create_collection(name)
        mock_chroma_client.get_or_create_collection.assert_not_called()
        with pytest.raises(ValueError, match="collection name"):
            chromadb_manager.reset_chroma_collection(name)
        mock_chroma_client.delete_collection.assert_not_called()

    def test_reset_collection(self, chromadb_manager, mock_chroma_client):

        """Test resetting a collection."""
        collection_name = "test_collection"
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        chromadb_manager.reset_chroma_collection(collection_name)

        mock_chroma_client.delete_collection.assert_called_once_with(name=collection_name)
        mock_chroma_client.create_collection.assert_called_once_with(name=collection_name)

    def test_delete_collection(self, chromadb_manager, mock_chroma_client):

        """Test deleting a collection."""
        collection_name = "test_collection"

        chromadb_manager.delete_collection(collection_name)

        mock_chroma_client.delete_collection.assert_called_once_with(name=collection_name)

    def test_count_items_in_collection(self, chromadb_manager, mock_chroma_client):

        """Test counting items in a collection."""
        collection_name = "test_collection"
        mock_collection = MagicMock()
        mock_collection.count.return_value = 42
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        count = chromadb_manager.count_items_in_collection(collection_name)

        assert count == 42
        mock_collection.count.assert_called_once()


@pytest.mark.unit
class TestStorageOperations:
    """Test storage and retrieval operations."""

    def test_store_in_chroma_basic(self, chromadb_manager, mock_chroma_client):

        """Test basic storage operation."""
        collection_name = "test_collection"
        texts = ["text1", "text2"]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]
        ids = ["id1", "id2"]

        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        result = chromadb_manager.store_in_chroma(
            collection_name=collection_name,
            texts=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{} for _ in ids]
        )

        mock_collection.upsert.assert_called_once_with(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{} for _ in ids]
        )
        assert result is not None

    def test_store_in_chroma_with_metadata(self, chromadb_manager, mock_chroma_client):

        """Test storage with metadata."""
        collection_name = "test_collection"
        texts = ["text1"]
        embeddings = [[0.1, 0.2]]
        ids = ["id1"]
        metadata = [{"key": "value"}]

        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        result = chromadb_manager.store_in_chroma(
            collection_name=collection_name,
            texts=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadata
        )

        mock_collection.upsert.assert_called_once_with(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadata
        )
        assert result is not None

    def test_store_recreates_on_dimension_mismatch(self, chromadb_manager, mock_chroma_client):

        """If existing collection metadata has a different embedding_dimension, it recreates the collection."""
        collection_name = "dim_mismatch"
        texts = ["t1", "t2"]
        embeddings = [[0.1, 0.2], [0.3, 0.4]]  # dim=2
        ids = ["id1", "id2"]

        mock_collection = MagicMock()
        mock_collection.name = collection_name
        mock_collection.metadata = {"embedding_dimension": 999}  # Force mismatch
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        result = chromadb_manager.store_in_chroma(
            collection_name=collection_name,
            texts=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{} for _ in ids],
            embedding_model_id_for_dim_check="text-embedding-ada-002"
        )

        # Should delete and create collection due to dim mismatch
        mock_chroma_client.delete_collection.assert_called_once_with(name=collection_name)
        mock_chroma_client.create_collection.assert_called_once()
        assert result is not None

    def test_store_in_chroma_mismatched_lengths(self, chromadb_manager):

        """Test storage with mismatched input lengths."""
        with pytest.raises(ValueError, match="length mismatch"):
            chromadb_manager.store_in_chroma(
                collection_name="test",
                texts=["text1", "text2"],
                embeddings=[[0.1]],  # Wrong length
                ids=["id1", "id2"],
                metadatas=[{}, {}]
            )

    def test_store_in_chroma_empty_inputs(self, chromadb_manager):

        """Test storage with empty inputs."""
        with pytest.raises(ValueError, match="empty"):
            chromadb_manager.store_in_chroma(
                collection_name="test",
                texts=[],
                embeddings=[],
                ids=[],
                metadatas=[]
            )

    def test_store_handles_error(self, chromadb_manager, mock_chroma_client):

        """Test storage error handling."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_collection.upsert.side_effect = RuntimeError("Storage failed")
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        with pytest.raises(RuntimeError):
            chromadb_manager.store_in_chroma(
                collection_name="test",
                texts=["text"],
                embeddings=[[0.1]],
                ids=["id1"],
                metadatas=[{}]
            )

        mock_collection.upsert.assert_called_once()

    def test_delete_from_collection(self, chromadb_manager, mock_chroma_client):

        """Test deleting items from collection."""
        collection_name = "test_collection"
        ids = ["id1", "id2"]

        mock_collection = MagicMock()
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        chromadb_manager.delete_from_collection(ids, collection_name)

        mock_collection.delete.assert_called_once_with(ids=ids)

    def test_delete_from_collection_handles_error(self, chromadb_manager, mock_chroma_client):

        """Test delete error handling."""
        mock_collection = MagicMock()
        mock_collection.delete.side_effect = RuntimeError("Delete failed")
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        with pytest.raises(RuntimeError):
            chromadb_manager.delete_from_collection(["id1"], "test")


@pytest.mark.unit
class TestSearchOperations:
    """Test search and query operations."""

    def test_vector_search_basic(self, chromadb_manager, mock_chroma_client, mock_embeddings):

        """Test basic vector search."""
        query = "test query"
        collection_name = "test_collection"

        # Setup mock collection
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["id1", "id2"]],
            "documents": [["doc1", "doc2"]],
            "distances": [[0.1, 0.2]],
            "metadatas": [[{"key": "value1"}, {"key": "value2"}]]
        }
        mock_chroma_client.get_collection.return_value = mock_collection

        # Mock embedding creation
        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embedding', return_value=[0.1, 0.2, 0.3]):
            results = chromadb_manager.vector_search(
                query=query,
                collection_name=collection_name,
                k=2,
                embedding_model_id_override="text-embedding-ada-002"
            )

        assert isinstance(results, list)
        assert [r["id"] for r in results] == ["id1", "id2"]
        mock_collection.query.assert_called_once()

    def test_vector_search_uses_one_shared_embedding_with_deadline(self, chromadb_manager, mock_chroma_client):
        """Use the same model and deadline handling as precomputed Kanban searches."""
        collection = mock_chroma_client.get_collection.return_value
        collection.query.return_value = {"ids": [[]]}
        with (
            patch("tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embedding", return_value=[0.2, 0.4]),
            patch.object(chromadb_manager, "embed_search_query", wraps=chromadb_manager.embed_search_query) as embed,
        ):
            chromadb_manager.vector_search(
                "query", "notes", embedding_model_id_override="manual", embedding_timeout=2.5
            )

        embed.assert_called_once_with("query", "manual", 2.5)
        collection.query.assert_called_once()
        assert collection.query.call_args.kwargs["query_embeddings"] == [[0.2, 0.4]]

    def test_vector_search_with_filter(self, chromadb_manager, mock_chroma_client):

        """Test vector search with metadata filter."""
        query = "test query"
        collection_name = "test_collection"
        filter_dict = {"category": "test"}

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["id1"]],
            "documents": [["doc1"]],
            "distances": [[0.1]],
            "metadatas": [[{"category": "test"}]]
        }
        mock_chroma_client.get_collection.return_value = mock_collection

        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embedding', return_value=[0.1, 0.2, 0.3]):
            results = chromadb_manager.vector_search(
                query=query,
                collection_name=collection_name,
                k=1,
                embedding_model_id_override="text-embedding-ada-002",
                where_filter=filter_dict
            )

        call_args = mock_collection.query.call_args
        assert [row["id"] for row in results] == ["id1"]
        assert call_args[1].get('where') == filter_dict

    def test_vector_search_custom_fields(self, chromadb_manager, mock_chroma_client):

        """Test vector search with custom include fields."""
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["id1"]],
            "embeddings": [[[0.1, 0.2]]],
            "documents": None,
            "metadatas": None,
            "distances": [[0.1]]
        }
        mock_chroma_client.get_collection.return_value = mock_collection

        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embedding', return_value=[0.1, 0.2, 0.3]):
            results = chromadb_manager.vector_search(
                query="test",
                collection_name="test",
                embedding_model_id_override="text-embedding-ada-002",
                include_fields=["embeddings", "distances"]
            )
        assert isinstance(results, list)
        assert all("distance" in r for r in results)

    def test_query_with_precomputed_embeddings(self, chromadb_manager, mock_chroma_client):

        """Test query with precomputed embeddings."""
        embeddings = [[0.1, 0.2, 0.3]]
        collection_name = "test_collection"

        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [["id1"]],
            "documents": [["doc1"]],
            "distances": [[0.1]],
            "metadatas": [[{"key": "value"}]]
        }
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        results = chromadb_manager.query_collection_with_precomputed_embeddings(
            collection_name=collection_name,
            query_embeddings=embeddings,
            n_results=1
        )

        assert results is not None
        mock_collection.query.assert_called_once_with(
            query_embeddings=embeddings,
            n_results=1,
            where=None,
            include=["documents", "metadatas", "distances"]
        )

    def test_search_handles_empty_results(self, chromadb_manager, mock_chroma_client):

        """Test search handles empty results gracefully."""
        mock_collection = MagicMock()
        mock_collection.query.return_value = {
            "ids": [[]],
            "documents": [[]],
            "distances": [[]],
            "metadatas": [[]]
        }
        mock_chroma_client.get_collection.return_value = mock_collection

        with patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embedding', return_value=[0.1, 0.2, 0.3]):
            results = chromadb_manager.vector_search("test", "test", k=5, embedding_model_id_override="text-embedding-ada-002")

        assert isinstance(results, list)
        assert results == []


@pytest.mark.unit
class TestContentProcessing:
    """Test content processing pipeline."""

    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chunk_for_embedding')
    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embeddings_batch')
    def test_process_and_store_content(self, mock_create_emb, mock_chunk_for_embed, chromadb_manager, mock_chroma_client):
        """Test end-to-end content processing."""
        content = "This is test content to be processed."
        media_id = "media_123"

        # Setup mocks
        mock_chunk_for_embed.return_value = [
            {"text": "chunk1", "metadata": {"paragraph_kind": "header_atx", "start_index": 5, "end_index": 12}},
            {"text": "chunk2", "metadata": {}},
        ]
        mock_create_emb.return_value = [[0.1, 0.2], [0.3, 0.4]]

        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_chroma_client.get_or_create_collection.return_value = mock_collection

        chromadb_manager.process_and_store_content(
            content=content,
            media_id=media_id,
            collection_name="test_collection",
            file_name="test.txt"
        )

        mock_chunk_for_embed.assert_called_once()
        mock_create_emb.assert_called_once()
        mock_collection.upsert.assert_called_once()

        args, kwargs = mock_collection.upsert.call_args
        metadatas = kwargs.get("metadatas") or []
        assert len(metadatas) == 2
        assert metadatas[0].get("chunk_type") == "heading"
        assert metadatas[0].get("start_char") == 5
        assert metadatas[0].get("end_char") == 12
        assert metadatas[1].get("chunk_type") == "text"

    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chunk_for_embedding')
    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embeddings_batch')
    def test_process_content_with_custom_chunking(self, mock_create_emb, mock_chunk_for_embed, chromadb_manager):
        """Test content processing with custom chunk parameters."""
        content = "Test content"
        mock_chunk_for_embed.return_value = [{"text": "chunk1", "metadata": {}}]
        mock_create_emb.return_value = [[0.1, 0.2]]

        with patch.object(chromadb_manager, 'store_in_chroma') as mock_store:
            mock_store.return_value = True

            chromadb_manager.process_and_store_content(
                content=content,
                media_id="test",
                file_name="file.txt",
                chunk_options={"chunk_size": 500, "overlap": 50}
            )

        args, kwargs = mock_chunk_for_embed.call_args
        assert args[0] == content
        assert args[1] == "file.txt"
        # chunk options are passed via kwargs
        assert kwargs.get("chunk_size") == 500
        assert kwargs.get("overlap") == 50

    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chunk_for_embedding')
    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embeddings_batch')
    def test_process_handles_chunking_failure(self, mock_create_emb, mock_chunk_for_embed, chromadb_manager):
        """Test handling of chunking failures."""
        mock_chunk_for_embed.side_effect = RuntimeError("Chunking failed")

        with pytest.raises(RuntimeError, match="Chunking failed"):
            chromadb_manager.process_and_store_content(
                content="test",
                media_id="test",
                file_name="file.txt"
            )

        mock_create_emb.assert_not_called()

    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.chunk_for_embedding')
    @patch('tldw_Server_API.app.core.Embeddings.ChromaDB_Library.create_embeddings_batch')
    def test_process_handles_embedding_failure(self, mock_create_emb, mock_chunk_for_embed, chromadb_manager):
        """Test handling of embedding generation failures."""
        mock_chunk_for_embed.return_value = [{"text": "chunk1", "metadata": {}}]
        mock_create_emb.side_effect = RuntimeError("Embedding failed")

        with pytest.raises(RuntimeError, match="Embedding failed"):
            chromadb_manager.process_and_store_content(content="test", media_id="test", file_name="file.txt")


def _store(manager: ChromaDBManager, count: int = 1) -> MagicMock:
    """Write distinguishable rows so misaligned batches are observable."""
    return manager.store_in_chroma(
        collection_name="owned",
        texts=[f"private-text-{i}" for i in range(count)],
        ids=[f"row-{i}" for i in range(count)],
        embeddings=[[float(i), 0.0] for i in range(count)],
        metadatas=[{"i": i} for i in range(count)],
    )


@pytest.mark.unit
class TestSecurityValidation:
    """Validate inputs at the boundary shared by all backends."""

    def test_valid_collection_name_is_preserved(self, chromadb_manager, mock_chroma_client):
        name = "alpha.beta-01_ok"
        chromadb_manager.get_or_create_collection(name)
        assert mock_chroma_client.get_or_create_collection.call_args.kwargs["name"] == name

    @pytest.mark.parametrize("owner", ["../outside", "..\\outside", "bad\x00owner"])
    def test_invalid_owner_is_audited(self, owner):
        with patch.object(cdl, "log_security_violation") as audit, pytest.raises(ValueError):
            cdl.validate_user_id(owner)
        assert audit.call_args.kwargs["action"] == "path_traversal_attempt"

    def test_metadata_validation(self, chromadb_manager):
        metadata = {"count": 2, "flag": True, "missing": None, "nested": {"a": 1}}
        collection = chromadb_manager.store_in_chroma("owned", ["doc"], [[1.0]], ["id"], [metadata])
        (cleaned,) = collection.upsert.call_args.kwargs["metadatas"]
        assert cleaned == {"count": 2, "flag": True, "nested": str({"a": 1})}

    @pytest.mark.parametrize("row", [[], [1.0], [True, 1], ["x", 1], [float("nan"), 1], [1, float("inf")]])
    def test_invalid_later_vector_prevents_all_writes(self, chromadb_manager, mock_chroma_client, row):
        with pytest.raises(ValueError, match="embedding|Embedding"):
            chromadb_manager.store_in_chroma("owned", ["a", "b"], [[0.0, 1.0], row], ["a", "b"], [{"i": 1}, {"i": 2}])
        mock_chroma_client.get_or_create_collection.assert_not_called()


@pytest.mark.unit
class TestErrorHandlingAndRecovery:
    """Only transient segment errors should trigger bounded retries."""

    def test_retry_only_failed_batch(self, chromadb_manager, mock_chroma_client):
        mock_chroma_client.get_max_batch_size.return_value = 2
        collection = mock_chroma_client.get_or_create_collection.return_value
        collection.name = "owned"
        error = InternalError("Error creating hnsw segment reader: Nothing found on disk")
        collection.upsert.side_effect = [None, error, error, None, None]
        with patch.object(cdl.time, "sleep") as sleep:
            _store(chromadb_manager, 5)
        assert sleep.call_count == 2
        assert [c.kwargs["ids"] for c in collection.upsert.call_args_list] == [
            ["row-0", "row-1"],
            ["row-2", "row-3"],
            ["row-2", "row-3"],
            ["row-2", "row-3"],
            ["row-4"],
        ]

    def test_max_retries_exceeded(self, chromadb_manager, mock_chroma_client):
        collection = mock_chroma_client.get_or_create_collection.return_value
        collection.name = "owned"
        error = InternalError("Error creating hnsw segment reader: Nothing found on disk")
        collection.upsert.side_effect = error
        with patch.object(cdl.time, "sleep") as sleep, pytest.raises(RuntimeError) as failure:
            _store(chromadb_manager)
        assert sleep.call_args_list == [call(delay) for delay in cdl._CHROMA_SEGMENT_RETRY_DELAYS_SECONDS]
        assert collection.upsert.call_count == 1 + sleep.call_count
        assert failure.value.__cause__ is error

    def test_permanent_failure_preserves_collection(self, chromadb_manager, mock_chroma_client):
        collection = mock_chroma_client.get_or_create_collection.return_value
        error = InternalError("storage unavailable: private-text")
        collection.upsert.side_effect = error
        with patch.object(cdl, "logger") as log, pytest.raises(RuntimeError) as failure:
            _store(chromadb_manager)
        assert "private-text" not in str(log.mock_calls) + str(failure.value)
        assert failure.value.__cause__ is error
        collection.upsert.assert_called_once()
        mock_chroma_client.delete_collection.assert_not_called()

    def test_provider_failure_leaves_no_empty_collection(self, chromadb_manager, mock_chroma_client):
        chunks = [{"text": "first chunk", "metadata": {}}]
        with (
            patch.object(cdl, "chunk_for_embedding", return_value=chunks),
            patch.object(cdl, "create_embeddings_batch", side_effect=RuntimeError("provider failed")) as embed,
            pytest.raises(RuntimeError),
        ):
            chromadb_manager.process_and_store_content(content="first chunk", media_id="one", file_name="test.txt")
        embed.assert_called_once()
        mock_chroma_client.get_or_create_collection.assert_not_called()


@pytest.mark.unit
class TestResourceManagement:
    """Exercise read preflight budgets and backend write limits separately."""

    @pytest.mark.parametrize("field", ["collections", "elements", "metadata_bytes"])
    def test_cumulative_preflight_limit(self, field):
        budget = ReadBudget(ChromaPreflightLimits(**{field: 2}))
        budget.charge(field, 2)
        with pytest.raises(ChromaStorageError, match="resource_limit") as error:
            budget.charge(field)
        assert not error.value.retryable

    def test_batch_size_limiting(self, chromadb_manager, mock_chroma_client):
        mock_chroma_client.get_max_batch_size.return_value = 2
        collection = _store(chromadb_manager, 5)
        calls = collection.upsert.call_args_list
        assert [len(c.kwargs["ids"]) for c in calls] == [2, 2, 1]
        for field, expected in {
            "ids": [f"row-{i}" for i in range(5)],
            "documents": [f"private-text-{i}" for i in range(5)],
            "embeddings": [[float(i), 0.0] for i in range(5)],
            "metadatas": [{"i": i} for i in range(5)],
        }.items():
            assert [row for c in calls for row in c.kwargs[field]] == expected

    def test_duplicate_ids_across_batches_fail_before_storage(self, chromadb_manager, mock_chroma_client):
        mock_chroma_client.get_max_batch_size.return_value = 1
        with pytest.raises(ValueError):
            chromadb_manager.store_in_chroma("owned", ["a", "b"], [[1.0], [2.0]], ["a", "a"], [{}, {}])
        mock_chroma_client.get_or_create_collection.assert_not_called()

    def test_list_collections(self, chromadb_manager, mock_chroma_client):
        expected = [MagicMock(name="colA"), MagicMock(name="colB")]
        mock_chroma_client.list_collections.return_value = expected
        assert chromadb_manager.list_collections() == expected


@pytest.mark.unit
class TestAuditingAndLogging:
    """Check operation telemetry without depending on an obsolete audit sink."""

    def test_store(self, chromadb_manager):
        with patch.object(cdl, "logger") as log:
            _store(chromadb_manager)
        assert "Successfully upserted 1" in str(log.info.call_args_list)
        assert "private-text" not in str(log.mock_calls)

    def test_search(self, chromadb_manager, mock_chroma_client):
        # Searches open an existing collection. They never create one.
        mock_chroma_client.get_collection.return_value = mock_chroma_client.get_or_create_collection.return_value
        with patch.object(cdl, "logger") as log, patch.object(cdl, "create_embedding", return_value=[0.1, 0.2]):
            results = chromadb_manager.vector_search("private-query", "owned")
        assert len(results) == 2
        assert "Found 2 results" in str(log.info.call_args_list)
        assert "private-query" not in str(log.mock_calls)

    def test_failed_search(self, chromadb_manager):
        with patch.object(cdl, "logger") as log, patch.object(cdl, "create_embedding", return_value=None):
            with pytest.raises(ValueError) as failure:
                chromadb_manager.vector_search("private-query", "owned")
        assert "private-query" not in str(log.mock_calls) + str(failure.value)

    def test_delete(self, chromadb_manager, mock_chroma_client):
        collection = mock_chroma_client.get_or_create_collection.return_value
        collection.delete.side_effect = InternalError("private-id")
        with patch.object(cdl, "logger") as log, pytest.raises(RuntimeError) as failure:
            chromadb_manager.delete_from_collection(["private-id"], "owned")
        assert "Deleting 1 item" in str(log.info.call_args_list)
        assert "private-id" not in str(log.mock_calls) + str(failure.value)


@pytest.mark.unit
class TestConcurrency:
    """Exercise worker results and the persistent store lock."""

    def test_thread_safe_operations(self, chromadb_manager, mock_chroma_client):
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(_store, chromadb_manager) for _ in range(5)]
            for future in futures:
                future.result(timeout=5)
        assert mock_chroma_client.get_or_create_collection.return_value.upsert.call_count == 5

    def test_lock_timeout_handling(self, tmp_path):
        session = StorageSession(tmp_path / "owner" / "chroma", timeout=0.05)

        def acquire() -> bool:
            with session:
                return True

        with ThreadPoolExecutor(max_workers=1) as pool:
            with session, pytest.raises(ChromaStorageError, match="vector_busy") as failure:
                pool.submit(acquire).result(timeout=3)
            assert failure.value.retryable
            assert pool.submit(acquire).result(timeout=3)
