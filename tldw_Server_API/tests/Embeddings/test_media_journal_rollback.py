"""The release before workspace indexing must still be able to use an owner's journal.

``media_vector_publication_v1.py`` is that release's module, unchanged. It writes with
positional inserts, so rolling back works only while its tables keep their shape.
"""

import importlib.util
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management import media_vector_publication as journal
from tldw_Server_API.app.core.DB_Management.chroma_storage_errors import ChromaStorageError
from tldw_Server_API.app.core.DB_Management.media_vector_proof import VectorProvenance
from tldw_Server_API.app.core.Embeddings.ChromaDB_Library import ChromaDBManager

NAME = "user_43_media_embeddings"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMADB_FORCE_STUB", "0")
    return {"USER_DB_BASE_DIR": str(tmp_path), "chroma_client_settings": {"backend": "persistent"}}


@pytest.fixture
def previous(monkeypatch):
    """Run the storage manager on the previous release's journal for the length of a block."""
    spec = importlib.util.spec_from_file_location(
        f"{journal.__package__}._previous_publication", Path(__file__).with_name("media_vector_publication_v1.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Release:
        def __enter__(self):
            self.patch = monkeypatch.context()
            patch = self.patch.__enter__()
            patch.setattr(journal, "publication_database", module.publication_database)
            patch.setattr(journal, "recover_media_publication", module.recover_media_publication)
            return module

        def __exit__(self, *exc):
            return self.patch.__exit__(*exc)

    return Release()


def write(module, config, *texts, media=1, proven=False, generation=None):
    generation = generation or module.reserve_media_generation("43", config)
    proof = {"provenance": VectorProvenance("stable", "rev", "space", f"job-{generation}", 5, ("42",), "local")}
    with ChromaDBManager("43", config) as manager:
        module.replace_media_vectors(
            manager, media, generation, texts=list(texts), embeddings=[[1.0, 0.25]] * len(texts), model="fixture",
            metadatas=[
                {"media_id": str(media), "chunk_id": "42", "chunk_index": i,
                 "embedding_provider": "local", "embedding_model": "fixture"}
                for i in range(len(texts))
            ],
            **(proof if proven else {}),
        )
    return generation


def stored(config):
    with ChromaDBManager("43", config) as manager:
        return sorted(manager.get_collection(NAME).get()["documents"])


@pytest.mark.parametrize("proven", [False, True])
def test_previous_release_and_this_one_take_turns(config, previous, proven):
    with previous as old:
        write(old, config, "a", "b", "c")
    head = write(journal, config, "fact", proven=proven)
    assert set(journal.read_proofs("43", [1], config=config)) == ({1} if proven else set())
    sibling = write(journal, config, "sibling", media=2, proven=True)
    with previous as old:
        assert stored(config) == ["fact", "sibling"]
        latest = write(old, config, "d", "e")
    assert latest > sibling > head
    # A proof covers only what this release published, never the vectors that replaced it.
    assert set(journal.read_proofs("43", [1, 2], config=config)) == {2}
    assert journal.read_publication_state("43", [1], base=config["USER_DB_BASE_DIR"])[0] == {1: (latest, False)}
    assert stored(config) == ["d", "e", "sibling"]
    write(journal, config, "again", proven=True)
    assert set(journal.read_proofs("43", [1, 2], config=config)) == {1, 2}


def test_a_redelivered_write_from_the_previous_release_settles(config, previous):
    with previous as old:
        generation = write(old, config, "a")
    write(journal, config, "a", generation=generation)
    with pytest.raises(ChromaStorageError, match="verification_failed"):
        write(journal, config, "b", generation=generation)
    assert stored(config) == ["a"]


def crash(monkeypatch, module, config, *texts, **kwargs):
    """Leave the undo record armed over a half-written generation."""
    with monkeypatch.context() as fault, pytest.raises(OSError, match="lost"):
        fault.setattr(module, "_restore", lambda *a: (_ for _ in ()).throw(OSError("lost")))
        fault.setattr(ChromaDBManager, "store_in_chroma", _torn(ChromaDBManager.store_in_chroma))
        write(module, config, *texts, **kwargs)


def _torn(store):
    def run(*args, **kwargs):
        store(*args, **kwargs)
        raise OSError("lost")

    return run


@pytest.mark.parametrize("writer", ["previous", "head"])
def test_either_release_recovers_the_other_ones_interrupted_write(config, previous, monkeypatch, writer):
    write(journal, config, "fact", proven=True)
    if writer == "head":
        crash(monkeypatch, journal, config, "x", "y")
        with previous:
            assert stored(config) == ["fact"]
    else:
        with previous as old:
            crash(monkeypatch, old, config, "x", "y")
        assert stored(config) == ["fact"]
    # The old release cannot check what it put back, so the source is no longer certified.
    assert journal.read_proofs("43", [1], config=config) == {}
    crash(monkeypatch, journal, config, "x", "y", "z")
    assert stored(config) == ["fact"]
    write(journal, config, "new", proven=True)
    assert set(journal.read_proofs("43", [1], config=config)) == {1}


def test_the_previous_release_finishes_a_deletion_and_keeps_its_fence(config, previous, monkeypatch):
    write(journal, config, "trashed", proven=True)
    late = journal.reserve_media_generation("43", config)
    with ChromaDBManager("43", config) as manager, monkeypatch.context() as fault:
        lost = OSError("lost")
        fault.setattr(journal, "_remove_rows", lambda *a: (_ for _ in ()).throw(lost))
        fault.setattr(journal, "_restore", lambda *a: (_ for _ in ()).throw(lost))
        with pytest.raises(OSError, match="lost"):
            journal.delete_media_generation(manager, 1)
    with previous as old:
        assert stored(config) == []
        with pytest.raises(old.MediaGenerationSuperseded):
            write(old, config, "late", generation=late)
    assert journal.read_publication_state("43", [1], base=config["USER_DB_BASE_DIR"])[0] == {1: (late + 1, True)}
