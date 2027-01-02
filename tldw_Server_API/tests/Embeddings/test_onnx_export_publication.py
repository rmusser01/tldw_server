"""ONNX exports shared by several processes.

Two ``ONNXEmbedder`` instances on one directory stand in for two processes:
they share the files and nothing else, since the lock belongs to the instance.
The "other process" runs from inside the first one's export, so the overlap is
the same on every run.
"""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.Embeddings.Embeddings_Server import Embeddings_Create as EC

pytestmark = pytest.mark.unit

MODEL_FILES = ("config.json", "model.onnx", "model.onnx_data")


class FakeSession:
    """Loads like onnxruntime: the graph and the external data must belong together."""

    def __init__(self, path: str, providers: list[str]) -> None:
        self.directory = Path(path).parent
        contents = {name: (self.directory / name).read_text() for name in MODEL_FILES}
        self.exported_by = contents["model.onnx"]
        if "partial" in self.exported_by or len(set(contents.values())) != 1:
            raise RuntimeError(f"INVALID_PROTOBUF: {contents}")


class FakeOptimum:
    """Writes files in optimum's order: config, graph, then external data."""

    def __init__(self) -> None:
        self.exports = 0
        self.mid_conversion: Callable[[], None] | None = None
        self.mid_write: Callable[[], None] | None = None

    def from_pretrained(self, *_args: object, **_kwargs: object) -> SimpleNamespace:
        self.exports += 1
        name = f"export-{self.exports}"
        mid_conversion, self.mid_conversion = self.mid_conversion, None
        mid_write, self.mid_write = self.mid_write, None
        if mid_conversion:
            mid_conversion()

        def save_pretrained(directory: str) -> None:
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / "config.json").write_text(name)
            (target / "model.onnx").write_text("partial")
            if mid_write:
                mid_write()
            (target / "model.onnx").write_text(name)
            (target / "model.onnx_data").write_text(name)

        return SimpleNamespace(save_pretrained=save_pretrained)


@pytest.fixture
def optimum(monkeypatch: pytest.MonkeyPatch) -> FakeOptimum:
    fake = FakeOptimum()
    tokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: object())
    monkeypatch.setattr(EC, "_import_optimum_ort_model", lambda: fake)
    monkeypatch.setattr(EC, "_import_transformers", lambda: (None, tokenizer))
    monkeypatch.setattr(EC, "_import_onnxruntime", lambda: SimpleNamespace(InferenceSession=FakeSession))
    monkeypatch.setattr(EC, "_ensure_hf_revision", lambda *_args: None)
    return fake


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    return Path(EC._safe_model_storage_subdir(str(tmp_path), "org_model-1234", "onnx_model_cache_dir"))


def _process(model_dir: Path) -> EC.ONNXEmbedder:
    config = EC.ONNXModelCfg(provider="onnx", model_name_or_path="org/model", unload_timeout_seconds=0)
    return EC.ONNXEmbedder("onnx:org/model", config, str(model_dir.parent), model_storage_dir=str(model_dir))


def _files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file())


def test_reader_never_loads_an_export_another_process_is_writing(optimum, model_dir):
    writer, reader = _process(model_dir), _process(model_dir)
    optimum.mid_write = reader.load_model

    writer.load_model()

    assert reader.session.exported_by == "export-2"


def test_process_that_loses_the_race_uses_the_winners_files(optimum, model_dir):
    loser, winner = _process(model_dir), _process(model_dir)
    optimum.mid_write = winner.load_model

    loser.load_model()

    assert loser.session.exported_by == winner.session.exported_by == "export-2"
    assert [path.name for path in _files(model_dir)] == list(MODEL_FILES)


@pytest.mark.parametrize("error", [OSError("No space left on device"), Exception("onnxruntime Fail")])
def test_failed_export_keeps_and_uses_another_process_model(optimum, model_dir, error):
    failing, winner = _process(model_dir), _process(model_dir)

    def other_process_finishes_then_conversion_fails() -> None:
        winner.load_model()
        raise error

    optimum.mid_conversion = other_process_finishes_then_conversion_fails

    failing.load_model()

    assert failing.session.exported_by == "export-2"
    later = _process(model_dir)
    later.load_model()
    assert later.session.exported_by == "export-2"
    assert optimum.exports == 2


def test_failed_export_leaves_nothing_behind_and_can_be_retried(optimum, model_dir):
    embedder = _process(model_dir)

    def fail() -> None:
        raise OSError("No space left on device")

    optimum.mid_write = fail
    with pytest.raises(RuntimeError, match="ONNX model conversion failed"):
        embedder.load_model()
    assert list(model_dir.iterdir()) == []

    embedder.load_model()
    assert embedder.session.exported_by == "export-2"


def test_model_exported_by_an_earlier_release_loads_without_a_new_export(optimum, model_dir):
    model_dir.mkdir()
    for name in MODEL_FILES:
        (model_dir / name).write_text("earlier-release")

    embedder = _process(model_dir)
    embedder.load_model()

    assert embedder.session.exported_by == "earlier-release"
    assert optimum.exports == 0


def test_earlier_release_model_removed_after_start_is_exported_again(optimum, model_dir):
    model_dir.mkdir()
    for name in MODEL_FILES:
        (model_dir / name).write_text("earlier-release")
    embedder = _process(model_dir)
    (model_dir / "model.onnx").unlink()

    embedder.load_model()

    assert embedder.session.exported_by == "export-1"


def test_published_model_wins_over_one_an_earlier_release_is_writing(optimum, model_dir):
    _process(model_dir).load_model()
    (model_dir / "model.onnx").write_text("partial")

    embedder = _process(model_dir)
    embedder.load_model()

    assert embedder.session.exported_by == "export-1"


def test_incomplete_published_directory_names_what_to_delete(optimum, model_dir):
    _process(model_dir).load_model()
    (model_dir / "onnx_export" / "model.onnx").unlink()

    with pytest.raises(RuntimeError, match="Delete .*onnx_export"):
        _process(model_dir).load_model()


def test_export_removes_what_a_killed_export_left(optimum, model_dir):
    leftover = model_dir / ".onnx_export-killed"
    leftover.mkdir(parents=True)
    (leftover / "model.onnx").write_text("partial")

    _process(model_dir).load_model()

    assert [path.name for path in model_dir.iterdir()] == ["onnx_export"]


def test_export_stays_inside_the_validated_model_directory(optimum, model_dir, tmp_path):
    seen: list[Path] = []
    optimum.mid_write = lambda: seen.extend(_files(tmp_path))

    _process(model_dir).load_model()

    assert seen
    assert all(path.is_relative_to(model_dir) for path in seen + _files(tmp_path))
