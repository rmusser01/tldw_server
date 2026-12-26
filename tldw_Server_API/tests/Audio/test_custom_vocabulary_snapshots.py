"""Regression coverage for vocabulary postprocessing shared by batch and streaming STT."""

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.Ingestion_Media_Processing.Audio import Audio_Custom_Vocabulary as vocab

pytestmark = pytest.mark.unit


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Point both streaming and transcription callers at an isolated dictionary."""
    cfg = {"custom_vocab_replacements_file": str(tmp_path / "replacements")}
    monkeypatch.setattr(vocab, "loaded_config_data", {"STT-Settings": cfg})
    return cfg


def _count_reads(path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    reads: list[Path] = []
    original = Path.read_text

    def read_text(self: Path, *args, **kwargs) -> str:
        if self == path:
            reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    return reads


@pytest.mark.parametrize(
    ("source", "json_count"),
    [(' {"open ay": "AI", "AI": "ML"}', 1), ("open ay=AI\nAI,ML\n", 0)],
)
def test_hundred_segments_decode_one_snapshot(
    settings: dict[str, object], monkeypatch: pytest.MonkeyPatch, source: str, json_count: int
) -> None:
    path = Path(str(settings["custom_vocab_replacements_file"]))
    path.write_text(source, encoding="utf-8")
    reads = _count_reads(path, monkeypatch)
    loads = Mock(wraps=json.loads)
    warning = Mock()
    monkeypatch.setattr(vocab, "json", SimpleNamespace(loads=loads, JSONDecodeError=json.JSONDecodeError))
    monkeypatch.setattr(vocab, "logger", SimpleNamespace(warning=warning))

    results = [vocab.postprocess_text_if_enabled("OPEN AY! open aye") for _ in range(100)]

    assert results == ["ML! open aye"] * 100
    assert len(reads) == 1
    assert loads.call_count == json_count
    warning.assert_not_called()


def test_snapshot_observes_file_and_path_changes(settings: dict[str, object], tmp_path: Path) -> None:
    path = Path(str(settings["custom_vocab_replacements_file"]))
    assert vocab.apply_replacements("foo") == "foo"
    path.write_text("foo=one", encoding="utf-8")
    stamp = path.stat().st_mtime_ns
    assert vocab.apply_replacements("foo") == "one"
    path.write_text("foo=two", encoding="utf-8")
    os.utime(path, ns=(stamp, stamp + 2_000_000_000))
    assert vocab.apply_replacements("foo") == "two"
    other = tmp_path / "other"
    other.write_text("foo=six", encoding="utf-8")
    os.utime(other, ns=(stamp, stamp + 2_000_000_000))
    other.replace(path)
    assert vocab.apply_replacements("foo") == "six"
    path.unlink()
    assert vocab.apply_replacements("foo") == "foo"
    other.write_text("foo=new", encoding="utf-8")
    settings["custom_vocab_replacements_file"] = str(other)
    assert vocab.apply_replacements("foo") == "new"


def test_matching_settings_and_caller_mutation_are_isolated(settings: dict[str, object]) -> None:
    path = Path(str(settings["custom_vocab_replacements_file"]))
    path.write_text("foo-bar=ok\nABC=acronym", encoding="utf-8")
    text = "Foo-bar foo-bar foo-bars (ABC)"
    vocab.load_replacements().clear()
    assert vocab.apply_replacements(text) == "ok ok foo-bars (acronym)"
    settings["custom_vocab_case_sensitive"] = True
    assert vocab.apply_replacements(text) == "Foo-bar ok foo-bars (ABC)"
    settings["custom_vocab_postprocess_enable"] = False
    assert vocab.apply_replacements(text) == text


def test_concurrent_streams_share_one_initial_read(
    settings: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = Path(str(settings["custom_vocab_replacements_file"]))
    path.write_text("one=two\ntwo=three", encoding="utf-8")
    reads = _count_reads(path, monkeypatch)
    barrier = threading.Barrier(8, timeout=10)

    def segment(index: int) -> str:
        barrier.wait()
        return vocab.postprocess_text_if_enabled(f"one {index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(segment, range(8)))
    assert results == [f"three {index}" for index in range(8)]
    assert len(reads) == 1


def test_cache_evicts_old_snapshots(settings: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    """A path evicted by eight newer snapshots should need another read."""
    path = Path(str(settings["custom_vocab_replacements_file"]))
    reads = _count_reads(path, monkeypatch)
    path.write_text("foo=first", encoding="utf-8")
    assert vocab.apply_replacements("foo") == "first"
    for index in range(8):
        other = path.with_suffix(f".{index}")
        other.write_text(f"foo={index}", encoding="utf-8")
        settings["custom_vocab_replacements_file"] = str(other)
        assert vocab.apply_replacements("foo") == str(index)
    settings["custom_vocab_replacements_file"] = str(path)
    assert vocab.apply_replacements("foo") == "first"
    assert len(reads) == 2


@given(
    words=st.lists(st.sampled_from(["a+b", "A+B", "C", "word", "WORD", "wording", "x-y", "x y"]), max_size=20),
    order=st.permutations([("a+b", "word"), ("word", "C"), ("x-y", "a+b"), ("x y", "WORD"), ("C", "next")]),
    sensitive=st.booleans(),
)
def test_cached_matching_equals_ordered_word_substitution(
    words: list[str], order: list[tuple[str, str]], sensitive: bool
) -> None:
    """Reordering a previously seen mapping can change cascading corrections."""
    text = " ".join(words)
    expected = text
    for key, replacement in order:
        if not (sensitive and key.isupper()):
            expected = re.sub(
                r"\b" + re.escape(key) + r"\b",
                replacement,
                expected,
                flags=0 if sensitive else re.IGNORECASE,
            )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vocab, "load_replacements", lambda: dict(order))
        patch.setattr(vocab, "loaded_config_data", {"STT-Settings": {"custom_vocab_case_sensitive": sensitive}})
        assert vocab.apply_replacements(text) == expected


def test_malformed_json_file_warns_and_does_not_fall_back_to_line_parser(
    settings: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4933: malformed .json files must emit a warning and return {} instead of bogus line rules."""
    bad_json = tmp_path / "vocab.json"
    bad_json.write_text('{"foo": "bar",\nkey=value\n', encoding="utf-8")
    settings["custom_vocab_replacements_file"] = str(bad_json)
    warning = Mock()
    monkeypatch.setattr(vocab, "logger", SimpleNamespace(warning=warning))

    assert vocab.load_replacements() == {}
    assert vocab.apply_replacements("key foo") == "key foo"
    warning.assert_called_once()

    # Valid non-object JSON (e.g., list) also warns and returns {} without falling back.
    list_json = tmp_path / "vocab_list.json"
    list_json.write_text('["a", "b"]', encoding="utf-8")
    settings["custom_vocab_replacements_file"] = str(list_json)
    warning.reset_mock()
    assert vocab.load_replacements() == {}
    warning.assert_called_once()


def test_brace_prefixed_txt_key_invalid_nonempty_and_non_utf8_recovery(
    settings: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4933: brace-prefixed .txt keys work, invalid non-empty warns, and non-UTF-8 recovers cleanly."""
    txt_file = tmp_path / "vocab.txt"
    txt_file.write_text("{tag}=REPLACED\n", encoding="utf-8")
    settings["custom_vocab_replacements_file"] = str(txt_file)
    assert vocab.load_replacements() == {"{tag}": "REPLACED"}

    invalid_txt = tmp_path / "invalid.txt"
    invalid_txt.write_text("no delimiter on this line\n", encoding="utf-8")
    settings["custom_vocab_replacements_file"] = str(invalid_txt)
    warning = Mock()
    monkeypatch.setattr(vocab, "logger", SimpleNamespace(warning=warning))
    assert vocab.load_replacements() == {}
    warning.assert_called_once()

    bad_utf8 = tmp_path / "binary.txt"
    bad_utf8.write_bytes(b"\xff\xfeinvalid")
    settings["custom_vocab_replacements_file"] = str(bad_utf8)
    assert vocab.load_replacements() == {}
    # Subsequent valid replacement file still loads cleanly (no poisoned cache).
    bad_utf8.write_text("alpha=beta\n", encoding="utf-8")
    stamp = bad_utf8.stat().st_mtime_ns
    os.utime(bad_utf8, ns=(stamp, stamp + 2_000_000_000))
    assert vocab.load_replacements() == {"alpha": "beta"}
