"""Exercise source-aligned token windows and explicit model selection without downloads."""

import sys
import types
import unicodedata

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tldw_Server_API.app.api.v1.API_Deps.auth_deps import get_request_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import try_get_media_db_for_user
from tldw_Server_API.app.api.v1.endpoints.chunking import chunking_router
from tldw_Server_API.app.core.Chunking import Chunker
from tldw_Server_API.app.core.Chunking.strategies.semantic import SemanticChunkingStrategy
from tldw_Server_API.app.core.Chunking.strategies.tokens import FallbackTokenizer, TokenChunkingStrategy


class ByteEncoding:
    """A deterministic BPE vocabulary with just the 256 mandatory single bytes."""

    def encode(self, text):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="replace")

    def decode_single_token_bytes(self, token_id):
        return bytes([token_id])


class LocalTokenizer:
    """Local tokenizer consuming pairs of source characters."""

    def __call__(self, text, **kwargs):
        offsets = [(i, min(i + 2, len(text))) for i in range(0, len(text), 2)]
        return {"input_ids": self.encode(text), "offset_mapping": offsets}

    def encode(self, text, **kwargs):
        return [text[i : i + 2] for i in range(0, len(text), 2)]

    def decode(self, ids, **kwargs):
        return "".join(ids)


@pytest.fixture
def tokenizers(monkeypatch, tmp_path):
    model = str(tmp_path / "local-model")
    attempts = []
    encoding = ByteEncoding()

    def model_encoding(name):
        if name != "gpt2":
            raise KeyError(name)
        return encoding

    def named_encoding(name):
        if name not in ("cl100k_base", "p50k_base"):
            raise ValueError(name)
        return encoding

    def from_pretrained(name, **kwargs):
        attempts.append((name, kwargs))
        if name != model:
            raise OSError("Missing tokenizer artifact")
        return LocalTokenizer()

    monkeypatch.setitem(
        sys.modules,
        "tiktoken",
        types.SimpleNamespace(
            encoding_for_model=model_encoding,
            get_encoding=named_encoding,
            list_encoding_names=lambda: ["cl100k_base", "p50k_base"],
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=from_pretrained),
        ),
    )
    return model, attempts


@pytest.mark.parametrize("size,overlap", [(1, 0), (2, 0), (4, 2), (7, 6)])
def test_split_utf8_returns_exact_source_windows_in_both_modes(tokenizers, size, overlap):
    text = "界🙂e\u0301Z"
    byte_chars = [index for index, char in enumerate(text) for _ in char.encode()]
    expected = []
    for i in range(0, len(byte_chars), size - overlap):
        positions = byte_chars[i : i + size]
        end = positions[-1] + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        expected.append((text[positions[0] : end], positions[0], end, len(positions)))
        if i + size >= len(byte_chars):
            break

    chunker = Chunker()
    options = {"method": "tokens", "max_size": size, "overlap": overlap, "tokenizer_name": "gpt2"}
    results = chunker.chunk_text_with_metadata(text, **options)
    assert [(r.text, r.metadata.start_char, r.metadata.end_char, r.metadata.token_count) for r in results] == expected
    assert chunker.chunk_text(text, **options) == [row[0] for row in expected]


@pytest.mark.parametrize("route", ["chunk_text", "chunk_file"])
def test_explicit_local_model_reaches_http_source_windows(tokenizers, route):
    model, attempts = tokenizers
    app = FastAPI()
    app.include_router(chunking_router, prefix="/chunking")
    app.dependency_overrides[get_request_user] = lambda: types.SimpleNamespace(id=1, username="reader")
    app.dependency_overrides[try_get_media_db_for_user] = lambda: None
    text = "a界bc🙂z"
    options = {"method": "tokens", "max_size": 2, "overlap": 0, "tokenizer_name_or_path": model}
    with TestClient(app) as client:
        if route == "chunk_file":
            response = client.post("/chunking/chunk_file", data=options, files={"file": ("input.txt", text)})
        else:
            response = client.post("/chunking/chunk_text", json={"text_content": text, "options": options})
    assert response.status_code == 200, response.text
    rows = response.json()["chunks"]
    assert [row["text"] for row in rows] == ["a界bc", "🙂z"]
    assert [(r["metadata"]["start_index"], r["metadata"]["end_index"], r["metadata"]["token_count"]) for r in rows] == [
        (0, 4, 2),
        (4, 6, 1),
    ]
    assert [name for name, _ in attempts] == [model]


@pytest.mark.parametrize("no_tiktoken,no_transformers", [(False, False), (True, False), (False, True), (True, True)])
def test_unknown_model_reports_word_approximation(tokenizers, monkeypatch, no_tiktoken, no_transformers):
    if no_tiktoken:
        monkeypatch.setitem(sys.modules, "tiktoken", None)
    if no_transformers:
        monkeypatch.setitem(sys.modules, "transformers", None)
    strategy = TokenChunkingStrategy(tokenizer_name=f"missing-{no_tiktoken}-{no_transformers}")
    rows = strategy.chunk_with_metadata("unavailable model", max_size=4)
    assert isinstance(strategy.tokenizer, FallbackTokenizer)
    assert rows[0].metadata.options["approximate"] is True


@pytest.mark.parametrize("name", ["gpt2", "p50k_base"])
def test_known_tiktoken_model_or_encoding_precedes_transformers(tokenizers, name):
    _, attempts = tokenizers
    assert TokenChunkingStrategy(tokenizer_name=name).count_tokens("界") == 3
    assert attempts == []


def test_semantic_token_budget_switches_between_explicit_models(tokenizers):
    model, attempts = tokenizers
    text = "Same one. Same two. Same six."
    opts = {"method": "semantic", "max_size": 11, "overlap": 0, "unit": "tokens", "similarity_threshold": 0}
    chunker = Chunker()

    def chunks(operation, name):
        rows = operation(text, tokenizer_name_or_path=name, **opts)
        return [r if isinstance(r, str) else r.text for r in rows]

    for operation in [chunker.chunk_text, chunker.chunk_text_with_metadata, chunker.chunk_text_generator]:
        assert chunks(operation, "gpt2") == ["Same one.", "Same two.", "Same six."]
        assert chunks(operation, model) == ["Same one. Same two.", "Same six."]
    strategy = SemanticChunkingStrategy()
    opts.pop("method")
    assert strategy.chunk(text, tokenizer_name="gpt2", **opts) == ["Same one.", "Same two.", "Same six."]
    assert strategy.chunk(text, tokenizer_name=model, **opts) == ["Same one. Same two.", "Same six."]
    assert strategy.chunk(text, tokenizer_name=f"  {model}  ", **opts) == ["Same one. Same two.", "Same six."]
    assert all(kwargs.get("local_files_only") for _, kwargs in attempts)


def test_native_bpe_token_can_straddle_adjacent_source_scalars(monkeypatch):
    tiktoken = pytest.importorskip("tiktoken")
    ranks = {bytes([i]): i for i in range(256)}
    ranks[b"\xb1Z"] = 256
    encoding = tiktoken.Encoding(name="boundary", pat_str="(?s).+", mergeable_ranks=ranks, special_tokens={})
    monkeypatch.setattr(tiktoken, "encoding_for_model", lambda name: encoding)
    assert encoding.encode("αZ") == [0xCE, 256]
    rows = TokenChunkingStrategy().chunk_with_metadata("αZ", 1)
    assert [(row.text, row.metadata.start_char, row.metadata.end_char) for row in rows] == [("α", 0, 1), ("αZ", 0, 2)]


def test_transformers_local_artifact_without_tiktoken(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    unknown = "[UNK]"
    native = tokenizers.Tokenizer(tokenizers.models.WordLevel({unknown: 0, "quokka": 1, "界": 2}, unk_token=unknown))
    native.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=native, unk_token=unknown).save_pretrained(tmp_path)
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    strategy = TokenChunkingStrategy(tokenizer_name=str(tmp_path))
    rows = strategy.chunk_with_metadata("quokka 界", 1)
    assert [(row.text, row.metadata.start_char, row.metadata.end_char, row.metadata.token_count) for row in rows] == [
        ("quokka", 0, 6, 1),
        ("界", 7, 8, 1),
    ]


@pytest.mark.parametrize("size,overlap", [(1, 0), (4, 2), (7, 3)])
def test_slow_transformers_byte_tokens_share_scalars_and_preserve_whitespace(tokenizers, monkeypatch, size, overlap):
    model, _ = tokenizers

    class SlowBytes(ByteEncoding):
        def __call__(self, text, **kwargs):
            raise NotImplementedError("Slow tokenizers do not expose offsets")

        def encode(self, text, **kwargs):
            return super().encode(text)

        def decode(self, ids, **kwargs):
            return super().decode(ids)

    monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", lambda *a, **kw: SlowBytes())
    text = "  🙂🙂A 🙂A  "
    byte_chars = [i for i, char in enumerate(text) for _ in char.encode()]
    expected = []
    for i in range(0, len(byte_chars), size - overlap):
        positions = byte_chars[i : i + size]
        expected.append((text[positions[0] : positions[-1] + 1], positions[0], positions[-1] + 1, len(positions)))
        if i + size >= len(byte_chars):
            break
    strategy = TokenChunkingStrategy(tokenizer_name=model)
    rows = strategy.chunk_with_metadata(text, size, overlap)
    assert [(r.text, r.metadata.start_char, r.metadata.end_char, r.metadata.token_count) for r in rows] == expected
    assert strategy.chunk(text, size, overlap) == [r[0] for r in expected]


def test_unalignable_slow_tokenizer_returns_flagged_lossless_source_windows(tokenizers, monkeypatch):
    model, _ = tokenizers

    class Normalized:
        def __call__(self, text, **kwargs):
            raise NotImplementedError

        def encode(self, text, **kwargs):
            return [0] * len(text.split())

        def decode(self, ids, **kwargs):
            return "<unk>" * len(ids)

    monkeypatch.setattr(sys.modules["transformers"].AutoTokenizer, "from_pretrained", lambda *a, **kw: Normalized())
    text = "  A   B\n界\tC  "
    strategy = TokenChunkingStrategy(tokenizer_name=model)
    rows = strategy.chunk_with_metadata(text, 2, 0)
    assert "".join(r.text for r in rows) == text
    assert all(
        r.text == text[r.metadata.start_char : r.metadata.end_char] and r.metadata.options["approximate"] for r in rows
    )
    assert strategy.chunk(text, 2, 0) == [r.text for r in rows]


def test_semantic_preserves_word_estimate_if_model_rejects_input(tokenizers, monkeypatch):
    class LimitedEncoding(ByteEncoding):
        def encode(self, text):
            if "marker" in text:
                raise ValueError("special marker in input")
            return super().encode(text)

    monkeypatch.setattr(sys.modules["tiktoken"], "encoding_for_model", lambda name: LimitedEncoding())
    strategy = SemanticChunkingStrategy()
    text = "marker here. marker again."
    rows = strategy.chunk_with_metadata(text, 10, unit="tokens", similarity_threshold=0)
    assert [r.text for r in rows] == [text]
    assert rows[0].metadata.options["approximate"] is True
    assert rows[0].metadata.token_count == int(4 * 1.3)


def test_failed_tokenizer_negative_cache_is_bounded_and_expires(monkeypatch):
    from tldw_Server_API.app.core.Chunking.strategies import tokens as tokens_mod

    clock = [1000.0]
    monkeypatch.setattr(tokens_mod.time, "monotonic", lambda: clock[0])
    cache = tokens_mod._BoundedFailedTokenizerCache(maxsize=3, ttl_seconds=10.0, max_name_len=16)
    cache.add("x" * 17)
    assert len(cache) == 0
    for name in ("a", "b", "c", "d"):
        cache.add(name)
    assert len(cache) == 3
    assert "a" not in cache
    assert "d" in cache
    clock[0] += 11.0
    assert "d" not in cache
    assert len(cache) == 0
