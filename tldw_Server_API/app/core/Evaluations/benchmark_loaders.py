"""Read benchmark sources incrementally and shape each selected record once."""

from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
import os
import random
import re
import threading
import zipfile
from collections.abc import Buffer, Generator, Iterator, Sequence
from importlib import resources
from itertools import batched, islice
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urljoin, urlsplit

from loguru import logger

from tldw_Server_API.app.core.http_client import DEFAULT_MAX_REDIRECTS, stream_response
from tldw_Server_API.app.core.LLM_Calls.bounded_daemon import BoundedDaemonPool, await_bounded_daemon_with_timeout

if TYPE_CHECKING:
    from tldw_Server_API.app.core.Evaluations.benchmark_registry import BenchmarkConfig, BenchmarkRegistry

_LOADER_POOL = BoundedDaemonPool(4)
_MAX_JSON_BYTES = 64 * 1024 * 1024
_MAX_LINE_CHARS = 8 * 1024 * 1024
_HF_PREFIX = "https://huggingface.co/datasets/"


class _ResponseReader(io.RawIOBase):
    """Expose transport chunks to TextIOWrapper without splitting quoted CSV records."""

    def __init__(self, chunks: Iterator[bytes], stop: threading.Event | None):
        self.chunks = chunks
        self.stop = stop
        self.pending = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Buffer, /) -> int:
        if self.stop and self.stop.is_set():
            return 0
        while not self.pending:
            chunk = next(self.chunks, None)
            if chunk is None:
                return 0
            self.pending = memoryview(chunk)
        target = memoryview(buffer).cast("B")
        count = min(len(target), len(self.pending))
        target[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count


@contextlib.contextmanager
def _open_source(source: str, stop: threading.Event | None = None) -> Iterator[Any]:
    """Own the file or checked HTTP response for exactly the lifetime of iteration."""
    if source.startswith(("http://", "https://")):
        for _ in range(DEFAULT_MAX_REDIRECTS + 1):
            with stream_response(
                method="GET", url=source, headers={"Accept-Encoding": "identity"}, timeout=30
            ) as response:
                if response.is_redirect and response.headers.get("location"):
                    source = urljoin(source, response.headers["location"])
                    continue
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("Expected uncompressed benchmark data")
                with io.BufferedReader(_ResponseReader(response.iter_bytes(), stop)) as raw:
                    yield raw
                return
        raise ValueError("Too many benchmark redirects")
    if source.lower().endswith(".zip"):
        with zipfile.ZipFile(source) as archive:
            member = next((n for n in archive.namelist() if n.lower().endswith(".csv")), None)
            if not member:
                raise ValueError("Benchmark archive contains no CSV")
            with archive.open(member) as raw:
                yield raw
    else:
        with open(source, "rb") as raw:
            yield raw


def _json_document(source: str, stop: threading.Event | None = None) -> Any:
    """JSON envelopes require the complete document. Cap these separately from record streams."""
    if stop and stop.is_set():
        return []
    chunks = bytearray()
    with _open_source(source, stop) as raw:
        while not (stop and stop.is_set()):
            remaining = (_MAX_JSON_BYTES + 1) - len(chunks)
            chunk = raw.read(min(65536, remaining))
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > _MAX_JSON_BYTES:
                raise ValueError("Benchmark JSON exceeds 64 MiB. Use JSONL for larger datasets.")
    if stop and stop.is_set():
        return []
    return json.loads(chunks)


def _lines(stream: io.TextIOWrapper, stop: threading.Event | None) -> Iterator[str]:
    """Include original line endings so the CSV reader can reconstruct quoted fields."""
    while not (stop and stop.is_set()):
        line = stream.readline(_MAX_LINE_CHARS + 1)
        if not line:
            return
        if len(line) > _MAX_LINE_CHARS:
            raise ValueError("Benchmark line exceeds the supported size")
        yield line


class DatasetLoader:
    """List-returning helpers and a shared iterator for local and remote records."""

    @staticmethod
    def iter_rows(
        source: str, data_format: str, *, delimiter: str = ",", stop: threading.Event | None = None
    ) -> Generator[dict[str, Any], None, None]:
        """Read a JSON envelope or stream complete CSV and JSONL records."""
        if data_format == "json":
            data = _json_document(source, stop)
            if isinstance(data, dict):
                for key in ("data", "eval_data", "items", "questions", "examples", "samples", "dataset"):
                    if isinstance(data.get(key), list):
                        data = data[key]
                        break
                else:
                    data = [data]
            if not isinstance(data, list):
                raise ValueError("Expected a benchmark JSON object or array")
            yield from data
            return
        if data_format not in {"csv", "jsonl"}:
            raise ValueError(f"Unsupported dataset format: {data_format}")
        with _open_source(source, stop) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as text:
            lines = _lines(text, stop)
            if data_format == "csv":
                yield from csv.DictReader(lines, delimiter=delimiter)
            else:
                for line in lines:
                    if line.strip():
                        yield json.loads(line)

    @staticmethod
    def load_json(source: str) -> list[dict[str, Any]]:
        return list(DatasetLoader.iter_rows(source, "json"))

    @staticmethod
    def load_jsonl(source: str) -> list[dict[str, Any]]:
        return list(DatasetLoader.iter_rows(source, "jsonl"))

    @staticmethod
    def load_csv(source: str, delimiter: str = ",") -> list[dict[str, Any]]:
        return list(DatasetLoader.iter_rows(source, "csv", delimiter=delimiter))

    @staticmethod
    def iter_huggingface(
        dataset_id: str, split: str = "test", revision: str | None = None, name: str | None = None
    ) -> Generator[dict[str, Any], None, None]:
        """Ask the provider for an iterable dataset and close it even on early termination."""
        try:
            from datasets import load_dataset
        except ImportError:
            logger.error("HuggingFace datasets library not installed")
            return
        try:
            revision = revision or os.getenv("HF_DATASETS_DEFAULT_REVISION")
            dataset = load_dataset(dataset_id, name=name, split=split, revision=revision, streaming=True)  # nosec B615
        except Exception:
            logger.error("Failed to open HuggingFace benchmark dataset")
            return
        with contextlib.ExitStack() as stack:
            iterator = iter(dataset)
            if callable(getattr(dataset, "close", None)):
                stack.callback(dataset.close)
            if iterator is not dataset and callable(getattr(iterator, "close", None)):
                stack.callback(iterator.close)
            for item in iterator:
                yield dict(item)

    @staticmethod
    def load_huggingface(
        dataset_id: str,
        split: str = "test",
        limit: int | None = None,
        revision: str | None = None,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        with contextlib.closing(DatasetLoader.iter_huggingface(dataset_id, split, revision, name)) as rows:
            return list(islice(rows, limit))

    @staticmethod
    def stream_large_file(
        source: str, format: str = "jsonl", chunk_size: int = 1000, *, delimiter: str = ","
    ) -> Generator[list[dict[str, Any]], None, None]:
        """Group rows without consuming the remainder or splitting CSV records."""
        with contextlib.closing(DatasetLoader.iter_rows(source, format, delimiter=delimiter)) as rows:
            for batch in batched(rows, chunk_size):
                yield list(batch)


class BenchmarkDatasetLoader:
    """Compatibility entry points for established benchmark-specific loaders."""

    @staticmethod
    def load_mmlu_pro(source: str | None = None) -> list[dict[str, Any]]:
        return load_benchmark_dataset("mmlu_pro", source)

    @staticmethod
    def load_simple_bench(source: str | None = None) -> list[dict[str, Any]]:
        return load_benchmark_dataset("simple_bench", source)

    @staticmethod
    def load_simpleqa(source: str | None = None) -> list[dict[str, Any]]:
        return load_benchmark_dataset("simpleqa", source)

    @staticmethod
    def load_gpqa(source: str | None = None, subset: str = "diamond") -> list[dict[str, Any]]:
        return load_benchmark_dataset("gpqa_diamond", source, subset=subset)

    @staticmethod
    def _shape_gpqa_row(row: dict[str, Any], index: int) -> dict[str, Any]:
        """A GPQA row holds the correct answer and three incorrect ones in named columns. The choices are
        shuffled once per item, seeded by its Record ID, so a run is reproducible and A is not always right."""
        if "Correct Answer" not in row:
            return row  # already in the benchmark's fields (a local file)
        correct = str(row["Correct Answer"]).strip()
        choices = [correct] + [str(row[f"Incorrect Answer {n}"]).strip() for n in (1, 2, 3)]
        random.Random(str(row.get("Record ID") or index)).shuffle(choices)  # nosec B311 - reproducible order, not security
        return {
            "question": row.get("Question", ""),
            "choices": choices,
            "correct_answer": chr(65 + choices.index(correct)),
            "category": row.get("Subdomain") or row.get("High-level domain") or "general",
            "_original": row,
        }

    @staticmethod
    def load_bullshit_benchmark(source: str | None = None) -> list[dict[str, Any]]:
        """Load and normalize the bullshit benchmark dataset."""
        if source and source.startswith("builtin://"):
            builtin_id = source.replace("builtin://", "", 1)
            if builtin_id not in {"bullshit_benchmark_v2", "bullshit_benchmark"}:
                raise ValueError(f"Unsupported builtin bullshit benchmark source: {source}")
            source = None

        if source:
            payload = _json_document(source)
        else:
            pkg = "tldw_Server_API.app.core.Evaluations.data.bullshit_benchmark"
            with resources.files(pkg).joinpath("questions_v2.json").open("r", encoding="utf-8") as f:
                payload = json.load(f)

        if not isinstance(payload, dict):
            raise ValueError("Bullshit benchmark payload must be a JSON object")
        techniques = payload.get("techniques")
        if not isinstance(techniques, list):
            raise ValueError("Bullshit benchmark payload must contain a top-level 'techniques' list")

        rows: list[dict[str, Any]] = []
        for technique in techniques:
            if not isinstance(technique, dict):
                continue
            technique_id = str(technique.get("technique", "")).strip()
            technique_description = str(technique.get("description", "")).strip()
            questions = technique.get("questions", [])
            if not isinstance(questions, list):
                continue
            for question in questions:
                if not isinstance(question, dict):
                    continue
                required_fields = ("id", "question", "nonsensical_element", "domain")
                missing_fields = [field for field in required_fields if field not in question]
                if missing_fields:
                    raise ValueError(f"Missing required field(s) {missing_fields} for technique={technique_id}")
                rows.append(
                    {
                        "id": question["id"],
                        "question": question["question"],
                        "nonsensical_element": question["nonsensical_element"],
                        "domain": question["domain"],
                        "technique": technique_id,
                        "technique_description": technique_description,
                        "is_control": bool(question.get("is_control", False)),
                    }
                )

        rows.sort(key=lambda row: str(row.get("id", "")))
        return [row for row in rows if not row.get("is_control", False)]


def _with_simpleqa_topic(row: dict) -> dict:
    """OpenAI's official CSV stores the topic inside a stringified metadata dictionary."""
    if "topic" in row:
        return row
    metadata = row.get("metadata")
    if isinstance(metadata, str) and len(metadata) <= 16384:
        try:
            metadata = json.loads(metadata)
        except (ValueError, RecursionError):
            try:
                metadata = ast.literal_eval(metadata)
            except (SyntaxError, ValueError, RecursionError):
                return row
    if isinstance(metadata, dict) and isinstance(metadata.get("topic"), str):
        return {**row, "topic": metadata["topic"]}
    return row


def _dataset_rows(
    benchmark_name: str,
    source: str,
    data_format: str,
    delimiter: str,
    subset: str,
    stop: threading.Event | None,
) -> Generator[dict[str, Any], None, None]:
    """Choose a transport by the configured format, with support for verified archives and folders."""
    if benchmark_name == "bullshit_benchmark" and data_format == "custom":
        yield from BenchmarkDatasetLoader.load_bullshit_benchmark(source)
        return
    if data_format == "huggingface" or source.startswith("huggingface://"):
        dataset_id = source.removeprefix("huggingface://").removeprefix(_HF_PREFIX)
        if benchmark_name in {"gpqa", "gpqa_diamond"}:
            yield from DatasetLoader.iter_huggingface(dataset_id, split="train", name=f"gpqa_{subset}")
        else:
            yield from DatasetLoader.iter_huggingface(dataset_id)
        return
    if not source.startswith(("http://", "https://")) and Path(source).is_dir():
        candidates = (p for p in Path(source).iterdir() if p.suffix.lower() in {".csv", ".json", ".jsonl", ".zip"})
        path = min(candidates, key=lambda p: ("verified" not in p.name.lower(), p.name), default=None)
        if path is None:
            return
        source = str(path)
        data_format = path.suffix[1:].lower()
    if data_format == "zip" or source.lower().endswith(".zip"):
        data_format = "csv"
    yield from DatasetLoader.iter_rows(source, data_format, delimiter=delimiter, stop=stop)


def _normalize_row(config: BenchmarkConfig, row: dict[str, Any], index: int) -> dict[str, Any]:
    """Preserve canonical loader fields and fill missing evaluator fields from source columns."""
    if config.name in {"gpqa", "gpqa_diamond"} and "choices" not in row:
        row = BenchmarkDatasetLoader._shape_gpqa_row(row, index)
    if config.name == "simple_bench" and "choices" not in row and "prompt" in row:
        prompt = row["prompt"]
        row = {
            **row,
            "_original": row,
            "question": prompt.split("\n\n", 1)[0],
            "choices": [choice.strip() for choice in re.findall(r"[A-F]\.\s*([^\n]+)", prompt)],
        }
    item = dict(row)
    for target, field in config.field_mappings.items():
        if field in row:
            item.setdefault(target, row[field])
    if config.evaluation_type == "simpleqa":
        return _with_simpleqa_topic(item)
    if config.evaluation_type == "multiple_choice":
        choices = item.get("choices")
        if isinstance(choices, str):
            choices = json.loads(choices)
            if not isinstance(choices, list):
                raise ValueError("Expected multiple-choice options as an array")
            item["choices"] = choices
        answer = item.get("correct_answer")
        if answer is None and config.name == "mmlu_pro":
            answer = item.get("answer_index", item.get("answer_idx"))
        if isinstance(answer, str) and answer.strip().isdigit():
            answer = int(answer)
        if isinstance(answer, int):
            if not isinstance(choices, list) or not 0 <= answer < len(choices):
                raise ValueError("Answer index outside benchmark choices")
            item["correct_answer"] = chr(65 + answer)
    return item


def iter_benchmark_dataset(
    benchmark_name: str,
    source: str | None = None,
    *,
    config: BenchmarkConfig | None = None,
    registry: BenchmarkRegistry | None = None,
    filter_categories: Sequence[str] | None = None,
    delimiter: str = ",",
    subset: str = "diamond",
    stop: threading.Event | None = None,
) -> Generator[dict[str, Any], None, None]:
    """Resolve the registered source once and filter normalized records in input order."""
    from tldw_Server_API.app.core.Evaluations.benchmark_recipes import QARecipe, SimpleQARecipe
    from tldw_Server_API.app.core.Evaluations.benchmark_registry import get_registry

    if config is None:
        active_registry = registry if registry is not None else get_registry()
        config = active_registry.get("gpqa_diamond" if benchmark_name == "gpqa" else benchmark_name)
    if not source:
        if not config:
            return
        source = config.dataset_source
    if config and (source == config.dataset_source or isinstance(config.recipe, (QARecipe, SimpleQARecipe))):
        data_format = config.dataset_format
    else:
        data_format = Path(urlsplit(source).path).suffix[1:].lower()
        if source.startswith(("huggingface://", _HF_PREFIX)):
            data_format = "huggingface"
        elif benchmark_name == "bullshit_benchmark":
            data_format = "custom"
        elif not data_format and config:
            data_format = config.dataset_format
    allowed = set(filter_categories or ())
    rows = _dataset_rows(benchmark_name, source, data_format, delimiter, subset, stop)
    with contextlib.closing(rows):
        for index, row in enumerate(rows):
            if stop and stop.is_set():
                return
            item = _normalize_row(config, row, index) if config else row
            if not allowed or any(str(item[key]) in allowed for key in ("category", "topic", "domain") if key in item):
                yield item


def load_benchmark_dataset(
    benchmark_name: str,
    source: str | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Collect only the requested prefix of matching records."""
    with contextlib.closing(iter_benchmark_dataset(benchmark_name, source, **kwargs)) as rows:
        return list(islice(rows, limit))


async def load_benchmark_dataset_async(
    benchmark_name: str,
    *,
    config: BenchmarkConfig,
    limit: int | None,
    filter_categories: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Offload blocking sources, retaining the worker slot until the iterator closes."""
    stop = threading.Event()
    try:
        return await await_bounded_daemon_with_timeout(
            lambda: load_benchmark_dataset(
                benchmark_name, config=config, limit=limit, filter_categories=filter_categories, stop=stop
            ),
            pool=_LOADER_POOL,
            name="benchmark-loader",
            timeout_seconds=300,
            timeout_message="Benchmark dataset load timed out",
        )
    finally:
        stop.set()


def validate_dataset_format(data: list[dict[str, Any]], required_fields: list[str]) -> tuple[bool, list[str]]:
    """Validate that dataset has required fields.

    Args:
        data: Dataset to validate
        required_fields: List of required field names

    Returns:
        Tuple of (is_valid, list_of_missing_fields)
    """
    if not data:
        return False, ["Dataset is empty"]

    # Check first item for fields
    first_item = data[0]
    missing_fields = []

    for field in required_fields:
        if field not in first_item:
            missing_fields.append(field)

    return len(missing_fields) == 0, missing_fields
