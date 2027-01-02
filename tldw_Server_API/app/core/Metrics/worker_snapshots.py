"""Sum the Prometheus counters of all API worker processes of one server.

Every worker counts in its own memory, and a scrape reaches any one of them. With
``TLDW_METRICS_WORKER_DIR`` set, each worker publishes its metrics text there, and the
worker that answers a scrape adds up the counters and histograms of all of them.
Gauges are those of the answering worker. Without the variable nothing changes.

A total must never fall, or Prometheus takes it for a restart and counts everything
again. So a scrape adds published text only, also for its own worker, nothing deletes
the text of a dead worker, and the sum does not depend on the order. See ADR-375.
"""

from __future__ import annotations

import math
import os
import threading
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger

from tldw_Server_API.app.core.Metrics import metrics_manager

WORKER_DIR_ENV = "TLDW_METRICS_WORKER_DIR"
PUBLISH_SECONDS = 5.0
_SUMMED_TYPES = frozenset({"counter", "histogram", "summary"})

_lock = threading.Lock()
_ids: dict[int, str] = {}
_published: dict[Path, str] = {}


@dataclass
class _Family:
    """One metric with its header lines and samples."""

    type: str = ""
    header: list[str] = field(default_factory=list)
    samples: dict[str, float] = field(default_factory=dict)


def render_own_metrics() -> str:
    """Render the project registry and the default registry of ``prometheus_client`` of this process."""
    text = metrics_manager.get_metrics_registry().export_prometheus_format() or ""
    try:
        from prometheus_client import REGISTRY, generate_latest

        text = (text + "\n" + generate_latest(REGISTRY).decode("utf-8")).strip() + "\n"
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        if shared_directory():
            raise  # half of the counters would look like a restart; the last full text stays published
        logger.debug("metrics: failed to augment with prometheus_client registry")
    return text


def _worker_id() -> str:
    """Name this process; the random part keeps a reused PID from replacing a dead worker's counts."""
    pid = os.getpid()
    return _ids.setdefault(pid, f"{pid}-{uuid.uuid4().hex}")


def _publish(directory: Path, kind: str, render: Callable[[], str]) -> tuple[Path, str]:
    """Render this worker's metrics and publish them; return the text the other workers see.

    Raises:
        OSError: Nothing of this worker could be published yet, so no other worker can repeat its counts.
    """
    path = directory / f"{_worker_id()}.{kind}.prom"
    with _lock:  # an older rendering must not replace a newer one
        text = render()
        try:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(text, encoding="utf-8", newline="")
            os.replace(temporary, path)
            _published[path] = text
        except OSError as exc:
            if path not in _published:
                raise
            logger.warning(f"Could not publish the metrics of this worker to {directory}: {exc}")
        return path, _published[path]


def _parse(text: str) -> dict[str, _Family]:
    """Split the text our two exporters write (no timestamps, a header before every sample)."""
    families: dict[str, _Family] = {}
    family = _Family()
    for line in text.split("\n"):  # not splitlines(): label values may contain other line separators
        if line.startswith(("# HELP ", "# TYPE ")):
            _, keyword, name, *rest = line.split(" ", 3)
            family = families.setdefault(name, _Family())
            if keyword == "TYPE" and not family.type:
                family.type = rest[0]
                family.header.append(line)
            elif keyword == "HELP" and not family.header:
                family.header.append(line)
        elif line and not line.startswith("#"):
            series, value = line.rsplit(" ", 1)
            family.samples.setdefault(series, float(value))
    return families


def _sum(own: str, others: list[str]) -> str:
    """Add the counters and histograms of the other workers to this worker's text."""
    families = _parse(own)
    values = {
        name: {series: [value] for series, value in family.samples.items()} for name, family in families.items()
    }
    for text in others:
        for name, family in _parse(text).items():
            if family.type not in _SUMMED_TYPES:
                continue
            families.setdefault(name, family)
            merged = values.setdefault(name, {})
            for series, value in family.samples.items():
                merged.setdefault(series, []).append(value)
    lines: list[str] = []
    for name, family in families.items():
        lines += family.header
        # fsum: a plain sum depends on the order and could fall by a rounding step.
        lines += [f"{series} {math.fsum(parts)}" for series, parts in values[name].items()]
    return "\n".join(lines) + "\n"


def export(kind: str, render: Callable[[], str]) -> str:
    """Return the metrics text for a scrape, summed over the workers when they share a directory.

    Args:
        kind: Name of the exported registry; only texts of the same kind are added up.
        render: Returns this worker's own metrics in Prometheus text format.

    Raises:
        OSError: The counts of a worker cannot be shared or read. A failed scrape is a gap in
            the data, a total without that worker would be a false restart.
    """
    directory = shared_directory()
    if not directory:
        return render()
    path, own = _publish(Path(directory), kind, render)
    # ponytail: dead workers stay as one file each; merge them if a launcher that replaces workers all the time needs it.
    # listdir() and bytes on purpose: Path.glob() hides errors, and read_text() turns "\r" in a label into a line end.
    others = [
        (path.parent / name).read_bytes().decode("utf-8")
        for name in os.listdir(directory)
        if name.endswith(f".{kind}.prom") and name != path.name
    ]
    return _sum(own, others)


def shared_directory() -> str | None:
    """Return the directory the workers of this server share, or None when they share none."""
    return os.getenv(WORKER_DIR_ENV) or None


def start(directory: str, renderers: Mapping[str, Callable[[], str]]) -> Callable[[], None]:
    """Publish this worker's metrics every few seconds, so that they count without a scrape of this worker.

    Returns:
        A function that publishes the last counts and stops.
    """
    stopped = threading.Event()

    def publish_all() -> None:
        for kind, render in renderers.items():
            try:
                _publish(Path(directory), kind, render)
            except Exception as exc:  # noqa: BLE001 - one exporter must not stop the others or the thread
                logger.warning(f"Could not share the {kind} metrics of this worker: {exc}")

    def run() -> None:
        publish_all()
        while not stopped.wait(PUBLISH_SECONDS):
            publish_all()

    thread = threading.Thread(target=run, name="metrics-worker-snapshots", daemon=True)
    thread.start()

    def stop() -> None:
        stopped.set()
        thread.join(timeout=PUBLISH_SECONDS)
        publish_all()

    return stop
