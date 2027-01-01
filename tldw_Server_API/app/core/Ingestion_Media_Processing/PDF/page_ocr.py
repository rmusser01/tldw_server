"""Bound the rendered images awaiting OCR for a single PDF document."""

import contextvars
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from typing import TypeVar

import pymupdf

_Result = TypeVar("_Result")


def process_ocr_pages(
    document: pymupdf.Document,
    *,
    dpi: int,
    concurrency: int,
    recognize: Callable[[bytes], _Result],
    record: Callable[[int, _Result], None],
    skip_page: Callable[[int, pymupdf.Page], bool] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    """Render on the owning thread and record completed OCR by one-based page number."""
    capacity = max(1, int(concurrency))
    scale = max(dpi, 72) / 72.0
    matrix = pymupdf.Matrix(scale, scale)
    pending: dict[Future[_Result], int] = {}

    def drain_completed() -> None:
        completed, _ = wait(pending, return_when=FIRST_COMPLETED)
        while completed:
            future = completed.pop()
            index = pending.pop(future)
            try:
                result = future.result()
            finally:
                # A failed Future holds the traceback (and the provider's image argument).
                del future
            record(index, result)

    def run(image: bytes) -> _Result:
        if checkpoint:
            checkpoint()
        return recognize(image)

    pool = ThreadPoolExecutor(max_workers=capacity)
    try:
        for index, page in enumerate(iter(document), start=1):
            if len(pending) == capacity:
                drain_completed()
            if checkpoint:
                checkpoint()
            if skip_page and skip_page(index, page):
                continue
            image = page.get_pixmap(matrix=matrix, alpha=False).tobytes("png")
            pending[pool.submit(contextvars.copy_context().run, run, image)] = index
            del image

        while pending:
            drain_completed()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        pending.clear()
