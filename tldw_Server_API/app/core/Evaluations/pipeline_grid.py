"""Index RAG evaluation sweeps without expanding their Cartesian products."""

import random
import sys
from bisect import bisect_right
from math import prod
from typing import Any

MAX_TRIALS = 1000


def _choices(value: Any) -> list[Any]:
    """Preserve the first occurrence of each stringified option, including None."""
    unique: dict[str, Any] = {}
    for item in value if isinstance(value, list) else [value]:
        unique.setdefault(str(item), item)
    return list(unique.values())


class _Block:
    """An ordered concatenation of alternative parameter products."""

    def __init__(self, options: Any) -> None:
        self.ends: list[int] = []
        self.alternatives: list[dict[str, list[Any]]] = []
        self.size = 0
        for alternative in options if isinstance(options, list) else [options]:
            fields = {key: _choices(value) for key, value in (alternative or {}).items()}
            self.alternatives.append(fields)
            self.size += prod(map(len, fields.values()))
            self.ends.append(self.size)

    def at(self, index: int) -> dict[str, Any]:
        """Locate one alternative, varying its rightmost field fastest."""
        pos = bisect_right(self.ends, index)
        if pos:
            index -= self.ends[pos - 1]
        fields = self.alternatives[pos]
        selected = {}
        for name, values in reversed(fields.items()):
            index, offset = divmod(index, len(values))
            selected[name] = values[offset]
        return {name: selected[name] for name in fields}


def _sample(size: int, count: int) -> list[int]:
    """Match legacy sampling with a private seed, including very large products."""
    rng = random.Random(42)  # nosec B311 - reproducible trial selection
    if size <= sys.maxsize:
        return rng.sample(range(size), count)
    # random.sample needs len(range(size)), which overflows past sys.maxsize.
    indices: dict[int, None] = {}
    while len(indices) < count:
        indices[rng.randrange(size)] = None
    return list(indices)


class PipelineGrid:
    """Enforce the trial budget before decoding any configurations."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.blocks = {
            "chunking": _Block(spec.get("chunking")),
            "retriever": _Block(spec.get("retrievers") or {}),
            "reranker": _Block(spec.get("rerankers") or {}),
            "rag": _Block(spec.get("rag")),
        }
        self.size = prod(block.size for block in self.blocks.values())
        limit = spec.get("max_trials")
        if limit is None:
            if self.size > MAX_TRIALS:
                raise ValueError(f"Sweeps over {MAX_TRIALS} trials require an explicit max_trials")
            limit = self.size
        elif not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= MAX_TRIALS:
            raise ValueError(f"max_trials must be an integer between 1 and {MAX_TRIALS}")
        self.count = min(limit, self.size)
        self.sample = spec.get("search_strategy") == "random" and self.count < self.size

    def _trial_at(self, index: int) -> dict[str, Any]:
        """Decode an index in the same order as itertools.product."""
        trial = {}
        for name, block in reversed(self.blocks.items()):
            index, offset = divmod(index, block.size)
            trial[name] = block.at(offset)
        return {name: trial[name] for name in self.blocks}

    def trials(self) -> list[dict[str, Any]]:
        """Only materialize the admitted prefix or random sample."""
        indices = _sample(self.size, self.count) if self.sample else range(self.count)
        return [self._trial_at(index) for index in indices]
