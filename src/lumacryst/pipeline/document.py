"""A document: a source plus a list of steps, with undo/redo (O02, H05).

Pipeline states are immutable values, so undo/redo just swaps states, and
evaluation results are cached by (source, steps prefix).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lumacryst.core.data import DataCollection
from lumacryst.pipeline.steps import Step

FORMAT_VERSION = 1


# --------------------------------------------------------------------------- sources
@dataclass(frozen=True)
class FileSource:
    path: str
    format: str | None = None

    def load(self) -> DataCollection:
        from lumacryst.io.readers import read_structure

        return read_structure(self.path, format=self.format)

    def describe(self) -> str:
        return Path(self.path).name

    def to_dict(self) -> dict[str, Any]:
        return {"type": "file", "path": self.path, "format": self.format}


@dataclass(frozen=True)
class MemorySource:
    """Data built in memory (builders, scripts, tests). ``key`` identifies it."""

    key: str
    data: DataCollection = field(compare=False, hash=False, repr=False)

    def load(self) -> DataCollection:
        return self.data

    def describe(self) -> str:
        return self.key

    def to_dict(self) -> dict[str, Any]:
        raise TypeError("in-memory sources cannot be saved yet (needs project files, A07)")


Source = FileSource | MemorySource


def source_from_dict(d: dict[str, Any]) -> Source:
    if d.get("type") == "file":
        return FileSource(d["path"], d.get("format"))
    raise ValueError(f"unknown source type {d.get('type')!r}")


# --------------------------------------------------------------------------- state
@dataclass(frozen=True)
class PipelineState:
    source: Source
    steps: tuple[Step, ...] = ()

    def with_step(self, step: Step) -> PipelineState:
        return PipelineState(self.source, (*self.steps, step))

    def to_dict(self) -> dict[str, Any]:
        return {
            "lumacryst_pipeline": FORMAT_VERSION,
            "source": self.source.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> PipelineState:
        if d.get("lumacryst_pipeline") != FORMAT_VERSION:
            raise ValueError("not a LumaCryst pipeline (or an unsupported version)")
        return PipelineState(
            source_from_dict(d["source"]), tuple(Step.from_dict(s) for s in d["steps"])
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @staticmethod
    def from_json(text: str) -> PipelineState:
        return PipelineState.from_dict(json.loads(text))


class Evaluator:
    """Evaluates states with an LRU cache keyed by (source, steps prefix)."""

    def __init__(self, max_entries: int = 32):
        self._cache: OrderedDict[tuple, DataCollection] = OrderedDict()
        self.max_entries = max_entries

    def _get(self, key):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _put(self, key, value):
        self._cache[key] = value
        self._cache.move_to_end(key)
        while len(self._cache) > self.max_entries:
            self._cache.popitem(last=False)

    def evaluate(self, state: PipelineState) -> DataCollection:
        # Find the longest cached prefix, then apply the remaining steps.
        start, data = 0, None
        for k in range(len(state.steps), -1, -1):
            data = self._get((state.source, state.steps[:k]))
            if data is not None:
                start = k
                break
        if data is None:
            data = state.source.load()
            self._put((state.source, ()), data)
        for k in range(start, len(state.steps)):
            data = state.steps[k].apply(data)
            self._put((state.source, state.steps[: k + 1]), data)
        return data


# --------------------------------------------------------------------------- document
class Document:
    """The structure being worked on, with history."""

    def __init__(self, source: Source, max_history: int = 200):
        self.evaluator = Evaluator()
        self.state = PipelineState(source)
        self.max_history = max_history
        self._undo: list[tuple[PipelineState, str]] = []
        self._redo: list[tuple[PipelineState, str]] = []
        self.data = self.evaluator.evaluate(self.state)  # raises if the source is bad

    @classmethod
    def open(cls, path: str | Path, format: str | None = None) -> Document:
        return cls(FileSource(str(path), format))

    @classmethod
    def from_data(cls, data: DataCollection, key: str = "untitled") -> Document:
        return cls(MemorySource(key, data))

    # ------------------------------------------------------------------ editing
    def apply(self, step: Step) -> DataCollection:
        """Add a step. Raises StepError (and changes nothing) if it cannot be applied."""
        new_state = self.state.with_step(step)
        data = self.evaluator.evaluate(new_state)
        self._undo.append((self.state, step.describe()))
        del self._undo[: -self.max_history]
        self._redo.clear()
        self.state, self.data = new_state, data
        return data

    def undo(self) -> str | None:
        if not self._undo:
            return None
        previous, label = self._undo.pop()
        self._redo.append((self.state, label))
        self.state = previous
        self.data = self.evaluator.evaluate(previous)
        return label

    def redo(self) -> str | None:
        if not self._redo:
            return None
        nxt, label = self._redo.pop()
        self._undo.append((self.state, label))
        self.state = nxt
        self.data = self.evaluator.evaluate(nxt)
        return label

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1][1] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][1] if self._redo else None
