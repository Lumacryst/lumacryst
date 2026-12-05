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
    #: Called with (done, total, what) while a long file is read; not part of the
    #: source's identity, so two sources that differ only here are the same source.
    progress: Any = field(default=None, compare=False, hash=False, repr=False)

    def load(self) -> DataCollection:
        from lumacryst.io.readers import read_structure

        return read_structure(self.path, format=self.format, progress=self.progress)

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


def _freeze(v):
    return tuple(_freeze(x) for x in v) if isinstance(v, list | tuple) else v


def _thaw(v):
    return [_thaw(x) for x in v] if isinstance(v, tuple) else v


@dataclass(frozen=True)
class BuildSource:
    """A structure made by a builder (bulk crystal, standard surface, ...). Saveable,
    because the builder and its parameters fully describe it."""

    builder: str
    params: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def make(cls, builder: str, **params) -> BuildSource:
        if builder not in BUILDERS:
            raise ValueError(f"unknown builder {builder!r}")
        return cls(builder, tuple(sorted((k, _freeze(v)) for k, v in params.items())))

    def load(self) -> DataCollection:
        from lumacryst.analysis.bonding import detect_bonds
        from lumacryst.core.data import Structure

        atoms = BUILDERS[self.builder](**dict(self.params))
        s = Structure.from_ase(atoms)
        return DataCollection(
            structure=s, bonds=detect_bonds(s), metadata={"builder": self.builder}
        )

    def describe(self) -> str:
        p = dict(self.params)
        if self.builder == "bulk":
            return f"{p.get('name')} ({p.get('crystalstructure') or 'reference'})"
        if self.builder == "surface":
            return f"{p.get('symbol')} {p.get('surface')}"
        if self.builder == "nanoparticle":
            return f"{p.get('symbol')} {p.get('shape')}"
        if self.builder == "molecule":
            return str(p.get("name") or p.get("smiles") or "molecule")
        if self.builder == "moire":
            return f"{p.get('layer', 'graphene')} twisted {float(p.get('angle', 0)):.2f}°"
        if self.builder == "spacegroup":
            from lumacryst.builders.spacegroup import symbol

            els = []
            for site in p.get("sites", ()):
                if site[0] not in els:
                    els.append(site[0])
            try:
                sg = symbol(int(p.get("spacegroup", 1)), int(p.get("setting", 1)))
            except ValueError:
                sg = str(p.get("spacegroup"))
            return f"{'-'.join(els)} ({sg.replace(' ', '')})"
        return self.builder

    def to_dict(self) -> dict[str, Any]:
        return {"type": "build", "builder": self.builder,
                "params": {k: _thaw(v) for k, v in self.params}}  # fmt: skip


def _bulk(**p):
    from lumacryst.builders.crystals import build_bulk

    return build_bulk(**p)


def _surface(**p):
    from lumacryst.builders.crystals import build_standard_surface

    return build_standard_surface(**p)


def _nanoparticle(**p):
    from lumacryst.builders.nanoparticles import build_nanoparticle

    return build_nanoparticle(**p)


def _moire(**p):
    from lumacryst.builders.moire import build_from_params

    return build_from_params(**p)


def _molecule(**p):
    from lumacryst.builders.molecules import build_molecule

    return build_molecule(**p)


def _lowdim(**p):
    from lumacryst.builders.lowdim import build_from_params

    return build_from_params(**p)


def _spacegroup(**p):
    from lumacryst.builders.spacegroup import build_from_spacegroup

    return build_from_spacegroup(**p)


BUILDERS = {"bulk": _bulk, "surface": _surface, "nanoparticle": _nanoparticle,
            "spacegroup": _spacegroup, "molecule": _molecule, "moire": _moire,
            "lowdim": _lowdim}  # fmt: skip

Source = FileSource | MemorySource | BuildSource


def source_from_dict(d: dict[str, Any]) -> Source:
    if d.get("type") == "file":
        return FileSource(d["path"], d.get("format"))
    if d.get("type") == "build":
        return BuildSource.make(d["builder"], **d.get("params", {}))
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

    def evaluate(self, state: PipelineState, frame: int = 0) -> DataCollection:
        """The pipeline's result for ``frame`` of a trajectory (frame 0 otherwise)."""
        # Find the longest cached prefix, then apply the remaining steps.
        start, data = 0, None
        for k in range(len(state.steps), -1, -1):
            data = self._get((state.source, frame, state.steps[:k]))
            if data is not None:
                start = k
                break
        if data is None:
            data = self._get((state.source, 0, ()))
            if data is None:
                data = state.source.load()
                self._put((state.source, 0, ()), data)
            if frame:
                from lumacryst.io.trajectory import frame_data

                data = frame_data(data, frame)
                self._put((state.source, frame, ()), data)
        for k in range(start, len(state.steps)):
            data = state.steps[k].apply(data)
            self._put((state.source, frame, state.steps[: k + 1]), data)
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
        #: Current frame of a trajectory (view state, not part of the pipeline).
        self.frame = 0
        self.data = self.evaluator.evaluate(self.state)  # raises if the source is bad

    @classmethod
    def open(cls, path: str | Path, format: str | None = None, progress=None) -> Document:
        """Open a file. ``progress(done, total, what)`` is called while a long file is
        indexed, so a caller on a worker thread can show progress and cancel."""
        return cls(FileSource(str(path), format, progress))

    @classmethod
    def build(cls, builder: str, **params) -> Document:
        """New document from a builder; raises BuildError for bad parameters."""
        return cls(BuildSource.make(builder, **params))

    @classmethod
    def from_state(cls, state: PipelineState) -> Document:
        """A document at ``state`` (an opened project). Each step can be undone, as if
        it had just been applied. Raises like :meth:`apply` if a step fails."""
        doc = cls(state.source)
        for step in state.steps:
            doc.apply(step)
        return doc

    @classmethod
    def from_data(cls, data: DataCollection, key: str = "untitled") -> Document:
        return cls(MemorySource(key, data))

    # ------------------------------------------------------------------ editing
    def apply(self, step: Step) -> DataCollection:
        """Add a step. Raises StepError (and changes nothing) if it cannot be applied."""
        new_state = self.state.with_step(step)
        data = self.evaluator.evaluate(new_state, self.frame)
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
        self.data = self.evaluator.evaluate(previous, self.frame)
        return label

    def redo(self) -> str | None:
        if not self._redo:
            return None
        nxt, label = self._redo.pop()
        self._undo.append((self.state, label))
        self.state = nxt
        self.data = self.evaluator.evaluate(nxt, self.frame)
        return label

    @property
    def n_frames(self) -> int:
        base = self.evaluator.evaluate(PipelineState(self.state.source))
        return len(base.trajectory) if base.trajectory is not None else 1

    def frame_data(self, frame: int) -> DataCollection:
        """One frame of a trajectory without moving to it: a reference to compare the
        current frame against (M04). The evaluator's cache means a frame asked for
        twice is read once."""
        n = self.n_frames
        return self.evaluator.evaluate(self.state, max(0, min(int(frame), n - 1)))

    def set_frame(self, frame: int) -> DataCollection:
        """Show another frame of a trajectory; every step is applied to it."""
        n = self.n_frames
        frame = max(0, min(int(frame), n - 1))
        self.data = self.evaluator.evaluate(self.state, frame)
        self.frame = frame
        return self.data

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
