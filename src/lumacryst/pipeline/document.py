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
    #: Show the first frame as soon as it can be read and find the rest on a thread
    #: (A05). Like ``progress``, it changes when the frames arrive, not what they
    #: are, so it is not part of the source's identity.
    background: bool = field(default=False, compare=False, hash=False, repr=False)

    def load(self) -> DataCollection:
        from lumacryst.io.readers import read_structure

        return read_structure(
            self.path, format=self.format, progress=self.progress,
            background=self.background,
        )  # fmt: skip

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


class _FrozenDict(dict):
    """A dict parameter (e.g. a tube wall's saved sheet) made hashable for the cache."""

    __slots__ = ()

    def __hash__(self):  # type: ignore[override]
        return hash(frozenset(self.items()))


def _freeze(v):
    if isinstance(v, dict):
        return _FrozenDict((k, _freeze(x)) for k, x in v.items())
    return tuple(_freeze(x) for x in v) if isinstance(v, list | tuple) else v


def _thaw(v):
    if isinstance(v, dict):
        return {k: _thaw(x) for k, x in v.items()}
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
        if self.builder == "sketch":
            return f"sketch of {len(p.get('atoms', ()))} atoms"
        if self.builder == "stack":
            names = p.get("layers", ())
            return f"{'/'.join(str(n) for n in names)} stacked {p.get('stacking', 'AB')}"
        if self.builder == "moire":
            return f"{p.get('layer', 'graphene')} twisted {float(p.get('angle', 0)):.2f}°"
        if self.builder == "stepped":
            from lumacryst.builders import stepped

            kind = p.get("kind", "miller")
            if kind == "family":
                hkl = stepped.stepped_miller(p["family"], int(p["n"]))
            elif kind == "kinked":
                hkl = stepped.kinked_miller(int(p["terrace"]), int(p["step"]), int(p["kink"]))
            else:
                hkl = tuple(p.get("hkl", (1, 1, 1)))
            return f"{p.get('symbol', '')}({''.join(str(x) for x in hkl)})"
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


def _stack(**p):
    from lumacryst.builders.interfaces import build_from_params

    return build_from_params(kind="stack", **p)


def _spacegroup(**p):
    from lumacryst.builders.spacegroup import build_from_spacegroup

    return build_from_spacegroup(**p)


def _stepped(**p):
    from lumacryst.builders.stepped import build_from_params

    return build_from_params(**p)


def _sketch(**p):
    from lumacryst.builders.sketch import build_sketch

    return build_sketch(**p)


BUILDERS = {"bulk": _bulk, "surface": _surface, "nanoparticle": _nanoparticle,
            "spacegroup": _spacegroup, "molecule": _molecule, "moire": _moire,
            "lowdim": _lowdim, "stack": _stack, "sketch": _sketch,
            "stepped": _stepped}  # fmt: skip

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
    """A source and the steps on it, in order (O02).

    ``enabled`` says which steps are switched on, one flag per step. A step that is
    off stays in the list with its parameters — turning it back on is how a user
    compares *with* and *without* an edit — but it is skipped when the pipeline runs,
    and the evaluator's cache keys on the steps that actually ran, so toggling one
    costs nothing the second time.

    The flags are written into the step's own JSON (``"enabled": false``) and only
    when a step is off, so a pipeline with everything on reads and writes exactly as
    it did before this field existed: old projects open unchanged.
    """

    source: Source
    steps: tuple[Step, ...] = ()
    enabled: tuple[bool, ...] = ()

    def __post_init__(self):
        flags = tuple(bool(e) for e in self.enabled)
        if len(flags) != len(self.steps):  # a state built without flags: all on
            flags = flags[: len(self.steps)] + (True,) * (len(self.steps) - len(flags))
        object.__setattr__(self, "enabled", flags)

    @property
    def active(self) -> tuple[Step, ...]:
        """The steps that run, in order."""
        return tuple(s for s, on in zip(self.steps, self.enabled, strict=True) if on)

    def with_step(self, step: Step) -> PipelineState:
        return PipelineState(self.source, (*self.steps, step), (*self.enabled, True))

    def with_steps(self, steps, enabled=None) -> PipelineState:
        """The same source with another list of steps (reorder, edit, remove)."""
        steps = tuple(steps)
        return PipelineState(self.source, steps, tuple(enabled) if enabled else None or ())

    def to_dict(self) -> dict[str, Any]:
        steps = []
        for step, on in zip(self.steps, self.enabled, strict=True):
            d = step.to_dict()
            if not on:
                d["enabled"] = False
            steps.append(d)
        return {
            "lumacryst_pipeline": FORMAT_VERSION,
            "source": self.source.to_dict(),
            "steps": steps,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> PipelineState:
        if d.get("lumacryst_pipeline") != FORMAT_VERSION:
            raise ValueError("not a LumaCryst pipeline (or an unsupported version)")
        steps, enabled = [], []
        for entry in d["steps"]:
            entry = dict(entry)
            enabled.append(bool(entry.pop("enabled", True)))
            steps.append(Step.from_dict(entry))
        return PipelineState(source_from_dict(d["source"]), tuple(steps), tuple(enabled))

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
        # Find the longest cached prefix, then apply the remaining steps. Only the
        # steps that are switched on run, and the cache keys on those, so switching
        # one off returns to a result that is usually already cached (O02).
        steps = state.active
        start, data = 0, None
        for k in range(len(steps), -1, -1):
            data = self._get((state.source, frame, steps[:k]))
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
        for k in range(start, len(steps)):
            data = steps[k].apply(data)
            self._put((state.source, frame, steps[: k + 1]), data)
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
    def open(cls, path: str | Path, format: str | None = None, progress=None,
             background: bool = False) -> Document:  # fmt: skip
        """Open a file. ``progress(done, total, what)`` is called while a long file is
        indexed, so a caller on a worker thread can show progress and cancel.

        With ``background`` a trajectory comes back as soon as its first frames can
        be read and the rest are found on a thread, so a window can draw the
        structure at once; :attr:`n_frames` then grows as they arrive.
        """
        return cls(FileSource(str(path), format, progress, background))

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

    def duplicate(self) -> Document:
        """A second document at the same state, with the same history to undo, that
        goes its own way from here (a duplicated tab). Nothing is read or computed
        again: pipeline states never change once made, so the two share the source
        and the evaluator's cache, and an edit to one is a new state the other never
        sees."""
        twin = object.__new__(type(self))
        twin.evaluator = self.evaluator
        twin.state = self.state
        twin.max_history = self.max_history
        twin._undo = list(self._undo)
        twin._redo = list(self._redo)
        twin.frame = self.frame
        twin.data = self.data
        return twin

    @classmethod
    def from_data(cls, data: DataCollection, key: str = "untitled") -> Document:
        return cls(MemorySource(key, data))

    # ------------------------------------------------------------------ the sketcher
    def as_sketch(self):
        """The molecule as a sketch, to go on drawing it (B06).

        A molecule drawn in the sketcher and not changed since comes back exactly as
        it was drawn; anything else is redrawn from its atoms and the bonds shown.
        Raises BuildError for what is not a molecule.
        """
        from lumacryst.builders.sketch import Redrawn, Sketch, sketch_from_atoms

        source = self.state.source
        if isinstance(source, BuildSource) and source.builder == "sketch" and not self.state.active:
            p = dict(source.params)
            return Redrawn(Sketch.from_params(p.get("atoms", ()), p.get("bonds", ())),
                           hydrogens=bool(p.get("hydrogens", True)),
                           note="Your drawing, as you left it.")  # fmt: skip
        structure = self.data.structure
        bonds = self.data.bonds
        pairs = offsets = None
        if bonds is not None and len(bonds):
            covalent = bonds.kind == 0
            pairs, offsets = bonds.pairs[covalent], bonds.offsets[covalent]
        return sketch_from_atoms(structure.to_ase(), pairs, offsets)

    def replace_source(self, source: Source, label: str) -> DataCollection:
        """Start the document again from another source, undoably (B06: a sketch
        drawn on from this molecule). Its steps go, since they were made for the old
        atoms; Undo brings them back with the old source."""
        return self._change(PipelineState(source), label)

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

    def _change(self, state: PipelineState, label: str) -> DataCollection:
        """Swap in another state, keeping it undoable (O02).

        Every pipeline edit goes through here: the data is evaluated *before* the
        history is touched, so a change the pipeline refuses leaves the document
        exactly as it was.
        """
        data = self.evaluator.evaluate(state, self.frame)
        self._undo.append((self.state, label))
        del self._undo[: -self.max_history]
        self._redo.clear()
        self.state, self.data = state, data
        return data

    def remove_step(self, index: int) -> DataCollection:
        """Take a step out of the pipeline (O02)."""
        steps, flags, step = self._without(index)
        return self._change(PipelineState(self.state.source, steps, flags),
                            f"Remove {step.describe()}")  # fmt: skip

    def replace_step(self, index: int, step: Step) -> DataCollection:
        """Change a step's parameters, leaving it where it is (O02)."""
        self._check(index)
        steps = list(self.state.steps)
        was = steps[index]
        steps[index] = step
        return self._change(PipelineState(self.state.source, tuple(steps), self.state.enabled),
                            f"Edit {was.describe()}")  # fmt: skip

    def move_step(self, index: int, to: int) -> DataCollection:
        """Move a step to another position (O02).

        Steps are not commutative — a supercell after a delete is not the same as
        before it — which is the point of being able to reorder them.
        """
        self._check(index)
        steps, flags, step = self._without(index)
        to = max(0, min(int(to), len(steps)))
        steps = (*steps[:to], step, *steps[to:])
        flags = (*flags[:to], self.state.enabled[index], *flags[to:])
        return self._change(PipelineState(self.state.source, steps, flags),
                            f"Move {step.describe()}")  # fmt: skip

    def enable_step(self, index: int, on: bool) -> DataCollection:
        """Switch a step on or off without losing its parameters (O02)."""
        self._check(index)
        flags = list(self.state.enabled)
        flags[index] = bool(on)
        step = self.state.steps[index]
        verb = "Enable" if on else "Disable"
        return self._change(PipelineState(self.state.source, self.state.steps, tuple(flags)),
                            f"{verb} {step.describe()}")  # fmt: skip

    def _check(self, index: int) -> None:
        if not 0 <= int(index) < len(self.state.steps):
            raise IndexError(f"there is no step {index}")

    def _without(self, index: int):
        self._check(index)
        steps = list(self.state.steps)
        flags = list(self.state.enabled)
        step = steps.pop(index)
        flags.pop(index)
        return tuple(steps), tuple(flags), step

    @property
    def history(self) -> list[tuple[str, bool]]:
        """What undo would walk back through (H05): (label, is the current state).

        Oldest first, then the current state, then anything redo would walk forward
        to — the list a history panel shows.
        """
        past = [(label, False) for _, label in self._undo]
        now = [("Now", True)]
        ahead = [(label, False) for _, label in reversed(self._redo)]
        return past + now + ahead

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
    def undo_depth(self) -> int:
        """How many edits can be undone: where in the history the document stands."""
        return len(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1][1] if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1][1] if self._redo else None
