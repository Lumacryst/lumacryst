"""Named snapshots of a structure, and what changed between them (O09).

Undo already remembers every state; what it cannot do is remember *which* state
mattered. A snapshot gives one a name — "before relaxation", "the one in the
paper" — so it can be come back to after fifty more edits, and compared with where
things are now.

A snapshot is the pipeline state, not the atoms. That is the whole trick: a
`PipelineState` is a source plus a tuple of steps, which is small, JSON-serialisable
and already everything needed to rebuild the structure exactly. Storing atoms would
be larger, would drift from the pipeline that made them, and could not be reopened
in a project.

The difference between two is the structure comparison that already exists (C09),
so "what moved" means the same thing here as in the Compare window.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

log = logging.getLogger(__name__)

#: Snapshots kept per document before the oldest unnamed one is dropped.
MAX_SNAPSHOTS = 50


class SnapshotError(ValueError):
    """A snapshot cannot be taken, found or compared."""


@dataclass
class Snapshot:
    """One remembered state of a document."""

    name: str
    state: object  # PipelineState
    taken: str = ""
    note: str = ""

    def describe(self) -> str:
        steps = len(getattr(self.state, "steps", ()) or ())
        when = self.taken.split("T")[0] if self.taken else ""
        return f"{self.name} — {steps} step(s){', ' + when if when else ''}"


@dataclass
class Difference:
    """What changed between two snapshots."""

    added_steps: tuple[str, ...] = ()
    removed_steps: tuple[str, ...] = ()
    atoms_before: int = 0
    atoms_after: int = 0
    largest_displacement: float | None = None
    rms_displacement: float | None = None
    volume_change: float | None = None
    same: bool = False
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        lines = []
        if self.same:
            lines.append("the two are the same structure")
        if self.added_steps:
            lines.append(f"added: {', '.join(self.added_steps)}")
        if self.removed_steps:
            lines.append(f"removed: {', '.join(self.removed_steps)}")
        if self.atoms_before != self.atoms_after:
            lines.append(f"atoms {self.atoms_before} → {self.atoms_after}")
        if self.largest_displacement is not None:
            lines.append(
                f"largest displacement {self.largest_displacement:.3f} Å, "
                f"RMS {self.rms_displacement:.3f} Å"
            )
        if self.volume_change:
            lines.append(f"volume {self.volume_change:+.2f} %")
        lines.extend(self.notes)
        return "\n".join(lines) or "nothing changed"


class Snapshots:
    """The snapshots of one document, in the order they were taken."""

    def __init__(self):
        self._items: list[Snapshot] = []

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(s.name for s in self._items)

    def take(self, name: str, state, note: str = "") -> Snapshot:
        """Remember ``state`` under ``name``, replacing one of the same name."""
        name = str(name).strip()
        if not name:
            raise SnapshotError("a snapshot needs a name")
        self._items = [s for s in self._items if s.name != name]
        snapshot = Snapshot(
            name=name,
            state=state,
            taken=datetime.now(UTC).isoformat(timespec="seconds"),
            note=note,
        )
        self._items.append(snapshot)
        if len(self._items) > MAX_SNAPSHOTS:
            self._items.pop(0)
        return snapshot

    def get(self, name: str) -> Snapshot:
        for snapshot in self._items:
            if snapshot.name == name:
                return snapshot
        raise SnapshotError(
            f"there is no snapshot called {name!r}"
            + (f"; there are {', '.join(self.names)}" if self._items else "")
        )

    def remove(self, name: str) -> None:
        before = len(self._items)
        self._items = [s for s in self._items if s.name != name]
        if len(self._items) == before:
            raise SnapshotError(f"there is no snapshot called {name!r}")


def compare(before, after, evaluator=None) -> Difference:
    """What changed between two pipeline states (O09).

    The steps are compared as a list, and the structures with the same machinery
    the Compare window uses (C09), so "what moved" means one thing in the app.
    """
    import numpy as np

    before_steps = [s.describe() for s in getattr(before, "steps", ()) or ()]
    after_steps = [s.describe() for s in getattr(after, "steps", ()) or ()]
    shared = 0
    for one, other in zip(before_steps, after_steps, strict=False):
        if one != other:
            break
        shared += 1
    difference = Difference(
        added_steps=tuple(after_steps[shared:]),
        removed_steps=tuple(before_steps[shared:]),
    )
    if evaluator is None:
        # The same source and the same steps rebuild the same structure: the pipeline
        # keeps a stochastic step's result inline rather than re-rolling it. So two
        # identical states can be called identical without rebuilding either one;
        # saying "they differ" here would be a false alarm on the common case of
        # comparing a snapshot with the state it was taken from.
        difference.same = (
            not difference.added_steps
            and not difference.removed_steps
            and getattr(before, "source", None) == getattr(after, "source", None)
        )
        if not difference.same:
            difference.notes.append("only the steps were compared: no evaluator was given")
        return difference

    try:
        first = evaluator.evaluate(before).structure
        second = evaluator.evaluate(after).structure
    except Exception as e:
        difference.notes.append(f"one of the two could not be rebuilt: {e}")
        return difference

    difference.atoms_before = len(first)
    difference.atoms_after = len(second)
    if first.has_cell and second.has_cell:
        v0 = abs(float(np.linalg.det(np.asarray(first.cell, float))))
        v1 = abs(float(np.linalg.det(np.asarray(second.cell, float))))
        if v0 > 0:
            difference.volume_change = 100.0 * (v1 - v0) / v0

    if len(first) == len(second) and list(first.symbols) == list(second.symbols):
        delta = np.linalg.norm(
            np.asarray(second.positions, float) - np.asarray(first.positions, float), axis=1
        )
        difference.largest_displacement = float(delta.max()) if len(delta) else 0.0
        difference.rms_displacement = float(np.sqrt((delta**2).mean())) if len(delta) else 0.0
        difference.same = (
            not difference.added_steps
            and not difference.removed_steps
            and difference.largest_displacement < 1e-9
        )
    else:
        difference.notes.append(
            "the two hold different atoms, so they were not paired up; "
            "Analyze → Compare Structures matches them properly"
        )
    return difference
