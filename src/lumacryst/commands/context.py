"""What the user is working on, used to enable or disable tools.

``classify`` decides whether a structure is bulk, a slab, a wire, a cluster or a
molecule by looking for vacuum gaps along each periodic lattice direction.
"""

from __future__ import annotations

from dataclasses import dataclass

from lumacryst.analysis.dimensionality import KINDS, VACUUM_GAP, classify, vacuum_gaps
from lumacryst.core.data import DataCollection

__all__ = ["KINDS", "VACUUM_GAP", "Context", "classify", "context_for", "vacuum_gaps"]


@dataclass(frozen=True)
class Context:
    kind: str = "none"
    n_atoms: int = 0
    has_cell: bool = False
    periodic_dims: int = 0
    n_frames: int = 1
    has_volumetric: bool = False
    has_electronic: bool = False
    has_magnetism: bool = False
    n_selected: int = 0
    has_disorder: bool = False  # partly occupied or mixed sites (A02)

    @property
    def has_structure(self) -> bool:
        return self.n_atoms > 0


def context_for(data: DataCollection | None, n_selected: int = 0) -> Context:
    if data is None or data.structure is None:
        return Context()
    s = data.structure
    kind, dims = classify(s)
    md = data.metadata
    return Context(
        kind=kind,
        n_atoms=len(s),
        has_cell=s.has_cell,
        periodic_dims=dims,
        n_frames=int(md.get("n_frames", 1)),
        has_volumetric=data.volumetric is not None,
        has_electronic=data.electronic is not None,
        has_magnetism=data.magnetism is not None,
        n_selected=n_selected,
        has_disorder=bool(md.get("occupancy")),
    )
