"""Nanoparticles (B07): ASE's cluster builders behind one function.

Shapes:

* ``icosahedron`` (Mackay): ``shells`` (2 → 13 atoms, 3 → 55, 4 → 147, …);
* ``decahedron`` (Ino/Marks): atoms per edge ``p`` (along the 5-fold axis) and ``q``
  (perpendicular), Marks re-entrance ``r``;
* ``octahedron``: ``length`` atoms per edge and corner ``cutoff``: 0 gives a regular
  octahedron, (length − 1)/2 a cuboctahedron, values between a truncated octahedron;
* ``wulff``: the Wulff shape of given surface energies for about ``size`` atoms;
* ``sphere``: a sphere of ``radius`` Å cut from the bulk crystal.

The particle is centred in a box with ``vacuum`` Å on every side (periodic, ready for a
plane-wave code). The lattice constant is the element's reference value unless given.
"""

from __future__ import annotations

import numpy as np

from lumacryst.builders.crystals import BuildError, reference_lattice

SHAPES = ("icosahedron", "decahedron", "octahedron", "wulff", "sphere")
SHAPE_LABELS = {
    "icosahedron": "Icosahedron (Mackay)",
    "decahedron": "Decahedron (Ino / Marks)",
    "octahedron": "Octahedron, truncated octahedron, cuboctahedron",
    "wulff": "Wulff shape from surface energies",
    "sphere": "Sphere cut from the bulk crystal",
}
CLOSE_PACKED = ("fcc",)


def _lattice(symbol: str, structure: str | None, a: float | None) -> tuple[str, float]:
    ref_structure, ref_a, _c = reference_lattice(symbol)
    structure = structure or ref_structure
    a = a or ref_a
    if structure is None or a is None:
        raise BuildError(f"no reference crystal for {symbol!r}: give the structure and a")
    return structure, float(a)


def build_nanoparticle(shape: str, symbol: str, a: float | None = None, vacuum: float = 10.0,
                       shells: int = 3, p: int = 3, q: int = 2, r: int = 0, length: int = 5,
                       cutoff: int = 2, size: int = 147,
                       surfaces=((1, 0, 0), (1, 1, 1)), energies=(1.0, 0.85),
                       radius: float = 6.0, structure: str | None = None):  # fmt: skip
    """ASE Atoms of the particle, centred in a periodic box."""
    from ase.cluster import Decahedron, Icosahedron, Octahedron, wulff_construction

    symbol = symbol.strip()
    if shape not in SHAPES:
        raise BuildError(f"unknown shape {shape!r}")
    crystal, a = _lattice(symbol, structure, a)
    try:
        if shape == "icosahedron":
            if shells < 1:
                raise BuildError("an icosahedron needs at least one shell")
            atoms = Icosahedron(symbol, int(shells), latticeconstant=a)
        elif shape == "decahedron":
            if p < 1 or q < 1 or r < 0:
                raise BuildError("p and q must be at least 1, r at least 0")
            atoms = Decahedron(symbol, int(p), int(q), int(r), latticeconstant=a)
        elif shape == "octahedron":
            if crystal not in CLOSE_PACKED:
                raise BuildError(f"octahedra are built from fcc; {symbol} is {crystal}")
            if length < 2 or not 0 <= 2 * cutoff < length:
                raise BuildError("the cutoff must be less than half the edge length")
            atoms = Octahedron(symbol, int(length), int(cutoff), latticeconstant=a)
        elif shape == "wulff":
            if crystal not in ("fcc", "bcc", "sc"):
                raise BuildError(f"Wulff shapes here are fcc, bcc or sc; {symbol} is {crystal}")
            if len(surfaces) != len(energies) or not surfaces:
                raise BuildError("give one surface energy per surface")
            if min(energies) <= 0:
                raise BuildError("surface energies must be positive")
            atoms = wulff_construction(symbol, [tuple(s) for s in surfaces], list(energies),
                                       int(size), crystal, rounding="closest",
                                       latticeconstant=a)  # fmt: skip
        else:
            atoms = _sphere(symbol, crystal, a, float(radius))
    except BuildError:
        raise
    except Exception as e:  # ASE raises various errors for impossible parameters
        raise BuildError(str(e)) from e
    if len(atoms) == 0:
        raise BuildError("no atoms: make the particle larger")
    from ase import Atoms

    atoms = Atoms(atoms)  # a plain Atoms: ASE's Cluster class breaks on slicing and copying
    atoms.center(vacuum=float(vacuum))
    atoms.pbc = True
    return atoms


def _sphere(symbol: str, crystal: str, a: float, radius: float):
    from ase.build import bulk

    if radius <= 0:
        raise BuildError("the radius must be positive")
    unit = bulk(symbol, crystal, a=a, cubic=crystal in ("fcc", "bcc", "sc", "diamond"))
    lengths = unit.cell.lengths()
    reps = [int(np.ceil(2 * radius / x)) + 2 for x in lengths]
    big = unit.repeat(reps)
    centre = big.cell.sum(axis=0) / 2
    # centre on the atom nearest the middle, so the sphere has the crystal's symmetry
    middle = big.positions[np.argmin(np.linalg.norm(big.positions - centre, axis=1))]
    keep = np.linalg.norm(big.positions - middle, axis=1) <= radius + 1e-6
    out = big[keep]
    out.set_cell(np.zeros((3, 3)))
    out.pbc = False
    return out


def describe(params: dict) -> str:
    shape = params.get("shape", "")
    return f"{params.get('symbol', '')} {shape}".strip()
