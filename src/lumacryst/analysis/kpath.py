"""Brillouin zones and k-paths (C08, part of I02).

A :class:`KPath` holds a real-space cell, the path through its reciprocal space as
segments of labelled points (fractional reciprocal coordinates), and the convention
it came from:

* ``"calculation"`` - the path of a band-structure run (labels from KPOINTS or
  symmetry), in the calculation's own cell;
* ``"setyawan_curtarolo"`` - Setyawan & Curtarolo, Comput. Mater. Sci. 49, 299 (2010),
  via pymatgen's HighSymmKpath, in the standard primitive cell;
* ``"latimer_munro"`` - Latimer, Munro et al., npj Comput. Mater. 7, 72 (2021),
  which works in whichever cell it is given rather than standardising one first, so
  the path applies to the structure as it stands,
* ``"hinuma"`` - Hinuma et al., Comput. Mater. Sci. 128, 140 (2017), via seekpath,
  in seekpath's standardised primitive cell.

Standard paths only apply to the cell they were derived for: :attr:`KPath.structure`
is that cell, to be written next to a KPOINTS file.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure

CONVENTIONS = {
    "setyawan_curtarolo": "Setyawan–Curtarolo (2010)",
    "hinuma": "Hinuma et al. (2017), seekpath",
    "latimer_munro": "Latimer–Munro (2021), this cell as it is",
}


def pretty_label(label: str) -> str:
    raw = label.strip()
    if raw.upper() in ("G", "GAMMA", "\\GAMMA", "Γ"):
        return "Γ"
    out = raw.replace("\\Sigma", "Σ").replace("SIGMA", "Σ").replace("\\Delta", "Δ")
    out = out.replace("\\Lambda", "Λ").replace("LAMBDA", "Λ").replace("DELTA", "Δ")
    return out.replace("_0", "₀").replace("_1", "₁").replace("_2", "₂").replace("_3", "₃")


def vasp_label(label: str) -> str:
    """Label as written in KPOINTS files (ASCII, VASP/pymatgen style)."""
    out = label.replace("Γ", "\\Gamma").replace("Σ", "\\Sigma").replace("Δ", "\\Delta")
    out = out.replace("Λ", "\\Lambda")
    for sub, digit in (("₀", "0"), ("₁", "1"), ("₂", "2"), ("₃", "3")):
        out = out.replace(sub, f"_{digit}")
    return out


@dataclass(frozen=True, eq=False)
class KPath:
    lattice: np.ndarray  # (3, 3) real-space cell rows the k-points refer to (Å)
    segments: tuple[tuple[tuple[str, np.ndarray], ...], ...]  # [[(label, frac), ...], ...]
    convention: str = "calculation"
    structure: Structure | None = None  # the cell a KPOINTS file of this path is for

    @property
    def reciprocal(self) -> np.ndarray:
        """Reciprocal lattice rows b1, b2, b3 in 1/Å, including the 2π."""
        return 2 * np.pi * np.linalg.inv(np.asarray(self.lattice, float)).T

    def cartesian(self, frac) -> np.ndarray:
        return np.asarray(frac, float) @ self.reciprocal

    @property
    def points(self) -> dict[str, np.ndarray]:
        """Each label once (the first time it appears)."""
        out: dict[str, np.ndarray] = {}
        for seg in self.segments:
            for lab, f in seg:
                out.setdefault(lab, f)
        return out

    @property
    def text(self) -> str:
        """e.g. "Γ–X–W–K–Γ–L–U–W–L–K|U–X"."""
        return "|".join("–".join(lab for lab, _ in seg) for seg in self.segments)

    def matches_cell(self, lattice, tol: float = 1e-3) -> bool:
        return bool(np.allclose(np.asarray(lattice, float), self.lattice, atol=tol))


# --------------------------------------------------------------------------- sources
def kpath_from_bands(structure: Structure, bands) -> KPath:
    """The path of a band-structure calculation, from its labels and breaks."""
    if bands is None or not bands.path or not bands.labels:
        raise ValueError("no labelled band-structure path in this calculation")
    d = bands.distances
    segments: list[list[tuple[str, np.ndarray]]] = []
    current: list[tuple[str, np.ndarray]] = []
    last_k = None
    for k, lab in bands.labels:
        frac = np.asarray(bands.kpoints[k], float)
        if current and last_k is not None and abs(d[k] - d[last_k]) < 1e-9:
            if lab == current[-1][0]:  # the joint point, listed twice
                last_k = k
                continue
            segments.append(current)  # a break such as K|U
            current = []
        current.append((lab, frac))
        last_k = k
    if current:
        segments.append(current)
    segments = [s for s in segments if len(s) >= 2]
    return KPath(structure.cell, tuple(tuple(s) for s in segments), "calculation", None)


def standard_kpath(structure: Structure, convention: str = "setyawan_curtarolo") -> KPath:
    """A standard high-symmetry path, and the primitive cell it is defined for."""
    if not structure.has_cell:
        raise ValueError("a k-path needs a unit cell")
    if convention == "setyawan_curtarolo":
        return _setyawan_curtarolo(structure)
    if convention == "hinuma":
        return _hinuma(structure)
    if convention == "latimer_munro":
        return _latimer_munro(structure)
    raise ValueError(f"unknown k-path convention {convention!r}")


def _setyawan_curtarolo(structure: Structure) -> KPath:
    from pymatgen.symmetry.bandstructure import HighSymmKpath

    from lumacryst.analysis.magnetic_order import moments

    m = moments(structure)
    pmg = structure.to_pymatgen() if m is None else _spin_structure(structure, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = HighSymmKpath(pmg, path_type="setyawan_curtarolo")
    coords = kp.kpath["kpoints"]
    segments = tuple(
        tuple((pretty_label(lab), np.asarray(coords[lab], float)) for lab in seg)
        for seg in kp.kpath["path"]
    )
    prim = Structure.from_pymatgen(kp.prim) if m is None else _from_spin_structure(kp.prim)
    return KPath(np.asarray(kp.prim.lattice.matrix), segments, "setyawan_curtarolo", prim)


def _spin_structure(structure: Structure, m: np.ndarray):
    """pymatgen structure whose species carry the moments, so that symmetry (and the
    standard primitive cell) is that of the magnetic structure."""
    from pymatgen.core import Species
    from pymatgen.core import Structure as PmgStructure

    species = [Species(el, None, spin=round(float(x), 3)) if abs(x) > 1e-8 else el
               for el, x in zip(structure.symbols, m, strict=True)]  # fmt: skip
    frac = structure.positions @ np.linalg.inv(structure.cell)
    return PmgStructure(structure.cell, species, frac)


def _from_spin_structure(pmg) -> Structure:
    from ase import Atoms

    symbols = [site.specie.symbol for site in pmg]
    spins = [float(getattr(site.specie, "spin", None) or 0.0) for site in pmg]
    atoms = Atoms(symbols, scaled_positions=pmg.frac_coords, cell=pmg.lattice.matrix, pbc=True)
    atoms.set_initial_magnetic_moments(spins)
    return Structure.from_ase(atoms)


def _latimer_munro(structure: Structure) -> KPath:
    """Latimer–Munro: the path for this cell, without standardising it first.

    pymatgen gives no primitive cell for this convention, because it does not need one
    — the path is derived in whatever setting the structure is already in. So the
    returned path carries no primitive cell, and the labels are the convention's own
    lower-case letters rather than the usual Greek names.
    """
    from pymatgen.symmetry.bandstructure import HighSymmKpath

    from lumacryst.analysis.magnetic_order import moments

    m = moments(structure)
    pmg = structure.to_pymatgen() if m is None else _spin_structure(structure, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kp = HighSymmKpath(pmg, path_type="latimer_munro")
    coords = kp.kpath["kpoints"]
    segments = tuple(
        tuple((pretty_label(label), np.asarray(coords[label], float)) for label in segment)
        for segment in kp.kpath["path"]
        if len(segment) >= 2
    )
    return KPath(structure.cell, segments, "latimer_munro", None)


def _hinuma(structure: Structure) -> KPath:
    import seekpath
    from ase import Atoms

    from lumacryst.analysis.magnetic_order import moments

    m = moments(structure)
    m = np.zeros(len(structure)) if m is None else m
    keyed: dict = {}
    types = [keyed.setdefault((int(z), round(float(x), 3)), len(keyed) + 1)
             for z, x in zip(structure.numbers, m, strict=True)]  # fmt: skip
    cell = (structure.cell, structure.positions @ np.linalg.inv(structure.cell), types)
    with warnings.catch_warnings():  # spglib's error-handling deprecation notice
        warnings.simplefilter("ignore", DeprecationWarning)
        res = seekpath.get_path(cell, with_time_reversal=True)
    coords = res["point_coords"]
    segments: list[list[tuple[str, np.ndarray]]] = []
    for a, b in res["path"]:
        if segments and segments[-1][-1][0] == pretty_label(a):
            segments[-1].append((pretty_label(b), np.asarray(coords[b], float)))
        else:
            segments.append([(pretty_label(a), np.asarray(coords[a], float)),
                             (pretty_label(b), np.asarray(coords[b], float))])  # fmt: skip
    lattice = np.asarray(res["primitive_lattice"], float)
    back = {v: k for k, v in keyed.items()}
    zs = [back[ty] for ty in res["primitive_types"]]
    atoms = Atoms(numbers=[z for z, _ in zs], scaled_positions=res["primitive_positions"],
                  cell=lattice, pbc=True)  # fmt: skip
    if any(x for _, x in zs):
        atoms.set_initial_magnetic_moments([x for _, x in zs])
    prim = Structure.from_ase(atoms)
    return KPath(lattice, tuple(tuple(s) for s in segments), "hinuma", prim)


# --------------------------------------------------------------------------- zone
def brillouin_zone(reciprocal: np.ndarray) -> list[np.ndarray]:
    """Faces of the first Brillouin zone (Wigner–Seitz cell of the reciprocal
    lattice), each an (n, 3) array of vertices in order, 1/Å."""
    from pymatgen.core import Lattice

    faces = Lattice(np.asarray(reciprocal, float)).get_wigner_seitz_cell()
    return [np.asarray(f, float) for f in faces]


def in_first_zone(point: np.ndarray, reciprocal: np.ndarray, tol: float = 1e-6) -> int:
    """1 inside, 0 on the surface, -1 outside the first Brillouin zone."""
    from itertools import product

    p = np.asarray(point, float)
    r0 = float(np.linalg.norm(p))
    closest = min(
        float(np.linalg.norm(p - np.asarray(n) @ reciprocal))
        for n in product((-2, -1, 0, 1, 2), repeat=3)
        if any(n)
    )
    if r0 < closest - tol:
        return 1
    return 0 if abs(r0 - closest) <= tol else -1


# --------------------------------------------------------------------------- KPOINTS
def write_kpoints(kpath: KPath, path, divisions: int = 40) -> None:
    """Line-mode KPOINTS for the path (``divisions`` points per segment)."""
    from itertools import pairwise

    from pymatgen.io.vasp.inputs import Kpoints

    kpts, labels = [], []
    for seg in kpath.segments:
        for (la, fa), (lb, fb) in pairwise(seg):
            kpts += [fa.tolist(), fb.tolist()]
            labels += [vasp_label(la), vasp_label(lb)]
    # ASCII only: some Fortran readers choke on other bytes, even in the comment.
    ascii_path = "|".join("-".join(vasp_label(lab) for lab, _ in seg) for seg in kpath.segments)
    comment = f"Line-mode path {ascii_path} ({kpath.convention}) from LumaCryst"
    Kpoints(
        comment=comment,
        num_kpts=int(divisions),
        style=Kpoints.supported_modes.Line_mode,
        coord_type="Reciprocal",
        kpts=kpts,
        labels=labels,
    ).write_file(str(path))


# --------------------------------------------------------------------------- hybrid bands
def irreducible_kpoints(structure: Structure, mesh, magmoms=None):
    """Irreducible k-points of a Γ-centred ``mesh`` (spglib, with time reversal):
    (fractional coordinates in (-1/2, 1/2], integer weights summing to the mesh size).

    ``magmoms``: initial moments per atom. Atoms of one element with different moments
    count as different species, so magnetic order lowers the symmetry as in VASP."""
    import spglib

    types = list(structure.numbers)
    if magmoms is not None:
        keyed = {}
        types = [keyed.setdefault((int(z), round(float(m), 3)), len(keyed) + 1)
                 for z, m in zip(structure.numbers, magmoms, strict=True)]  # fmt: skip
    cell = (structure.cell, structure.to_ase().get_scaled_positions(), types)
    mesh = [int(n) for n in mesh]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, cell, is_shift=[0, 0, 0])
    ir, counts = np.unique(mapping, return_counts=True)
    frac = grid[ir] / np.asarray(mesh, float)
    frac = frac - np.round(frac)  # into (-1/2, 1/2]
    frac[np.isclose(frac, -0.5)] = 0.5
    return frac, counts.astype(int)


def path_points(kpath: KPath, divisions: int = 40):
    """The path as explicit points [(fractional, label)], ``divisions`` points per
    segment including both ends (VASP line-mode semantics)."""
    from itertools import pairwise

    out = []
    for seg in kpath.segments:
        for (la, fa), (lb, fb) in pairwise(seg):
            for i in range(divisions):
                t = i / (divisions - 1)
                label = la if i == 0 else (lb if i == divisions - 1 else "")
                out.append(((1 - t) * fa + t * fb, label))
    return out


def write_hybrid_kpoints(path, scf_frac, scf_weights, band_points, comment: str = "") -> None:
    """Explicit KPOINTS: the weighted SCF k-points, then the band path with weight 0
    (VASP's scheme for band structures with hybrid functionals). Each line holds
    k1 k2 k3 weight, then the label for labelled path points (VASP ignores it;
    LumaCryst and pymatgen read it back)."""
    lines = [comment or "Weighted SCF mesh + zero-weight band path (hybrid) from LumaCryst",
             str(len(scf_frac) + len(band_points)), "Reciprocal"]  # fmt: skip
    for k, w in zip(scf_frac, scf_weights, strict=True):
        lines.append(f"{k[0]:14.10f} {k[1]:14.10f} {k[2]:14.10f} {int(w):4d}")
    for k, label in band_points:
        tail = f" {vasp_label(label)}" if label else ""
        lines.append(f"{k[0]:14.10f} {k[1]:14.10f} {k[2]:14.10f}    0{tail}")
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
