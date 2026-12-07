"""Molecules drawn by hand: a 2D sketch made into a 3D structure.

A sketch is atoms (an element and a position on the drawing) and bonds (two atoms
and an order, 1–3). Hydrogens need not be drawn: each heavy atom is filled up to its
usual valence, as a chemist's skeletal drawing means.

With RDKit installed (an optional extra, as for SMILES in B06), the sketch becomes
an RDKit molecule, is checked for impossible valences, embedded in 3D and relaxed
with the MMFF force field, which is a proper starting geometry. Without it, the
drawing itself is used: bond lengths set from covalent radii, hydrogens placed in
the plane in the widest gaps. That is flat, and the report says so.

The sketch is also written as SMILES (:func:`to_smiles`), so it can be pasted into
anything else that reads it.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers, covalent_radii

from lumacryst.builders.crystals import BuildError

#: Usual valences, for filling up with hydrogen; the first that fits is used.
VALENCES: dict[str, tuple[int, ...]] = {
    "H": (1,), "B": (3,), "C": (4,), "N": (3, 5), "O": (2,), "F": (1,), "Si": (4,),
    "P": (3, 5), "S": (2, 4, 6), "Cl": (1,), "Br": (1,), "I": (1,), "Se": (2,),
}  # fmt: skip
#: SMILES writes these without brackets (the organic subset).
ORGANIC = {"B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
BOND_SYMBOL = {1: "", 2: "=", 3: "#"}


@dataclass
class Sketch:
    atoms: list[tuple[str, float, float]] = field(default_factory=list)
    bonds: list[tuple[int, int, int]] = field(default_factory=list)

    @classmethod
    def from_params(cls, atoms=(), bonds=()) -> Sketch:
        return cls([(str(e), float(x), float(y)) for e, x, y in atoms],
                   [(int(i), int(j), int(o)) for i, j, o in bonds])  # fmt: skip

    def check(self) -> None:
        n = len(self.atoms)
        if not n:
            raise BuildError("draw at least one atom")
        for el, _x, _y in self.atoms:
            if el not in atomic_numbers:
                raise BuildError(f"{el!r} is not an element")
        seen = set()
        for i, j, order in self.bonds:
            if not (0 <= i < n and 0 <= j < n) or i == j:
                raise BuildError("a bond joins two different atoms of the sketch")
            if order not in (1, 2, 3):
                raise BuildError("bonds are single, double or triple")
            key = (min(i, j), max(i, j))
            if key in seen:
                raise BuildError("two atoms are joined twice")
            seen.add(key)

    def bond_order_sum(self) -> np.ndarray:
        total = np.zeros(len(self.atoms), int)
        for i, j, order in self.bonds:
            total[i] += order
            total[j] += order
        return total

    def implicit_hydrogens(self) -> np.ndarray:
        """Hydrogens each atom needs to reach its usual valence (0 when unknown)."""
        used = self.bond_order_sum()
        out = np.zeros(len(self.atoms), int)
        for k, (el, _x, _y) in enumerate(self.atoms):
            for v in VALENCES.get(el, ()):
                if v >= used[k]:
                    out[k] = v - used[k]
                    break
        return out

    def problems(self) -> list[str]:
        """Atoms with more bonds than any of their valences allow."""
        used = self.bond_order_sum()
        out = []
        for k, (el, _x, _y) in enumerate(self.atoms):
            allowed = VALENCES.get(el)
            if allowed and used[k] > max(allowed):
                out.append(f"{el}{k + 1} has {used[k]} bonds; {el} takes at most {max(allowed)}")
        return out


# --------------------------------------------------------------------- SMILES
def to_smiles(sketch: Sketch) -> str:
    """SMILES of the sketch (not canonical; hydrogens implicit)."""
    sketch.check()
    n = len(sketch.atoms)
    nbrs: dict[int, list[tuple[int, int]]] = {k: [] for k in range(n)}
    for i, j, order in sketch.bonds:
        nbrs[i].append((j, order))
        nbrs[j].append((i, order))
    hs = sketch.implicit_hydrogens()
    visited = [False] * n
    ring_ids: dict[tuple[int, int], int] = {}
    closures: dict[int, list[tuple[int, int]]] = {k: [] for k in range(n)}
    next_id = [1]

    # first pass: a DFS tree, and the bonds that close rings
    parent = [-1] * n
    order_seen = []

    def dfs(a: int) -> None:
        visited[a] = True
        order_seen.append(a)
        for b, bo in nbrs[a]:
            if b == parent[a]:
                continue
            if visited[b]:
                key = (min(a, b), max(a, b))
                if key not in ring_ids:
                    ring_ids[key] = next_id[0]
                    next_id[0] += 1
                    closures[b].append((ring_ids[key], bo))  # opened at the earlier atom
                    closures[a].append((ring_ids[key], bo))
                continue
            parent[b] = a
            dfs(b)

    parts = []
    for start in range(n):
        if visited[start]:
            continue
        dfs(start)
    visited = [False] * n

    def atom_text(a: int) -> str:
        el = sketch.atoms[a][0]
        allowed = VALENCES.get(el)
        if el in ORGANIC and allowed:
            return el
        h = int(hs[a])
        return f"[{el}{'H' if h else ''}{h if h > 1 else ''}]"

    def write(a: int) -> str:
        visited[a] = True
        text = atom_text(a)
        for rid, bo in closures[a]:
            text += BOND_SYMBOL[bo] + (str(rid) if rid < 10 else f"%{rid}")
        children = [(b, bo) for b, bo in nbrs[a] if parent[b] == a and not visited[b]]
        for k, (b, bo) in enumerate(children):
            branch = BOND_SYMBOL[bo] + write(b)
            text += branch if k == len(children) - 1 else f"({branch})"
        return text

    for start in range(n):
        if not visited[start] and parent[start] == -1:
            parts.append(write(start))
    return ".".join(parts)


# --------------------------------------------------------------------- 3D
def build_sketch(atoms=(), bonds=(), hydrogens: bool = True, vacuum: float = 0.0,
                 use_rdkit: bool | None = None) -> Atoms:  # fmt: skip
    """The sketch as a 3D molecule (an ASE Atoms, centred)."""
    sketch = Sketch.from_params(atoms, bonds)
    sketch.check()
    bad = sketch.problems()
    if bad:
        raise BuildError("; ".join(bad))
    from lumacryst.builders.molecules import smiles_available

    rdkit = smiles_available() if use_rdkit is None else use_rdkit
    out = _with_rdkit(sketch, hydrogens) if rdkit else _flat(sketch, hydrogens)
    out.positions -= out.positions.mean(axis=0)
    if vacuum > 0:
        out.center(vacuum=float(vacuum))
        out.pbc = True
    return out


def _with_rdkit(sketch: Sketch, hydrogens: bool) -> Atoms:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.RWMol()
    for el, _x, _y in sketch.atoms:
        a = Chem.Atom(el)
        if el not in VALENCES:
            a.SetNoImplicit(True)
        mol.AddAtom(a)
    kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
    for i, j, order in sketch.bonds:
        mol.AddBond(int(i), int(j), kinds[int(order)])
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        raise BuildError(f"RDKit cannot make sense of this sketch: {e}") from e
    m = Chem.AddHs(mol) if hydrogens else mol.GetMol()
    if AllChem.EmbedMolecule(m, randomSeed=0xF00D) != 0:
        raise BuildError("RDKit could not find 3D coordinates for this sketch")
    with contextlib.suppress(Exception):  # a force field is a nicety, not a requirement
        AllChem.MMFFOptimizeMolecule(m)
    conf = m.GetConformer()
    symbols = [a.GetSymbol() for a in m.GetAtoms()]
    pos = np.array([list(conf.GetAtomPosition(k)) for k in range(m.GetNumAtoms())])
    out = Atoms(symbols=symbols, positions=pos)
    out.info["geometry"] = "RDKit ETKDG + MMFF"
    return out


def _flat(sketch: Sketch, hydrogens: bool) -> Atoms:
    """The drawing itself, scaled to covalent bond lengths, with in-plane hydrogens."""
    xy = np.array([[x, y] for _e, x, y in sketch.atoms], float)
    xy[:, 1] *= -1  # the drawing's y runs down
    symbols = [e for e, _x, _y in sketch.atoms]
    radii = np.array([covalent_radii[atomic_numbers[e]] for e in symbols])
    if sketch.bonds:
        lengths = [np.linalg.norm(xy[i] - xy[j]) for i, j, _o in sketch.bonds]
        target = [radii[i] + radii[j] for i, j, _o in sketch.bonds]
        scale = float(np.median(np.array(target) / np.maximum(lengths, 1e-9)))
    else:
        scale = 1.5 / max(np.ptp(xy, axis=0).max(), 1e-9) if len(xy) > 1 else 1.0
    pos = np.c_[xy * scale, np.zeros(len(xy))]
    out = Atoms(symbols=symbols, positions=pos)
    if hydrogens:
        need = sketch.implicit_hydrogens()
        nbrs: dict[int, list[int]] = {k: [] for k in range(len(symbols))}
        for i, j, _o in sketch.bonds:
            nbrs[i].append(j)
            nbrs[j].append(i)
        h_r = covalent_radii[1]
        for k, count in enumerate(need):
            if count <= 0:
                continue
            angles = sorted(
                float(np.arctan2(pos[j, 1] - pos[k, 1], pos[j, 0] - pos[k, 0])) for j in nbrs[k]
            )
            for direction in _gaps(angles, int(count)):
                d = np.array([np.cos(direction), np.sin(direction), 0.0])
                out.append("H")
                out.positions[-1] = pos[k] + d * (radii[k] + h_r)
    out.info["geometry"] = "flat (install RDKit for a 3D geometry)"
    return out


def _gaps(angles: list[float], count: int) -> list[float]:
    """``count`` directions spread through the widest gaps between ``angles``."""
    if not angles:
        return [2 * np.pi * k / count for k in range(count)]
    out: list[float] = []
    taken = list(angles)
    for _ in range(count):
        taken.sort()
        gaps = [(taken[(i + 1) % len(taken)] - taken[i]) % (2 * np.pi) or 2 * np.pi
                for i in range(len(taken))]  # fmt: skip
        k = int(np.argmax(gaps))
        mid = taken[k] + gaps[k] / 2
        out.append(mid)
        taken.append(mid)
    return out
