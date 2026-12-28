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

A molecule that is already built can go back the other way (:func:`sketch_from_atoms`),
so that drawing can go on from it: its bonds become the sketch's, bond orders are
worked out from the usual valences (RDKit's ``DetermineBondOrders`` where it is
installed), the hydrogens the sketcher would fill in anyway are left out, and the
atoms are laid out flat (RDKit's 2D depiction, or else the molecule's own best plane).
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


# --------------------------------------------------------------------- back to 2D
#: More atoms than this (hydrogens left implicit) make a drawing nobody can read.
MAX_REDRAWN = 200
#: Drawing units between bonded atoms: the sketcher's own bond length (BOND_PX).
DRAWN_BOND = 48.0


@dataclass
class Redrawn:
    """A molecule made back into a sketch, and how the sketcher should take it."""

    sketch: Sketch
    #: Whether "Fill in hydrogens" should be on: off for a molecule that has none.
    hydrogens: bool = True
    note: str = ""


def sketch_from_atoms(atoms: Atoms, pairs=None, offsets=None,
                      use_rdkit: bool | None = None) -> Redrawn:  # fmt: skip
    """Draw a built molecule as a sketch, so that it can be drawn on.

    ``pairs`` and ``offsets`` are its bonds as the app shows them (atom pairs, and the
    periodic image of the second atom, as in :class:`~lumacryst.core.data.Bonds`);
    without them, bonds are found from covalent radii. A molecule that crosses the
    walls of its box is put back together first. A crystal, slab or chain, whose
    bonds run on through the walls without end, is refused: it is not a molecule.
    """
    n = len(atoms)
    if n == 0:
        raise BuildError("there is nothing to draw")
    symbols = list(atoms.get_chemical_symbols())
    pairs, offsets = _bonds_of(atoms, pairs, offsets)
    pos = _unwrapped(atoms, pairs, offsets)
    heavy = sum(1 for e in symbols if e != "H")
    if heavy > MAX_REDRAWN:
        raise BuildError(f"{heavy} atoms besides hydrogen are too many to draw "
                         f"(the sketcher takes up to {MAX_REDRAWN})")  # fmt: skip
    edges = sorted({(int(min(i, j)), int(max(i, j))) for i, j in pairs})
    from lumacryst.builders.molecules import smiles_available

    rdkit = smiles_available() if use_rdkit is None else use_rdkit
    orders, how = None, "worked out from the usual valences"
    if rdkit and "H" in symbols:
        orders = _rdkit_orders(symbols, pos, edges)
        if orders is not None:
            how = "worked out by RDKit"
    if orders is None:
        orders = _valence_orders(symbols, pos, edges)
    full = Sketch([(e, 0.0, 0.0) for e in symbols], [(i, j, o) for (i, j), o in orders.items()])
    keep, kept_h = _implicit_hydrogens_left_out(full)
    fill = "H" in symbols
    index = {old: new for new, old in enumerate(keep)}
    bonds = [(index[i], index[j], o) for i, j, o in full.bonds if i in index and j in index]
    if fill and not _fills_back(full, keep, bonds):
        # an atom short of its usual bonds (a radical, a carbene): filling in would add
        # hydrogens it never had, so every hydrogen is drawn and none filled in
        keep, kept_h, fill = list(range(n)), symbols.count("H"), False
        bonds = list(full.bonds)
    xy = _layout([symbols[k] for k in keep], pos[keep], bonds, rdkit)
    sketch = Sketch([(symbols[k], float(x), float(y)) for k, (x, y) in zip(keep, xy, strict=True)],
                    bonds)  # fmt: skip
    note = f"Redrawn from its {n} atoms; bond orders {how}."
    if "H" not in symbols:
        note += " It has no hydrogens, so Fill in hydrogens is off."
    elif not fill:
        note += (
            " Every hydrogen is drawn and Fill in hydrogens is off: an atom has fewer "
            "bonds than usual, and filling in would add hydrogens it does not have."
        )
    elif kept_h:
        what = "hydrogen atom is" if kept_h == 1 else "hydrogen atoms are"
        note += f" {kept_h} {what} drawn because filling in would not put them back."
    return Redrawn(sketch, hydrogens=fill, note=note)


def _fills_back(full: Sketch, keep: list[int], bonds) -> bool:
    """Whether the drawn atoms, filled in, have exactly the hydrogens the molecule has."""
    symbols = [e for e, _x, _y in full.atoms]
    had = np.zeros(len(symbols), int)
    for i, j, _o in full.bonds:
        if symbols[j] == "H":
            had[i] += 1
        if symbols[i] == "H":
            had[j] += 1
    drawn = Sketch([full.atoms[k] for k in keep], list(bonds))
    filled = drawn.implicit_hydrogens()
    explicit = np.zeros(len(keep), int)
    for i, j, _o in drawn.bonds:
        if drawn.atoms[j][0] == "H":
            explicit[i] += 1
        if drawn.atoms[i][0] == "H":
            explicit[j] += 1
    return all(filled[new] + explicit[new] == had[old] for new, old in enumerate(keep))


def _bonds_of(atoms: Atoms, pairs, offsets) -> tuple[np.ndarray, np.ndarray]:
    if pairs is None:
        from ase.neighborlist import natural_cutoffs

        from lumacryst.core.neighbors import neighbor_list

        i, j, s = neighbor_list("ijS", atoms, natural_cutoffs(atoms, mult=1.2))
        once = (i < j) | ((i == j) & (np.sign(s @ [9, 3, 1]) > 0))
        pairs, offsets = np.c_[i[once], j[once]], s[once]
    pairs = np.asarray(pairs, int).reshape(-1, 2)
    offsets = np.zeros((len(pairs), 3), int) if offsets is None else np.asarray(offsets, int)
    return pairs, offsets.reshape(-1, 3)


def _unwrapped(atoms: Atoms, pairs: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Positions with each molecule whole: every bond joins the atoms' own images."""
    n = len(atoms)
    links: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in range(n)}
    for (i, j), off in zip(pairs, offsets, strict=True):
        links[int(i)].append((int(j), off))
        links[int(j)].append((int(i), -off))
    shift: list[np.ndarray | None] = [None] * n
    for start in range(n):
        if shift[start] is not None:
            continue
        shift[start] = np.zeros(3, int)
        todo = [start]
        while todo:
            a = todo.pop()
            for b, off in links[a]:
                want = shift[a] + off
                if shift[b] is None:
                    shift[b] = want
                    todo.append(b)
                elif not np.array_equal(shift[b], want):
                    raise BuildError("its bonds run on through the cell's walls without end: "
                                     "this is a crystal, slab or chain, and the sketcher draws "
                                     "molecules only")  # fmt: skip
    cell = np.asarray(atoms.cell)
    return atoms.positions + np.array(shift, float) @ cell


def _usual_valence(element: str, used: int) -> int | None:
    for v in VALENCES.get(element, ()):
        if v >= used:
            return v
    return None


def _rdkit_orders(symbols, pos, edges) -> dict[tuple[int, int], int] | None:
    """Bond orders from RDKit, or None where it cannot settle them as plain bonds."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds

        mol = Chem.RWMol()
        for e in symbols:
            a = Chem.Atom(e)
            a.SetNoImplicit(True)
            mol.AddAtom(a)
        for i, j in edges:
            mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
        conf = Chem.Conformer(len(symbols))
        for k, p in enumerate(pos):
            conf.SetAtomPosition(k, [float(x) for x in p])
        mol.AddConformer(conf, assignId=True)
        m = mol.GetMol()
        rdDetermineBonds.DetermineBondOrders(m, charge=0)
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        return None
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        return None  # charges or radicals: a sketch has no way to show them
    orders = {}
    for b in m.GetBonds():
        o = b.GetBondTypeAsDouble()
        if o not in (1.0, 2.0, 3.0):
            return None
        i, j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        orders[(i, j)] = int(o)
    return orders


def _valence_orders(symbols, pos, edges) -> dict[tuple[int, int], int]:
    """Bond orders by filling each atom up to its usual valence, one bond at a time.

    The atom with the fewest ways left to do it goes first (so benzene alternates),
    and among equals the bond that is shortest for its atoms. An atom left short
    lets a neighbour with a higher usual valence take it (the N of a nitro group goes
    to 5, the S of a sulfonyl to 6). Atoms with no usual valence (metals and the like)
    keep single bonds.
    """
    n = len(symbols)
    degree = np.zeros(n, int)
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    free = np.zeros(n, int)
    for k, e in enumerate(symbols):
        v = _usual_valence(e, int(degree[k]))
        free[k] = 0 if v is None else v - degree[k]
    orders = {e: 1 for e in edges}
    radii = np.array([covalent_radii[atomic_numbers[e]] for e in symbols])
    stretch = {(i, j): np.linalg.norm(pos[i] - pos[j]) / (radii[i] + radii[j]) for i, j in edges}
    while True:
        open_ = [(i, j) for (i, j), o in orders.items() if o < 3 and free[i] > 0 and free[j] > 0]
        if not open_:  # someone left short: a neighbour with room for more may take it
            raised = False
            for i, j in orders:
                for short, other in ((i, j), (j, i)):
                    if free[short] > 0 and free[other] == 0 and orders[(i, j)] < 3:
                        now = degree[other] + sum(o - 1 for e, o in orders.items() if other in e)
                        v = _usual_valence(symbols[other], int(now) + 1)
                        if v is not None:
                            free[other] += v - now
                            raised = True
            if not raised:
                return orders
            continue
        ways = np.zeros(n, int)
        for i, j in open_:
            ways[i] += 1
            ways[j] += 1
        i, j = min(open_, key=lambda e: (min(ways[e[0]], ways[e[1]]), stretch[e]))
        orders[(i, j)] += 1
        free[i] -= 1
        free[j] -= 1


def _implicit_hydrogens_left_out(full: Sketch) -> tuple[list[int], int]:
    """The atoms to draw: hydrogens go where filling in would put the same number back."""
    symbols = [e for e, _x, _y in full.atoms]
    used = full.bond_order_sum()
    on: dict[int, list[int]] = {}
    for i, j, _o in full.bonds:
        for h, other in ((i, j), (j, i)):
            if symbols[h] == "H" and symbols[other] != "H" and used[h] == 1:
                on.setdefault(other, []).append(h)
    dropped: set[int] = set()
    for k, hs in on.items():
        left = int(used[k]) - len(hs)
        v = _usual_valence(symbols[k], left)
        if v is not None and v - left == len(hs):
            dropped.update(hs)
    keep = [k for k in range(len(symbols)) if k not in dropped]
    kept_h = sum(1 for k in keep if symbols[k] == "H")
    return keep, kept_h


def _layout(symbols, pos, bonds, rdkit: bool) -> np.ndarray:
    """2D positions in drawing units, y running down as on the canvas."""
    xy = _rdkit_layout(symbols, bonds) if rdkit else None
    if xy is None:  # the molecule's own best plane: its two widest directions
        centred = pos - pos.mean(axis=0)
        if len(pos) > 1:
            _u, _s, vt = np.linalg.svd(centred, full_matrices=False)
            xy = centred @ vt[:2].T if vt.shape[0] >= 2 else np.c_[centred @ vt[0], 0 * pos[:, 0]]
        else:
            xy = np.zeros((1, 2))
    xy = np.asarray(xy, float)
    lengths = [np.linalg.norm(xy[i] - xy[j]) for i, j, _o in bonds]
    lengths = [d for d in lengths if d > 1e-6]
    scale = DRAWN_BOND / float(np.median(lengths)) if lengths else DRAWN_BOND / 1.5
    xy = xy * scale
    xy[:, 1] *= -1
    return xy - xy.mean(axis=0)


def _rdkit_layout(symbols, bonds) -> np.ndarray | None:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDepictor

        mol = Chem.RWMol()
        for e in symbols:
            a = Chem.Atom(e)
            a.SetNoImplicit(True)
            mol.AddAtom(a)
        kinds = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}
        for i, j, o in bonds:
            mol.AddBond(int(i), int(j), kinds[int(o)])
        m = mol.GetMol()
        m.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(m)
        rdDepictor.Compute2DCoords(m)
        conf = m.GetConformer()
        return np.array([[conf.GetAtomPosition(k).x, conf.GetAtomPosition(k).y]
                         for k in range(m.GetNumAtoms())])  # fmt: skip
    except Exception:
        return None
