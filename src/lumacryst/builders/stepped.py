"""Stepped and kinked surfaces of fcc metals (D22, D23).

A surface cut a few degrees off a close-packed plane is terraces of that plane
separated by steps one atom high. Lang, Joyner and Somorjai (1972) name it by what
it is made of, ``n(terrace) × (step)``: n atom rows of terrace, then a step whose
face is the second plane. For fcc the Miller indices follow from n:

    n(111) × (100)   →  (n+1, n−1, n−1)     (211) is 3(111)×(100)
    n(111) × (111)   →  (n, n, n−2)          (331) is 3(111)×(111), also 2(110)×(111)
    n(100) × (111)   →  (2n−1, 1, 1)         (311), (511)
    n(100) × (110)   →  (n, 1, 0)            (210), (310)
    n(110) × (111)   →  (2n−1, 2n−1, 1)      (331), (551)

A step that does not run along a close-packed row has kinks. Van Hove and Somorjai
(1980) write any fcc surface (h ≥ k ≥ l ≥ 0) as a sum of the three low-index
microfacets,

    (h, k, l) = l·(111) + (h − k)·(100) + (k − l)·(110)

so (643) = 3(111) + 2(100) + 1(110): (111) terraces, (100) steps, (110) kinks. A
surface with all three is chiral: it and its mirror image, (h k l) with the sign of
one index reversed, cannot be turned into each other.

The slab is ASE's general ``surface`` cut of the cubic cell, with the in-plane cell
reduced to its two shortest vectors. What the atoms at the surface are is read back
from their coordination, which is how the result is checked: 9 on a (111) terrace, 8
on a (100) one, 7 at a step edge, 6 at a kink.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

import numpy as np

from lumacryst.builders.crystals import BuildError

FAMILIES = {
    "111x100": ("n(111) × (100): close-packed terraces, square steps (A type)", 2),
    "111x111": ("n(111) × (111): close-packed terraces, close-packed steps (B type)", 3),
    "100x111": ("n(100) × (111): square terraces, close-packed steps", 2),
    "100x110": ("n(100) × (110): square terraces, open steps", 2),
    "110x111": ("n(110) × (111): rows-and-troughs terraces", 2),
}
TERRACE = {
    "111x100": (1, 1, 1),
    "111x111": (1, 1, 1),
    "100x111": (1, 0, 0),
    "100x110": (1, 0, 0),
    "110x111": (1, 1, 0),
}
ROLES = {
    6: "kink",
    7: "step edge or (110) row",
    8: "(100) terrace",
    9: "(111) terrace",
    10: "at the foot of a step",
    11: "at the foot of a step",
}


class SteppedError(BuildError):
    pass


def _reduced(hkl) -> tuple[int, int, int]:
    h, k, m = (int(x) for x in hkl)
    g = gcd(gcd(abs(h), abs(k)), abs(m))
    if g == 0:
        raise SteppedError("the Miller indices cannot all be zero")
    return h // g, k // g, m // g


def stepped_miller(family: str, n: int) -> tuple[int, int, int]:
    """Miller indices of ``n(terrace) × (step)`` (see the module's table)."""
    if family not in FAMILIES:
        raise SteppedError(f"unknown kind of stepped surface {family!r}")
    least = FAMILIES[family][1]
    if n < least:
        raise SteppedError(f"this surface needs at least {least} rows of terrace")
    table = {
        "111x100": (n + 1, n - 1, n - 1),
        "111x111": (n, n, n - 2),
        "100x111": (2 * n - 1, 1, 1),
        "100x110": (n, 1, 0),
        "110x111": (2 * n - 1, 2 * n - 1, 1),
    }
    return _reduced(table[family])


def microfacets(hkl) -> tuple[int, int, int]:
    """(a, b, c) with (hkl) = a(111) + b(100) + c(110), for the indices sorted so that
    h ≥ k ≥ l ≥ 0 (every fcc surface is equivalent to one such)."""
    h, k, m = sorted((abs(int(x)) for x in hkl), reverse=True)
    return m, h - k, k - m


def kinked_miller(terrace: int, step: int, kink: int) -> tuple[int, int, int]:
    """The surface with that many (111), (100) and (110) microfacets."""
    if min(terrace, step, kink) < 0 or terrace + step + kink == 0:
        raise SteppedError("give how many of each microfacet, none negative and not all zero")
    return _reduced((terrace + step + kink, terrace + kink, terrace))


def is_chiral(hkl) -> bool:
    """An fcc surface is chiral when its three indices differ in size and none is zero."""
    h, k, m = sorted(abs(int(x)) for x in hkl)
    return 0 < h < k < m


def miscut(hkl, terrace) -> float:
    """Angle in degrees between the surface and its terrace plane (cubic crystals)."""
    a, b = np.asarray(hkl, float), np.asarray(terrace, float)
    return float(
        np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
    )


def _gauss(atoms):
    """The same slab with its two in-plane vectors as short as they can be."""
    from ase.build import make_supercell

    cell = atoms.cell.array
    a, b = cell[0].copy(), cell[1].copy()
    m = np.eye(3, dtype=int)
    for _ in range(100):
        if a @ a > b @ b:
            a, b = b, a
            m[[0, 1]] = m[[1, 0]]
        shift = int(np.rint(a @ b / (a @ a)))
        if shift == 0:
            break
        b = b - shift * a
        m[1] -= shift * m[0]
    if np.linalg.det(m) < 0:
        m[1] *= -1
    if np.array_equal(m, np.eye(3, dtype=int)):
        return atoms
    out = make_supercell(atoms, m, wrap=True)
    out.pbc = atoms.pbc
    return out


def build_stepped(
    symbol: str = "Pt",
    hkl=(2, 1, 1),
    a: float | None = None,
    thickness: float = 10.0,
    vacuum: float = 10.0,
    repeat=(1, 1),
    mirror: bool = False,
):
    """A slab of an fcc metal with the surface (hkl). ``thickness`` is the least depth
    of metal in Å; ``mirror`` builds the mirror image (the other hand of a chiral
    surface)."""
    from ase.build import bulk, surface
    from ase.data import atomic_numbers, reference_states

    hkl = _reduced(hkl)
    if symbol not in atomic_numbers:
        raise SteppedError(f"{symbol!r} is not an element")
    reference = reference_states[atomic_numbers[symbol]] or {}
    if a is None:
        if reference.get("symmetry") != "fcc":
            raise SteppedError(
                f"{symbol} is not fcc in its usual form: give the lattice "
                "constant of the fcc crystal to cut"
            )
        a = float(reference["a"])
    if not a > 0 or not thickness > 0 or vacuum < 0:
        raise SteppedError("the lattice constant and thickness must be positive")
    if mirror:
        hkl = (-hkl[0], hkl[1], hkl[2])
    # planes of an fcc crystal are a / sqrt(h² + k² + l²) apart, or half that when the
    # indices are not all odd
    norm = float(np.linalg.norm(hkl))
    spacing = a / norm / (1 if all(x % 2 for x in hkl) else 2)
    layers = max(2, int(np.ceil(thickness / spacing)) + 1)
    if layers > 400:
        raise SteppedError(
            "that surface needs more than 400 atomic layers for this "
            "thickness: use smaller indices or a thinner slab"
        )
    # cut the one-atom cell, so the slab has one atom per layer and the smallest
    # surface cell: in its basis the plane (h k l) is (k + l, h + l, h + k)
    h, k, m = hkl
    slab = surface(
        bulk(symbol, "fcc", a=a), _reduced((k + m, h + m, h + k)), layers, vacuum=vacuum / 2 or None
    )
    slab = _gauss(slab)
    slab.pbc = (True, True, vacuum == 0)
    ra, rb = (max(1, int(r)) for r in repeat)
    if (ra, rb) != (1, 1):
        slab = slab * (ra, rb, 1)
    slab.info["miller"] = hkl
    return slab


@dataclass
class SteppedReport:
    hkl: tuple[int, int, int]
    facets: tuple[int, int, int]
    chiral: bool
    counts: dict[int, int]  # coordination → atoms of the top face, per cell
    cell_area: float
    step_spacing: float | None  # Å between steps, along the terrace
    notes: list[str] = field(default_factory=list)

    def summary(self) -> str:
        a, b, c = self.facets
        h, k, m = self.hkl
        lines = [
            f"({h} {k} {m}) = {a}(111) + {b}(100) + {c}(110) microfacets; cell "
            f"{self.cell_area:.2f} Å²."
        ]
        if self.step_spacing:
            lines.append(f"The surface repeats every {self.step_spacing:.2f} Å across its steps.")
        if self.counts:
            lines.append(
                "Top face, per cell: "
                + ", ".join(
                    f"{n} × {ROLES.get(cn, f'{cn}-coordinated')} (CN {cn})"
                    for cn, n in sorted(self.counts.items())
                )
            )
        if self.chiral:
            lines.append(
                "Chiral: this surface and its mirror image are different. The "
                "bottom face of the slab is the other hand."
            )
        return "\n".join(lines + self.notes)


def surface_census(atoms, side: int = 1) -> dict[int, int]:
    """How many atoms of one face have each coordination below the bulk's 12."""
    from lumacryst.core.neighbors import neighbor_list

    first = neighbor_list("d", atoms, 6.0).min()
    i = neighbor_list("i", atoms, 1.2 * first)
    cn = np.bincount(i, minlength=len(atoms))
    normal = np.cross(atoms.cell[0], atoms.cell[1])
    height = atoms.positions @ (normal / np.linalg.norm(normal))
    upper = (height - height.mean()) * side > 0
    values, counts = np.unique(cn[upper & (cn < 12)], return_counts=True)
    return {int(v): int(n) for v, n in zip(values, counts, strict=True)}


def describe(atoms, hkl=None) -> SteppedReport:
    hkl = _reduced(hkl if hkl is not None else atoms.info.get("miller", (1, 1, 1)))
    facets = microfacets(hkl)
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    counts = surface_census(atoms)
    notes = []
    spacing = None
    if counts.get(7) and not counts.get(6) and len(counts) > 1:
        # across the steps the surface repeats once per cell when the cell's short
        # side is the row the steps run along
        shortest = float(min(np.linalg.norm(atoms.cell[0]), np.linalg.norm(atoms.cell[1])))
        spacing = area / shortest
    if counts.get(6):
        notes.append(
            f"{counts[6]} kink atom(s) per cell: the step does not run along a close-packed row."
        )
    return SteppedReport(hkl, facets, is_chiral(hkl), counts, area, spacing, notes)


def build_from_params(**p):
    """For the pipeline's ``stepped`` builder."""
    p = dict(p)
    kind = p.pop("kind", "miller")
    if kind == "family":
        hkl = stepped_miller(p.pop("family"), int(p.pop("n")))
    elif kind == "kinked":
        hkl = kinked_miller(int(p.pop("terrace")), int(p.pop("step")), int(p.pop("kink")))
    else:
        hkl = tuple(p.pop("hkl"))
    for stale in ("family", "n", "terrace", "step", "kink", "hkl"):
        p.pop(stale, None)
    return build_stepped(hkl=hkl, **p)
