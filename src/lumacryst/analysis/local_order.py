"""Local order around each atom (N11, N12, N13).

**Chemical short-range order (N11).** The Warren–Cowley parameter of the pair i–j in
neighbour shell m is

    alpha_ij(m) = 1 − P_m(j | i) / c_j

where P_m(j | i) is the fraction of j among the shell-m neighbours of the i atoms and
c_j the fraction of j in the whole structure (Cowley 1950). Zero is a random alloy,
negative means i and j seek each other (ordering), positive that they avoid each
other (clustering). In B2 the first shell gives alpha_AB = −1; in L1₂ (Cu₃Au) alpha_AuCu =
−1/3. Shells are found from the distances themselves: the gaps in the sorted
neighbour distances separate them, so no cutoff has to be typed for a crystal. In a
finite sample alpha scatters about zero by roughly 1/√(pairs), which is reported so a
small value is not over-read.

**Environment similarity (N12).** Each atom gets a fingerprint of its surroundings
that does not change when the structure is turned, moved or its atoms renumbered: a
smeared histogram of the distances to its neighbours and a smeared histogram of the
angles between them, each neighbour weighted by a cutoff function that goes smoothly
to zero. Two atoms are compared by their
fingerprints' difference against their size, 1 − |a − b|/(|a| + |b|): 1 for
identical surroundings, and lower by a few per cent for each neighbour missing or
moved. It answers "which atoms sit in a place
like this one" without naming the place. It is a description of geometry (and,
optionally, of which elements the neighbours are), not a fitted descriptor such as
SOAP, and it is written from the idea, not from any package.

**Angular order (N13).** The tetrahedral order parameter of the four nearest
neighbours (Chau & Hardwick 1998, in the scaling of Errington & Debenedetti 2001),

    q = 1 − (3/8) Σ_{j<k} (cos θ_jk + 1/3)²

is 1 for a perfect tetrahedron and averages 0 for random directions. The planar
bond-orientational order ψ_n = |⟨exp(i n φ)⟩| over the neighbours in a plane is 1
for a perfect n-fold arrangement (n = 6 a close-packed layer, n = 4 a square one,
n = 3 a honeycomb).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class LocalOrderError(ValueError):
    pass


# ------------------------------------------------------------------ neighbours
def _neighbours(atoms, cutoff: float):
    from lumacryst.core.neighbors import neighbor_list

    return neighbor_list("ijdD", atoms, float(cutoff))


def find_shells(atoms, count: int = 3, reach: float | None = None, gap: float = 0.08):
    """Radii that separate the first ``count`` neighbour shells: [(inner, outer), …].

    Distances are sorted and a new shell starts wherever two successive distances
    differ by more than ``gap`` times the first-shell distance."""
    if len(atoms) < 2:
        raise LocalOrderError("short-range order needs at least two atoms")
    if reach is None:
        volume = atoms.get_volume() if atoms.cell.rank == 3 else None
        spacing = (volume / len(atoms)) ** (1 / 3) if volume else 3.0
        reach = spacing * (1.3 + 0.75 * count)
    _i, _j, d, _v = _neighbours(atoms, reach)
    if len(d) == 0:
        raise LocalOrderError(f"no neighbours within {reach:.2f} Å")
    d = np.sort(d)
    first = d[0]
    breaks = np.nonzero(np.diff(d) > gap * first)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(d) - 1]])
    shells = []
    for k, (a, b) in enumerate(zip(starts, ends, strict=True)):
        if k >= count:
            break
        if b == len(d) - 1 and k < len(starts) - 1:
            break
        lo = 0.0 if k == 0 else 0.5 * (d[a - 1] + d[a])
        hi = 0.5 * (d[b] + d[b + 1]) if b + 1 < len(d) else d[b] + 1e-6
        shells.append((float(lo), float(hi)))
    if len(shells) < count and len(starts) <= count:
        # the last group may be cut by the reach: keep only complete shells
        shells = shells[: max(1, len(starts) - 1)] if len(starts) > 1 else shells
    return shells


# ------------------------------------------------------------------ N11
@dataclass
class ShortRangeOrder:
    elements: tuple[str, ...]
    fractions: np.ndarray  # c_j
    shells: list[tuple[float, float]]
    alpha: np.ndarray  # (shells, elements, elements): alpha_ij, row i is the centre
    neighbours: np.ndarray  # (shells, elements): mean neighbours of an i atom per shell
    noise: np.ndarray  # (shells, elements, elements): scatter expected for a random alloy
    per_atom: np.ndarray  # (shells, atoms): unlike neighbours' fraction minus the random one
    notes: list[str] = field(default_factory=list)

    def value(self, a: str, b: str, shell: int = 1) -> float:
        i, j = self.elements.index(a), self.elements.index(b)
        return float(self.alpha[shell - 1, i, j])

    def summary(self) -> str:
        lines = [
            "Composition: "
            + ", ".join(
                f"{e} {100 * c:.1f} %" for e, c in zip(self.elements, self.fractions, strict=True)
            )
        ]
        for m, (lo, hi) in enumerate(self.shells):
            lines.append(
                f"Shell {m + 1}: {lo:.2f}–{hi:.2f} Å, "
                + ", ".join(
                    f"{e} has {n:.2f}"
                    for e, n in zip(self.elements, self.neighbours[m], strict=True)
                )
                + " neighbours"
            )
            for i, a in enumerate(self.elements):
                for j, b in enumerate(self.elements):
                    if j < i:
                        continue
                    value, spread = self.alpha[m, i, j], self.noise[m, i, j]
                    if not np.isfinite(value):
                        continue
                    if abs(value) < 2 * spread:
                        reading = "random within the scatter"
                    elif (value < 0) == (a != b):
                        reading = (
                            "ordering: unlike neighbours preferred"
                            if a != b
                            else "like neighbours preferred (clustering)"
                        )
                    else:
                        reading = (
                            "clustering: unlike neighbours avoided"
                            if a != b
                            else "like neighbours avoided (ordering)"
                        )
                    lines.append(f"   alpha({a}–{b}) = {value:+.3f} ± {spread:.3f}   {reading}")
        lines += self.notes
        return "\n".join(lines)


def short_range_order(atoms, shells=None, count: int = 3) -> ShortRangeOrder:
    """Warren–Cowley parameters of every pair of elements in each shell. ``shells`` are
    (inner, outer) radii in Å; found from the distances when not given."""
    symbols = np.array(atoms.get_chemical_symbols())
    elements = tuple(sorted(set(symbols), key=lambda s: (-(symbols == s).sum(), s)))
    if len(elements) < 2:
        raise LocalOrderError(
            "short-range order is about how different elements are "
            "arranged: this structure has one element"
        )
    shells = [tuple(map(float, s)) for s in shells] if shells else find_shells(atoms, count)
    if not shells or any(hi <= lo for lo, hi in shells):
        raise LocalOrderError("each shell needs an outer radius beyond its inner one")
    kind = np.array([elements.index(s) for s in symbols])
    n, ne = len(atoms), len(elements)
    fractions = np.bincount(kind, minlength=ne) / n
    i, j, d, _v = _neighbours(atoms, max(hi for _lo, hi in shells))
    alpha = np.full((len(shells), ne, ne), np.nan)
    noise = np.full_like(alpha, np.nan)
    neighbours = np.zeros((len(shells), ne))
    per_atom = np.zeros((len(shells), n))
    notes = []
    for m, (lo, hi) in enumerate(shells):
        inside = (d > lo) & (d <= hi)
        ii, jj = i[inside], j[inside]
        pairs = np.zeros((ne, ne))
        np.add.at(pairs, (kind[ii], kind[jj]), 1.0)
        total = pairs.sum(axis=1)
        counts = np.bincount(kind, minlength=ne)
        neighbours[m] = np.divide(total, counts, out=np.zeros(ne), where=counts > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = pairs / total[:, None]
            alpha[m] = 1.0 - share / fractions[None, :]
            # a random alloy: the share of j among N neighbours scatters binomially
            noise[m] = np.sqrt(fractions * (1 - fractions))[None, :] / (
                np.sqrt(total)[:, None] * fractions[None, :]
            )
        unlike = np.bincount(ii, weights=(kind[ii] != kind[jj]).astype(float), minlength=n)
        degree = np.bincount(ii, minlength=n)
        expected = 1.0 - fractions[kind]
        with np.errstate(invalid="ignore", divide="ignore"):
            per_atom[m] = np.where(degree > 0, unlike / np.maximum(degree, 1) - expected, 0.0)
        if np.any(degree == 0):
            notes.append(
                f"Shell {m + 1}: {int((degree == 0).sum())} atom(s) have no neighbour in it."
            )
    if n < 200:
        notes.append(
            f"Only {n} atoms: the ± is the scatter a random alloy of this size "
            "would show, so read small values with it."
        )
    return ShortRangeOrder(elements, fractions, shells, alpha, neighbours, noise, per_atom, notes)


# ------------------------------------------------------------------ N12
@dataclass(frozen=True)
class FingerprintSettings:
    cutoff: float = 5.0  # Å
    radial_bins: int = 24
    angular_bins: int = 18
    width: float = 0.25  # Å, smearing of the distances
    by_element: bool = False  # tell neighbours of different elements apart


def _cutoff_function(d, cutoff):
    return np.where(d < cutoff, 0.5 * (np.cos(np.pi * d / cutoff) + 1.0), 0.0)


def fingerprints(atoms, settings: FingerprintSettings | None = None) -> np.ndarray:
    """(atoms, features): each atom's surroundings as a vector."""
    s = settings or FingerprintSettings()
    if s.cutoff <= 0 or s.radial_bins < 2 or s.angular_bins < 2 or s.width <= 0:
        raise LocalOrderError("the cutoff and width must be positive, with at least two bins")
    n = len(atoms)
    if n == 0:
        raise LocalOrderError("there are no atoms")
    i, j, d, vec = _neighbours(atoms, s.cutoff)
    weight = _cutoff_function(d, s.cutoff)
    symbols = np.array(atoms.get_chemical_symbols())
    kinds = sorted(set(symbols)) if s.by_element else ["*"]
    kind = np.array([kinds.index(x) for x in symbols]) if s.by_element else np.zeros(n, int)
    centres = np.linspace(0.0, s.cutoff, s.radial_bins)
    radial = np.zeros((n, len(kinds), s.radial_bins))
    smear = np.exp(-0.5 * ((d[:, None] - centres[None, :]) / s.width) ** 2) * weight[:, None]
    np.add.at(radial, (i, kind[j]), smear)
    # angles between pairs of neighbours of the same atom
    order = np.argsort(i, kind="stable")
    i, weight, unit = i[order], weight[order], (vec / d[:, None])[order]
    starts = np.searchsorted(i, np.arange(n))
    ends = np.searchsorted(i, np.arange(n), side="right")
    cos_centres = np.linspace(-1.0, 1.0, s.angular_bins)
    cos_width = 2.0 / (s.angular_bins - 1)
    angular = np.zeros((n, s.angular_bins))
    for a in range(n):
        lo, hi = starts[a], ends[a]
        if hi - lo < 2:
            continue
        u, w = unit[lo:hi], weight[lo:hi]
        cos = np.clip(u @ u.T, -1.0, 1.0)
        upper = np.triu_indices(hi - lo, 1)
        ww = (w[:, None] * w[None, :])[upper]
        angular[a] = (
            np.exp(-0.5 * ((cos[upper][:, None] - cos_centres[None, :]) / cos_width) ** 2)
            * ww[:, None]
        ).sum(axis=0)
    # the two parts are put on one scale (the angular one grows with the square of the
    # number of neighbours), but an atom's vector keeps its own length: a missing
    # neighbour must show, and it would not if every vector were scaled to length 1
    radial = radial.reshape(n, -1)
    for block in (radial, angular):
        scale = np.linalg.norm(block, axis=1).mean()
        if scale > 0:
            block /= scale
    return np.concatenate([radial, angular], axis=1)


def _alike(prints: np.ndarray, target: np.ndarray) -> np.ndarray:
    """1 − |a − b| / (|a| + |b|): 1 for the same vector, 0 for nothing in common."""
    gap = np.linalg.norm(prints - target[None, :], axis=1)
    size = np.linalg.norm(prints, axis=1) + np.linalg.norm(target)
    return 1.0 - np.divide(gap, size, out=np.ones_like(gap), where=size > 0)


@dataclass
class Similarity:
    values: np.ndarray  # per atom, 0…1
    reference: tuple[int, ...]
    settings: FingerprintSettings
    notes: list[str] = field(default_factory=list)

    def alike(self, threshold: float = 0.98) -> np.ndarray:
        return np.nonzero(self.values >= threshold)[0]

    def summary(self) -> str:
        v = self.values
        text = [
            f"Similarity to the surroundings of atom(s) "
            f"{', '.join(str(k + 1) for k in self.reference[:8])}"
            + (" …" if len(self.reference) > 8 else "")
            + f" within {self.settings.cutoff:.1f} Å:",
            f"  {int((v >= 0.98).sum())} of {len(v)} atoms are alike (≥ 0.98); "
            f"lowest {v.min():.3f}, median {np.median(v):.3f}.",
        ]
        return "\n".join(text + self.notes)


def similarity(
    atoms, reference, settings: FingerprintSettings | None = None, prints: np.ndarray | None = None
) -> Similarity:
    """How alike each atom's surroundings are to those of the ``reference`` atoms
    (their mean fingerprint): the cosine between the two vectors."""
    s = settings or FingerprintSettings()
    reference = tuple(int(k) for k in np.atleast_1d(reference))
    if not reference or min(reference) < 0 or max(reference) >= len(atoms):
        raise LocalOrderError("choose the atom(s) whose surroundings to compare with")
    prints = fingerprints(atoms, s) if prints is None else prints
    target = prints[list(reference)].mean(axis=0)
    norm = np.linalg.norm(target)
    notes = []
    if norm == 0:
        raise LocalOrderError(f"the chosen atom has no neighbour within {s.cutoff:.1f} Å")
    values = _alike(prints, target)
    if len(reference) > 1 and float(values[list(reference)].min()) < 0.95:
        notes.append(
            "The chosen atoms are not alike among themselves: the comparison is "
            "with their average surroundings."
        )
    return Similarity(values, reference, s, notes)


# ------------------------------------------------------------------ N13
def tetrahedral_order(atoms, reach: float = 6.0) -> np.ndarray:
    """q of every atom from its four nearest neighbours (NaN with fewer than four)."""
    n = len(atoms)
    i, _j, d, vec = _neighbours(atoms, reach)
    q = np.full(n, np.nan)
    order = np.lexsort((d, i))
    i, d, vec = i[order], d[order], vec[order]
    starts = np.searchsorted(i, np.arange(n))
    ends = np.searchsorted(i, np.arange(n), side="right")
    pairs = np.triu_indices(4, 1)
    for a in range(n):
        if ends[a] - starts[a] < 4:
            continue
        u = vec[starts[a] : starts[a] + 4] / d[starts[a] : starts[a] + 4, None]
        cos = (u @ u.T)[pairs]
        q[a] = 1.0 - 0.375 * float(((cos + 1.0 / 3.0) ** 2).sum())
    return q


def planar_order(
    atoms, fold: int = 6, cutoff: float | None = None, normal=(0, 0, 1), thickness: float = 1.0
) -> np.ndarray:
    """|ψ_n| of every atom over its neighbours in its own layer: those within
    ``cutoff`` whose height along ``normal`` differs by less than ``thickness``."""
    if fold < 2:
        raise LocalOrderError("the order of the symmetry must be 2 or more")
    normal = np.asarray(normal, float)
    if not np.linalg.norm(normal) > 0:
        raise LocalOrderError("the normal cannot be zero")
    normal = normal / np.linalg.norm(normal)
    if cutoff is None:
        _i, _j, d, _v = _neighbours(atoms, 6.0)
        if len(d) == 0:
            raise LocalOrderError("no neighbours within 6 Å")
        cutoff = 1.25 * float(d.min())
    i, _j, _d, vec = _neighbours(atoms, cutoff)
    height = vec @ normal
    keep = np.abs(height) < thickness
    i, vec = i[keep], vec[keep]
    helper = np.array([1.0, 0, 0]) if abs(normal[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    phase = np.exp(1j * fold * np.arctan2(vec @ e2, vec @ e1))
    n = len(atoms)
    total = np.zeros(n, complex)
    np.add.at(total, i, phase)
    degree = np.bincount(i, minlength=n)
    return np.where(degree > 0, np.abs(total) / np.maximum(degree, 1), np.nan)


@dataclass
class AngularOrder:
    kind: str
    values: np.ndarray
    label: str

    def summary(self) -> str:
        v = self.values[np.isfinite(self.values)]
        if len(v) == 0:
            return f"{self.label}: no atom has enough neighbours."
        missing = len(self.values) - len(v)
        text = (
            f"{self.label}: mean {v.mean():.3f}, median {np.median(v):.3f}, "
            f"lowest {v.min():.3f}, highest {v.max():.3f} over {len(v)} atoms."
        )
        if missing:
            text += f" {missing} atom(s) have too few neighbours."
        if self.kind == "tetrahedral":
            text += (
                "\n1 is a perfect tetrahedron (diamond, ice); random directions average "
                f"0. {int((v > 0.85).sum())} atoms are above 0.85."
            )
        else:
            text += (
                f"\n1 is a perfect arrangement of that symmetry. {int((v > 0.85).sum())} "
                "atoms are above 0.85."
            )
        return text


def angular_order(atoms, kind: str = "tetrahedral", **options) -> AngularOrder:
    if kind == "tetrahedral":
        return AngularOrder(kind, tetrahedral_order(atoms, **options), "Tetrahedral order q")
    if kind in ("psi3", "psi4", "psi6"):
        fold = int(kind[-1])
        return AngularOrder(
            kind, planar_order(atoms, fold, **options), f"Planar {fold}-fold order |ψ{fold}|"
        )
    raise LocalOrderError(f"unknown kind {kind!r}")
