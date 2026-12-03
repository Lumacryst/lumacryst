"""Distances, angles and dihedrals (H01).

A measurement is made on 2, 3 or 4 points in the order they were picked:

* 2 points: the distance;
* 3 points: both distances and the angle at the middle point;
* 4 points: the three distances, both angles and the dihedral angle about the
  middle bond (IUPAC sign: positive when, looking from point 2 to point 3, bond 3–4 is
  rotated clockwise from bond 1–2), in (−180°, 180°].

Points are Cartesian positions, so a measurement between the atoms picked in the view
uses the periodic images that were clicked. :func:`chain` gives the positions to use
for atoms named by index: each next atom is taken at the image nearest the previous one
(the minimum-image convention along the chain).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lumacryst.core.data import Structure


@dataclass(frozen=True)
class Measurement:
    atoms: tuple[int, ...]  # structure indices, in pick order
    labels: tuple[str, ...]  # e.g. "Pt3"
    points: np.ndarray  # (n, 3) Cartesian, Å
    distances: tuple[float, ...]  # consecutive, Å
    angles: tuple[float, ...]  # at points 2 (and 3), degrees
    dihedral: float | None  # degrees

    @property
    def kind(self) -> str:
        return {2: "distance", 3: "angle", 4: "dihedral"}[len(self.atoms)]

    @property
    def value(self) -> float:
        """The headline number: the distance, the angle or the dihedral."""
        if self.dihedral is not None:
            return self.dihedral
        return self.angles[0] if self.angles else self.distances[0]

    @property
    def unit(self) -> str:
        return "Å" if self.kind == "distance" else "°"

    @property
    def value_text(self) -> str:
        return f"{self.value:.3f} Å" if self.kind == "distance" else f"{self.value:.2f}°"

    @property
    def name(self) -> str:
        return "–".join(self.labels)

    @property
    def text(self) -> str:
        parts = [f"{self.kind.capitalize()} {self.name}: {self.value_text}"]
        if self.kind != "distance":
            parts.append("distances " + ", ".join(f"{d:.3f}" for d in self.distances) + " Å")
        if self.kind == "dihedral":
            parts.append("angles " + ", ".join(f"{a:.2f}" for a in self.angles) + "°")
        return "; ".join(parts)


def angle(a, b, c) -> float:
    """Angle at ``b`` in degrees."""
    u, v = np.asarray(a, float) - b, np.asarray(c, float) - b
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        raise ValueError("two points coincide: the angle is undefined")
    # atan2 of |u×v| and u·v is accurate near 0° and 180°, unlike arccos
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


def dihedral(a, b, c, d) -> float:
    """Dihedral angle about b–c in degrees, (−180, 180]."""
    b0 = np.asarray(a, float) - b
    b1 = np.asarray(c, float) - b
    b2 = np.asarray(d, float) - c
    n1 = np.linalg.norm(b1)
    if n1 < 1e-12:
        raise ValueError("the middle points coincide: the dihedral is undefined")
    b1 = b1 / n1
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-10 or np.linalg.norm(w) < 1e-10:
        raise ValueError("three points are on a line: the dihedral is undefined")
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    value = float(np.degrees(np.arctan2(y, x)))
    return 180.0 if value <= -180.0 + 1e-12 else value


def measure(points, atoms=(), labels=()) -> Measurement:
    p = np.asarray(points, float).reshape(-1, 3)
    if not 2 <= len(p) <= 4:
        raise ValueError("pick 2, 3 or 4 atoms")
    dist = tuple(float(np.linalg.norm(p[k + 1] - p[k])) for k in range(len(p) - 1))
    if min(dist) < 1e-9:
        raise ValueError("the same point was picked twice in a row")
    angles = tuple(angle(p[k], p[k + 1], p[k + 2]) for k in range(len(p) - 2))
    dih = dihedral(*p) if len(p) == 4 else None
    atoms = tuple(int(a) for a in atoms) or tuple(range(len(p)))
    labels = tuple(labels) or tuple(str(a) for a in atoms)
    return Measurement(atoms, labels, p, dist, angles, dih)


def chain(structure: Structure, indices) -> np.ndarray:
    """Positions of ``indices``, each at the periodic image nearest the previous one."""
    from ase.geometry import find_mic

    idx = [int(i) for i in indices]
    pos = structure.positions[idx].astype(float)
    if not structure.has_cell or not any(structure.pbc):
        return pos
    out = [pos[0]]
    for k in range(1, len(idx)):
        d, _ = find_mic(pos[k] - pos[k - 1], structure.cell, structure.pbc)
        out.append(out[-1] + d)
    return np.array(out)


def label(structure: Structure, index: int) -> str:
    """Element and 1-based number, as VESTA labels atoms (Pt3)."""
    return f"{structure.symbols[index]}{index + 1}"


def measure_atoms(structure: Structure, indices, points=None) -> Measurement:
    """A measurement of atoms by index; ``points`` (the clicked images) if given, else
    the minimum-image chain."""
    pts = chain(structure, indices) if points is None else points
    return measure(pts, indices, [label(structure, i) for i in indices])
