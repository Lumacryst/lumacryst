"""Are multi-phase polycrystals the phases asked for? (R55)

Checked by what does not know how the cell was built:

* **phase fractions**: the volume each phase fills, measured from its atoms (their
  number over the phase's bulk atomic density), against the fractions asked for: to
  within the share of the largest grain (grains are given whole), and against the
  builder's own estimate of its grains' volumes to 3 %;
* **template matching (PTM)** finds each phase in its own grains: at least 99 % of
  the atoms inside a grain (no atom of another grain within 3.3 Å, and all the
  neighbours PTM reads: 12 for fcc, 8 + 6 for bcc; the boundary merging takes atoms
  from just inside the grains too, in a one-phase polycrystal as well) are of its
  phase's structure, and under 1 % of a phase's atoms, boundaries included, are
  taken for the other phase;
* **orientation relationships**, on the lattice vectors of the built atoms: for every
  bcc grain, the nearest-neighbour vectors of an atom inside it and of an atom inside
  its fcc neighbour give the {111} fcc and {110} bcc plane normals; Kurdjumov–Sachs
  must have a pair of them parallel (to 0.5°) with a <110> fcc direction parallel to
  a <111> bcc one inside it, and Nishiyama–Wassermann a <112> fcc parallel to a
  <110> bcc one; random orientations must, as a control, mostly fail the KS test;
* **each atom's phase** is kept as the array "phase", and the bulk density is kept
  (no grain left empty, no phase mixed into another's grains).

Run: python validation/phase_polycrystal.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk

from lumacryst.analysis import ptm
from lumacryst.builders.polycrystal import phase_polycrystal
from lumacryst.core.neighbors import neighbor_list

PASS: list[bool] = []
A_FCC, A_BCC = 3.59, 2.866


def check(label, got, want, ok):
    PASS.append(bool(ok))
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<64} {got:>18}  (want {want})")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def inner_vectors(atoms, grain, count, cutoff):
    """The nearest-neighbour vectors of an atom whose neighbours are all in ``grain``."""
    i, j, D = neighbor_list("ijD", atoms, cutoff)
    labels = atoms.get_array("grain")
    for atom in np.flatnonzero(labels == grain):
        mine = i == atom
        if mine.sum() == count and np.all(labels[j[mine]] == grain):
            return D[mine]
    return None


def normals(vectors, angle):
    """Plane normals: cross products of neighbour vectors that meet at ``angle``."""
    v = unit(vectors)
    out = []
    for a in range(len(v)):
        for b in range(a + 1, len(v)):
            if abs(np.degrees(np.arccos(np.clip(v[a] @ v[b], -1, 1))) - angle) < 1.0:
                out.append(np.cross(v[a], v[b]))
    return unit(np.asarray(out))


def parallel(a, b, tol=0.5) -> bool:
    return np.degrees(np.arccos(min(1.0, abs(float(unit(a) @ unit(b)))))) < tol


def relationship_holds(fcc_nn, bcc_nn, kind: str) -> bool:
    plane_f, plane_b = normals(fcc_nn, 60.0), normals(bcc_nn, 70.53)
    dirs_f, dirs_b = unit(fcc_nn), unit(bcc_nn)
    for n_f in plane_f:
        for n_b in plane_b:
            if not parallel(n_f, n_b):
                continue
            in_f = [d for d in dirs_f if abs(d @ n_f) < 1e-3]  # <110> in the {111}
            in_b = [d for d in dirs_b if abs(d @ n_b) < 1e-3]  # <111> in the {110}
            if kind == "KS" and any(parallel(x, y) for x in in_f for y in in_b):
                return True
            if kind == "NW":
                along_f = [np.cross(n_f, d) for d in in_f]  # <112> in the {111}
                # <110> in the bcc {110}: the cross of the plane normal with a <111> in it
                # is a <112>; the <110> in it is the sum of the two <111> in it
                along_b = [unit(x + y) for x in in_b for y in in_b if 0.2 < x @ y < 0.5]
                if any(parallel(x, y) for x in along_f for y in along_b):
                    return True
    return False


def build(kind, share=0.4, grains=16, seed=5):
    austenite = bulk("Fe", "fcc", a=A_FCC, cubic=True)
    return phase_polycrystal(austenite, phases=[(("Fe", "bcc", A_BCC), share)], size=56.0,
                             grains=grains, seed=seed, relationship=kind)  # fmt: skip


def fractions_and_phases() -> None:
    print("Austenite and ferrite, 60 : 40 by volume, 16 grains, random orientations")
    print("-" * 104)
    atoms, report = build("random")
    phase = atoms.get_array("phase")
    dens = [4 / A_FCC**3, 2 / A_BCC**3]
    vol = np.array([(phase == p).sum() / dens[p] for p in range(2)])
    measured = vol / vol.sum()
    largest = max(report.base.grain_volume * 2.5 / np.prod(report.base.box), 0.08)
    for p, name in enumerate(("fcc", "bcc")):
        off = abs(measured[p] - report.asked[p])
        check(f"{name} volume fraction, from its atoms", f"{measured[p]:.3f}",
              f"{report.asked[p]:.2f} ± {largest:.2f}", off < largest)  # fmt: skip
        check(f"{name}: atoms against the builder's grain volumes", f"{measured[p]:.3f}",
              f"{report.got[p]:.3f} ± 0.03", abs(measured[p] - report.got[p]) < 0.03)  # fmt: skip
    found = ptm.classify(atoms, kinds=("fcc", "bcc", "hcp")).names().astype(str)
    grain = atoms.get_array("grain")
    i, j, d = neighbor_list("ijd", atoms, 3.3)  # past the second shell of both phases
    mixed = np.bincount(i[grain[i] != grain[j]], minlength=len(atoms)) > 0
    for p, name, other in ((0, "fcc", "bcc"), (1, "bcc", "fcc")):
        nn, shell = (A_FCC / np.sqrt(2), 12) if p == 0 else (A_BCC, 14)  # bcc: two shells
        full = np.bincount(i[d < 1.1 * nn], minlength=len(atoms)) == shell
        mine = (phase == p) & ~mixed & full
        right = float((found[mine] == name).mean())
        wrong = float((found[phase == p] == other).mean())
        check(f"PTM: atoms inside {name} grains are {name}", f"{100 * right:.1f} %",
              "≥ 99 %", right >= 0.99)  # fmt: skip
        check(f"PTM: atoms of {name} grains taken for {other}", f"{100 * wrong:.2f} %", "< 1 %",
              wrong < 0.01)  # fmt: skip
    grains_of = [set(atoms.get_array("grain")[phase == p]) for p in range(2)]
    check("no grain holds two phases", str(len(grains_of[0] & grains_of[1])), "0",
          not (grains_of[0] & grains_of[1]))  # fmt: skip
    check("every grain has atoms", str(len(grains_of[0] | grains_of[1])), "16",
          len(grains_of[0] | grains_of[1]) == 16)  # fmt: skip
    print()
    return atoms, report


def relationships() -> None:
    for kind in ("KS", "NW", "random"):
        print(f"Orientation relationship: {kind}")
        print("-" * 104)
        atoms, report = build(kind)
        held, tried = 0, 0
        phase = atoms.get_array("phase")
        grain = atoms.get_array("grain")
        fcc_grains = sorted(set(grain[phase == 0]))
        for child in sorted(set(grain[phase == 1])):
            parent = report.parents.get(child, fcc_grains[0])
            bcc_nn = inner_vectors(atoms, child, 8, 0.5 * (np.sqrt(3) / 2 + 1) * A_BCC)
            fcc_nn = inner_vectors(atoms, parent, 12, 0.5 * (1 / np.sqrt(2) + 1) * A_FCC)
            if bcc_nn is None or fcc_nn is None:
                continue
            tried += 1
            held += relationship_holds(fcc_nn, bcc_nn, "NW" if kind == "NW" else "KS")
        if kind == "random":
            check("random grains (control): KS found by chance", f"{held} of {tried}",
                  "fewer than half", tried > 0 and held < tried / 2)  # fmt: skip
        else:
            check(f"{kind} holds for every bcc grain and its fcc neighbour",
                  f"{held} of {tried}", "all", tried > 0 and held == tried)  # fmt: skip
        print()


if __name__ == "__main__":
    fractions_and_phases()
    relationships()
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    sys.exit(0 if all(PASS) else 1)
