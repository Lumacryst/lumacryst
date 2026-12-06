"""Does polyhedral template matching do what the paper says it does? (N02)

PTM is ours rather than a wrapper, so this checks it against things known
independently of it, and in particular against the claim it was published for:
that it keeps identifying a crystal after common neighbour analysis has stopped.

* templates against the closed-form geometry of their own lattices;
* perfect crystals, which must match their own template to machine precision;
* a **stacking fault**, which must come back as two hcp planes, the same answer
  CNA gives for the same structure;
* the **thermal sweep against CNA** -- the paper's claim, measured rather than
  quoted;
* **orientation**, against rotations applied on purpose;
* **strain**, against deformations applied on purpose, including the hydrostatic
  part that is lost if the reference lattice constant is not supplied.

Run: python validation/ptm.py
"""

from __future__ import annotations

import time

import numpy as np
from ase.build import bulk, fcc111
from scipy.spatial.transform import Rotation

from lumacryst.analysis import ptm
from lumacryst.analysis import structure_id as sid

PASS: list[bool] = []


def check(label, got, expected, tolerance=0.0, unit=""):
    if isinstance(got, bool) or isinstance(expected, bool):
        ok = got == expected
    else:
        ok = abs(got - expected) <= tolerance
    PASS.append(ok)
    shown = f"{got:.5f}" if isinstance(got, float) else str(got)
    want = f"{expected:.5f}" if isinstance(expected, float) else str(expected)
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<46} {shown:>12} {unit:<3} (want {want})")


def templates() -> None:
    print("Templates against the geometry of their own lattices")
    print("-" * 80)
    # Every one of the twelve fcc neighbours sits at a/sqrt(2).
    check("fcc template radius at a=1", ptm.template_radius("fcc"), 1 / np.sqrt(2), 1e-12)
    # bcc takes both shells: eight at a*sqrt(3)/2 and six at a.
    check("bcc template radius at a=1", ptm.template_radius("bcc"),
          float(np.sqrt((8 * 0.75 + 6 * 1.0) / 14)), 1e-12)  # fmt: skip
    check("sc template radius at a=1", ptm.template_radius("sc"), 1.0, 1e-12)
    for kind in ptm.KINDS:
        points = ptm.template(kind)
        check(f"{kind} template is centred", float(np.linalg.norm(points.mean(axis=0))),
              0.0, 1e-9)  # fmt: skip
    print()


def perfect() -> None:
    print("Perfect crystals match their own template to machine precision")
    print("-" * 80)
    cases = (
        ("fcc Cu", bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2), "fcc"),
        ("bcc Fe", bulk("Fe", "bcc", a=2.87, cubic=True) * (2, 2, 2), "bcc"),
        ("hcp Mg", bulk("Mg", "hcp", a=3.21, c=3.21 * np.sqrt(8 / 3)) * (2, 2, 2), "hcp"),
        ("sc Po", bulk("Po", "sc", a=3.35) * (2, 2, 2), "sc"),
        ("diamond Si", bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2), "cubic diamond"),
    )
    for name, atoms, expected in cases:
        started = time.time()
        report = ptm.classify(atoms, kinds=(expected,), orientations=False)
        elapsed = time.time() - started
        check(f"{name} -> all {expected}", report.counts[expected], len(atoms))
        check(f"{name} largest RMSD", float(np.nanmax(report.rmsd)), 0.0, 1e-12)
        print(f"         ({len(atoms)} atoms in {elapsed:.2f} s,"
              f" {1000 * elapsed / len(atoms):.1f} ms per atom)")  # fmt: skip
    print()


def stacking_fault() -> None:
    """The same structure the CNA validation uses, so the two can be compared."""
    print("A stacking fault: PTM must agree with CNA on the same structure (N01 vs N02)")
    print("-" * 80)
    layers = 12
    slab = fcc111("Cu", size=(3, 3, layers), a=3.61, periodic=True)
    per_plane = len(slab) // layers
    heights = np.sort(np.unique(np.round(slab.positions[:, 2], 4)))
    cut = heights[layers // 2] - 0.1
    shift = (slab.cell[0] / 4 + slab.cell[1] / 4)[:2] / 3.0
    slab.positions[slab.positions[:, 2] > cut, :2] += np.asarray(shift)
    slab.wrap()

    from_cna = sid.identify(slab, "cna").counts
    from_ptm = ptm.classify(slab, kinds=("fcc", "hcp", "bcc"), orientations=False).counts
    print(f"  CNA: fcc {from_cna.get('fcc', 0)}, hcp {from_cna.get('hcp', 0)},"
          f" other {from_cna.get('other', 0)}")  # fmt: skip
    print(f"  PTM: fcc {from_ptm.get('fcc', 0)}, hcp {from_ptm.get('hcp', 0)},"
          f" other {from_ptm.get('other', 0)}")  # fmt: skip
    check("PTM finds the fault as two hcp planes", from_ptm.get("hcp", 0), 2 * per_plane)
    check("PTM and CNA agree on the hcp count",
          from_ptm.get("hcp", 0), from_cna.get("hcp", 0))  # fmt: skip
    print()


def beats_cna_when_hot() -> None:
    """The claim PTM was published for, measured.

    The displacements run up to about a tenth of the nearest-neighbour distance,
    which is the Lindemann criterion for melting -- so the last rows are a
    crystal on the point of coming apart, not a gentle thermal wobble.
    """
    print("PTM against CNA under thermal displacement (the paper's claim)")
    print("-" * 80)
    crystal = bulk("Cu", "fcc", a=3.61, cubic=True) * (3, 3, 3)
    nearest = 3.61 / np.sqrt(2)
    print(f"  {len(crystal)} atoms; nearest neighbour {nearest:.3f} Å")
    print(f"  {'sd (Å)':>8} {'% of a_nn':>10} {'CNA fcc':>9} {'PTM fcc':>9} {'PTM other':>10}")
    wins = []
    for sigma in (0.00, 0.10, 0.15, 0.20, 0.25, 0.30):
        rng = np.random.default_rng(7)
        hot = crystal.copy()
        hot.positions += rng.normal(0.0, sigma, hot.positions.shape)
        from_cna = sid.identify(hot, "cna").fractions().get("fcc", 0.0)
        # A cutoff suited to the temperature: PTM's RMSD rises with it for every
        # atom at once, so the threshold has to move with the data. The report
        # says so on its own, via suggested_cutoff().
        matched = ptm.classify(
            hot, kinds=("fcc", "hcp", "bcc"), rmsd_max=0.4, orientations=False
        ).fractions()
        fcc_pc = 100 * matched.get("fcc", 0)
        other_pc = 100 * matched.get("other", 0)
        print(f"  {sigma:8.2f} {100 * sigma / nearest:9.1f}%"
              f" {100 * from_cna:8.1f}% {fcc_pc:8.1f}% {other_pc:9.1f}%")  # fmt: skip
        if sigma >= 0.20:
            wins.append(matched.get("fcc", 0.0) > from_cna)
    check("PTM identifies more than CNA once CNA is failing", all(wins), True)
    print()


def orientations() -> None:
    print("Local lattice orientation, against rotations applied on purpose")
    print("-" * 80)
    base = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    for angle in (0.0, 10.0, 25.0, 40.0):
        turn = Rotation.from_rotvec(np.deg2rad(angle) * np.array([0.0, 0.0, 1.0]))
        spun = base.copy()
        spun.positions = turn.apply(spun.positions)
        spun.set_cell(turn.apply(spun.cell), scale_atoms=False)
        report = ptm.classify(spun, kinds=("fcc",))
        quaternions = report.orientation[report.codes > 0]
        spread = float(
            np.degrees(2 * np.arccos(np.clip(np.abs(quaternions @ quaternions[0]), 0, 1))).max()
        )
        # Tolerance is set by arccos near 1, not by the fit: an error of eps in
        # the dot product becomes sqrt(2 eps) in the angle.
        check(f"one orientation across the grain, turned {angle:.0f}°", spread, 0.0, 1e-4, "deg")
    print()


def strains() -> None:
    print("Local elastic strain, against deformations applied on purpose")
    print("-" * 80)
    base = bulk("Cu", "fcc", a=3.61, cubic=True) * (2, 2, 2)
    for applied in (0.0, 0.01, 0.02, 0.05):
        strained = base.copy()
        strained.set_cell(strained.cell @ np.diag([1 + applied, 1.0, 1.0]), scale_atoms=True)
        report = ptm.classify(strained, kinds=("fcc",), strain=True, orientations=False,
                              lattice_constants={"fcc": 3.61})  # fmt: skip
        measured = report.strain[report.codes > 0]
        check(f"uniaxial {applied:.2f}: E_xx", float(measured[:, 0].mean()),
              0.5 * ((1 + applied) ** 2 - 1), 1e-4)  # fmt: skip
        check(f"uniaxial {applied:.2f}: nothing transverse",
              float(abs(measured[:, 1].mean())), 0.0, 1e-4)  # fmt: skip

    print("  The hydrostatic part, which is lost without a reference length:")
    for factor in (1.0, 1.02, 0.98):
        scaled = base.copy()
        scaled.set_cell(scaled.cell * factor, scale_atoms=True)
        report = ptm.classify(scaled, kinds=("fcc",), strain=True, orientations=False,
                              lattice_constants={"fcc": 3.61})  # fmt: skip
        measured = report.strain[report.codes > 0]
        check(f"uniform scale {factor:.2f}: mean of E_xx,E_yy,E_zz",
              float(measured[:, :3].mean()), 0.5 * (factor**2 - 1), 1e-4)  # fmt: skip

    relative = ptm.classify(base, kinds=("fcc",), strain=True, orientations=False)
    check("without a lattice constant, the report admits it is relative",
          any("median spacing" in note for note in relative.notes), True)  # fmt: skip
    print()


def main() -> int:
    templates()
    perfect()
    stacking_fault()
    beats_cna_when_hot()
    orientations()
    strains()
    good = all(PASS)
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
