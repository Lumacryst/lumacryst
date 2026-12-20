"""Are fcc planar faults named and measured right? (N02)

Checked against things known without the method:

* **the stacking rule.** Close-packed planes are stacked layer by layer in a chosen
  order; a plane between two planes in the same site is hcp-like, and the run of
  such planes names the fault (one: twin boundary; two: intrinsic; two with one fcc
  plane between: extrinsic; three or more: multi-layer). Every plane of four stackings,
  perfect and with 0.05 Å of noise, must come out as the rule says;
* **areas** against the cross-section of the cell the faults span;
* **a dissociated dislocation** in copper, built as two Shockley partials 30 Å apart:
  the fault between them must be intrinsic, and its width (area over line length)
  close to the partials' separation less their cores;
* **a Σ3 (111) twin** from the grain-boundary builder: two twin boundaries in the
  periodic cell, with twice the cell's cross-section.

Run: python validation/planar_faults.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lumacryst.analysis import planar_faults as pf
from lumacryst.analysis.structure_id import identify
from test_planar_faults import CASES, D, expected, stacking

PASS: list[bool] = []


def check(label, got, want, tolerance=0.0, unit=""):
    ok = got == want if isinstance(want, (bool, str, set)) else abs(got - want) <= tolerance
    PASS.append(ok)
    shown = f"{got:.3f}" if isinstance(got, float) else str(got)
    wanted = f"{want:.3f}" if isinstance(want, float) else str(want)
    print(f"  [{'ok ' if ok else 'FAIL'}] {label:<52} {shown:>10} {unit:<3} (want {wanted})")


def stackings() -> None:
    print("Stackings built layer by layer, against the stacking rule")
    print("-" * 88)
    for noise in (0.0, 0.05):
        for name, seq in CASES.items():
            atoms = stacking(seq, noise=noise)
            codes = identify(atoms, "fcc_faults").codes
            n = len(atoms) // len(seq)
            names = np.asarray(pf.LABELS, dtype=object)[codes]
            right = sum(set(names[k * n:(k + 1) * n]) == {want}
                        for k, want in enumerate(expected(seq)))  # fmt: skip
            check(f"{name}, noise {noise} Å: planes named as the rule says", right, len(seq), 0)
    section = 36 * (np.sqrt(3) / 2) * D**2
    for name, kind, count in (("intrinsic", pf.ISF, 1), ("extrinsic", pf.ESF, 1),
                              ("twins", pf.TWIN, 2)):  # fmt: skip
        area = identify(stacking(CASES[name]), "fcc_faults").extras["areas"][kind]
        check(f"{kind} area / cell cross-section", area / section, float(count), 1e-6)
    print()


def dislocation() -> None:
    import dislocation_lines as dl

    print("A dissociated edge dislocation in copper (partials 30 Å apart)")
    print("-" * 88)
    built = dl.split_dislocation("edge", 30.0, noise=0.03, order=1)
    atoms = built[0] if isinstance(built, tuple) else built
    report = identify(atoms, "fcc_faults")
    faults = {k: report.counts[k] for k in (pf.ISF, pf.ESF, pf.TWIN, pf.MULTI)}
    check("the fault between the partials is intrinsic", max(faults, key=faults.get), pf.ISF)
    check("share of fault atoms that are intrinsic", faults[pf.ISF] / sum(faults.values()),
          1.0, 0.03)  # fmt: skip
    width = report.extras["areas"][pf.ISF] / atoms.cell.lengths()[2]
    check("fault width (Å), 30 Å less the two cores", width, 27.0, 4.0, "Å")
    print()


def twin() -> None:
    from ase.build import bulk

    from lumacryst.builders.boundaries import angles_for, grain_boundary, planes_for
    from lumacryst.core.data import Structure

    print("A Σ3 (111) twin from Build → Grain Boundary")
    print("-" * 88)
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True))
    angle = next(a for a in angles_for(cu, (1, -1, 0), 3)
                 if (1, 1, 1) in [p.plane for p in planes_for((1, -1, 0), a)])  # fmt: skip
    atoms, _ = grain_boundary(cu, (1, -1, 0), angle=angle, plane=(1, 1, 1), expand_times=3)
    report = identify(atoms, "fcc_faults")
    hcp_like = sum(report.counts[k] for k in (pf.HCP, pf.ISF, pf.ESF, pf.TWIN, pf.MULTI))
    check("every hcp-like atom is a twin boundary", report.counts[pf.TWIN], hcp_like, 0)
    section = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))
    check("twin area / cell cross-section (two boundaries)",
          report.extras["areas"][pf.TWIN] / section, 2.0, 0.01)  # fmt: skip
    print()


def main() -> int:
    stackings()
    dislocation()
    twin()
    good = all(PASS)
    print(f"{sum(PASS)}/{len(PASS)} checks passed")
    print("PASS" if good else "FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
