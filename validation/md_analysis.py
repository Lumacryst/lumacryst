"""Validation of the vibrational DOS (M11), structure factor (M10), ring statistics
(N10), surface mesh (E16) and grain segmentation (N09).

Each against something known without the code under test:

* VDOS: oscillators of set frequencies; the highest phonon frequency of EMT copper
  from an MD run against the lattice-dynamics value (phonopy, K05); velocities
  from positions against stored velocities.
* S(q): N at the Bragg vectors of fcc and bcc and 0 at the forbidden ones; 1 for
  an ideal gas; the partials' sum rule.
* Spatial correlation: +1/-1 alternation of rock-salt charges.
* Rings: diamond, graphene, cubic ice-like nets with known counts.
* Surface mesh: exact volume of perfect crystals, the two faces of a slab, a
  sphere, a void cut by hand.
* Grains: the grains a Voronoi polycrystal was built with.

Run:  python validation/md_analysis.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, graphene
from ase.io import read

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def vdos_checks() -> bool:
    from lumacryst.analysis.md_run import MDSettings, run_md
    from lumacryst.analysis.vdos import vdos
    from lumacryst.core.data import Structure

    ok = True
    dt = 5.0
    t = np.arange(4000) * dt
    frames = []
    for now in t:  # two pairs moving against each other, so nothing drifts
        x1 = 0.05 * np.sin(2 * np.pi * 3.0e-3 * now)
        x2 = 0.05 * np.sin(2 * np.pi * 11.0e-3 * now)
        frames.append(
            Atoms(
                "Ar2Kr2",
                positions=[[5 + x1, 5, 5], [9 - x1, 5, 5], [5, 12 + x2, 5], [9, 12 - x2, 5]],
                cell=[20, 20, 20],
                pbc=True,
            )
        )
    r = vdos(frames, dt)
    ok &= check(
        "two oscillators: peak of each element",
        "3.00 and 11.00 THz",
        f"{r.peak('Ar'):.2f} and {r.peak('Kr'):.2f} THz",
        abs(r.peak("Ar") - 3.0) < r.resolution and abs(r.peak("Kr") - 11.0) < r.resolution,
    )
    area = float(np.trapezoid(r.spectra["all"], r.frequencies))
    ok &= check("spectrum normalised", "integral 1", f"{area:.6f}", abs(area - 1) < 1e-9)

    tmp = Path(tempfile.mkdtemp())
    cu = Structure.from_ase(bulk("Cu", "fcc", a=3.59, cubic=True).repeat(3))
    s = MDSettings(ensemble="nve", temperature=300.0, timestep=2.0, steps=6000, interval=2)
    run_md(cu, s, tmp / "md.extxyz")
    run = read(tmp / "md.extxyz", ":")[500:]
    stored = vdos(run, 4.0)
    for a in run:  # the same run with the velocities thrown away
        del a.arrays["momenta"]
    from_positions = vdos(run, 4.0)
    from lumacryst.analysis import phonons

    prim = Structure.from_ase(bulk("Cu", "fcc", a=3.59))
    setup = phonons.setup(prim, (4, 4, 4))
    harmonic = phonons.compute(setup, phonons.forces_from_calculator(setup, "emt", prim))
    f, g = harmonic.dos_frequencies, harmonic.dos
    reference = float(np.trapezoid(g * f, f) / np.trapezoid(g, f))
    mean = stored.mean_frequency()
    ok &= check(
        "EMT Cu at 300 K: mean frequency of the MD spectrum",
        f"{reference:.2f} THz (lattice dynamics, K05) ± 4 %",
        f"{mean:.2f} THz",
        abs(mean / reference - 1) < 0.04,
    )
    above = float(
        np.trapezoid(
            stored.spectra["all"][stored.frequencies > 1.25 * f.max()],
            stored.frequencies[stored.frequencies > 1.25 * f.max()],
        )
    )
    ok &= check(
        "... weight above 1.25 × the highest phonon frequency",
        "< 1 %",
        f"{above * 100:.2f} %",
        above < 0.01,
    )
    ok &= check(
        "... source of the velocities",
        "stored in the file",
        stored.source,
        stored.source == "velocities" and from_positions.source == "positions",
    )
    m1, m2 = stored.mean_frequency(), from_positions.mean_frequency()
    ok &= check(
        "mean frequency: stored velocities vs differences of positions",
        "within 3 %",
        f"{m1:.3f} and {m2:.3f} THz",
        abs(m2 / m1 - 1) < 0.03,
    )
    return ok


def sq_checks() -> bool:
    from lumacryst.analysis.structure_factor import s_of_q, spatial_correlation, structure_factor

    ok = True
    for name, atoms, allowed, forbidden in (
        (
            "fcc",
            bulk("Cu", "fcc", a=3.6, cubic=True).repeat(5),
            [(1, 1, 1), (2, 0, 0), (2, 2, 0)],
            [(1, 0, 0), (1, 1, 0), (2, 1, 0)],
        ),
        (
            "bcc",
            bulk("Fe", "bcc", a=2.87, cubic=True).repeat(5),
            [(1, 1, 0), (2, 0, 0), (2, 1, 1)],
            [(1, 0, 0), (1, 1, 1), (2, 1, 0)],
        ),
    ):
        a = atoms.cell[0, 0] / 5
        on = s_of_q(atoms, 2 * np.pi / a * np.array(allowed, float))
        off = s_of_q(atoms, 2 * np.pi / a * np.array(forbidden, float))
        ok &= check(
            f"{name}: S at allowed and forbidden reflections",
            f"N = {len(atoms)} and 0",
            f"{on.min():.3f}…{on.max():.3f} and {off.max():.1e}",
            np.allclose(on, len(atoms)) and off.max() < 1e-18,
        )
    rng = np.random.default_rng(1)
    gas = Atoms("Ar6000", positions=rng.uniform(0, 45, (6000, 3)), cell=[45] * 3, pbc=True)
    s = structure_factor([gas], q_max=6.0)
    mean = float(np.average(s.total, weights=s.counts))
    ok &= check("ideal gas", "S = 1", f"{mean:.4f}", abs(mean - 1) < 0.01)
    salt = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(4)
    s = structure_factor([salt], q_max=8.0)
    n_na = n_cl = len(salt) // 2
    rebuilt = (
        n_na * s.partials[("Cl", "Cl")]
        + n_cl * s.partials[("Na", "Na")]
        + 2 * np.sqrt(n_na * n_cl) * s.partials[("Cl", "Na")]
    ) / len(salt)
    err = float(np.abs(rebuilt - s.total).max())
    ok &= check(
        "NaCl: the partials add up to the total", "exact", f"max error {err:.1e}", err < 1e-9
    )
    charge = np.where(np.array(salt.get_chemical_symbols()) == "Na", 1.0, -1.0)
    c = spatial_correlation(salt, charge, r_max=6.0, bins=120)
    shells = c.correlation[:4]
    ok &= check(
        "NaCl charges: correlation over the first four shells",
        "-1 +1 -1 +1",
        " ".join(f"{v:+.0f}" for v in shells),
        np.allclose(shells, [-1, 1, -1, 1]),
    )
    return ok


def ring_checks() -> bool:
    from lumacryst.analysis.rings import ring_statistics

    ok = True
    diamond = bulk("C", "diamond", a=3.567, cubic=True).repeat(3)
    for method in ("king", "primitive"):
        r = ring_statistics(diamond, max_size=10, method=method)
        through = set(r.through_atom(len(diamond)).tolist())
        ok &= check(
            f"diamond, {method}: rings",
            "only 6-rings, 2 per atom, 12 through each",
            f"{r.counts()}, {r.per_atom().get(6, 0):g} per atom, {sorted(through)}",
            r.counts() == {6: 2 * len(diamond)} and through == {12},
        )
    sheet = graphene(size=(6, 6, 1), vacuum=6.0)
    r = ring_statistics(sheet, max_size=10)
    ok &= check(
        "graphene: hexagons",
        f"{len(sheet) // 2} (one per two atoms)",
        str(r.counts()),
        r.counts() == {6: len(sheet) // 2},
    )
    cubic = bulk("Po", "sc", a=3.0).repeat(4)
    r = ring_statistics(cubic, max_size=6, cutoff=3.1)
    ok &= check(
        "simple cubic: squares",
        f"{3 * len(cubic)} (three per atom)",
        str(r.counts()),
        r.counts() == {4: 3 * len(cubic)},
    )
    king = ring_statistics(cubic, max_size=6, cutoff=3.1, method="king")
    ok &= check(
        "simple cubic, King's rule: also the 6-rings round two squares",
        "4- and 6-rings (not primitive)",
        str(sorted(king.counts())),
        sorted(king.counts()) == [4, 6],
    )
    return ok


def surface_checks() -> bool:
    from lumacryst.analysis.surface_mesh import surface_mesh

    ok = True
    for name, atoms in (
        ("fcc Cu", bulk("Cu", "fcc", a=3.6, cubic=True).repeat(5)),
        ("hcp Mg", bulk("Mg", "hcp").repeat((5, 5, 4))),
        ("rock salt", bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat(3)),
    ):
        m = surface_mesh(atoms)
        ok &= check(
            f"{name}: a perfect crystal is all solid",
            f"{atoms.cell.volume:.3f} Å³, no surface",
            f"{m.solid_volume:.3f} Å³, area {m.area:g}",
            abs(m.solid_volume - atoms.cell.volume) < 1e-6 * atoms.cell.volume
            and m.area == 0
            and not m.voids,
        )
    slab = fcc111("Cu", (4, 4, 6), a=3.6, vacuum=10.0)
    slab.pbc = True
    m = surface_mesh(slab)
    face = float(np.linalg.norm(np.cross(slab.cell[0], slab.cell[1])))
    thick = 5 * 3.6 / np.sqrt(3)
    ok &= check(
        "Cu(111) slab, six layers: area and volume",
        f"{2 * face:.3f} Å², {face * thick:.2f} Å³",
        f"{m.area:.3f} Å², {m.solid_volume:.2f} Å³",
        abs(m.area - 2 * face) < 1e-3 and abs(m.solid_volume - face * thick) < 0.05,
    )
    ok &= check(
        "... atoms on its surface",
        "32 (two layers of 16)",
        str(len(m.surface_atoms)),
        len(m.surface_atoms) == 32,
    )
    cells = 8
    block = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(cells)
    block.pbc = False
    side = (cells - 0.5) * 3.6  # from the first atomic plane to the last
    m = surface_mesh(block)
    ok &= check(
        "free cube with {100} faces: area and volume",
        f"{6 * side**2:.0f} Å², {side**3:.0f} Å³ ± 0.5 %",
        f"{m.area:.0f} Å², {m.solid_volume:.0f} Å³",
        abs(m.area / (6 * side**2) - 1) < 0.005 and abs(m.solid_volume / side**3 - 1) < 0.005,
    )
    host = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(7)
    middle = host.cell.array.sum(axis=0) / 2
    holed = host[np.linalg.norm(host.positions - middle, axis=1) > 6.0]
    removed = len(host) - len(holed)
    m = surface_mesh(holed)
    ok &= check(
        f"void of {removed} atoms cut from the bulk: voids found",
        "1",
        str(len(m.voids)),
        len(m.voids) == 1,
    )
    empty = m.cell_volume * m.empty_fraction
    ok &= check(
        "... the void is nearly all of the empty space",
        "≥ 98 %",
        f"{100 * m.voids[0] / empty:.1f} %",
        m.voids[0] / empty > 0.98,
    )
    per_atom = 3.6**3 / 4
    ok &= check(
        "... void volume against the atoms removed",
        f"≥ {removed * per_atom:.0f} Å³",
        f"{m.voids[0]:.0f} Å³",
        removed * per_atom < m.voids[0] < 2.0 * removed * per_atom,
    )
    return ok


def grain_checks() -> bool:
    from lumacryst.analysis.grains import find_grains, segment
    from lumacryst.analysis.ptm import classify
    from lumacryst.builders.polycrystal import polycrystal

    ok = True
    built = polycrystal(bulk("Cu", "fcc", a=3.615, cubic=True), size=45.0, grains=4, seed=3)
    atoms = built[0] if isinstance(built, tuple) else built
    true = atoms.arrays["grain"]
    r = find_grains(atoms)
    ok &= check(
        "Voronoi polycrystal of 4 grains: grains found", "4", str(len(r.grains)), len(r.grains) == 4
    )
    purity = [np.bincount(true[g.atoms]).max() / g.size for g in r.grains]
    ok &= check(
        "... atoms of each found grain that are from one built grain",
        "≥ 90 %",
        f"{min(purity) * 100:.1f}–{max(purity) * 100:.1f} %",
        min(purity) > 0.90,
    )
    matched = sorted(int(np.bincount(true[g.atoms]).argmax()) for g in r.grains)
    ok &= check(
        "... each built grain found once",
        "0 1 2 3",
        " ".join(map(str, matched)),
        matched == [0, 1, 2, 3],
    )
    single = bulk("Cu", "fcc", a=3.615, cubic=True).repeat(5)
    report = classify(single, kinds=("fcc",))
    one = segment(single, report.orientation, report.codes > 0)
    ok &= check(
        "a single crystal",
        "1 grain, every atom",
        f"{len(one.grains)} grain, {one.grains[0].size} of {len(single)}",
        len(one.grains) == 1 and one.grains[0].size == len(single),
    )
    # a bicrystal with a known misorientation: 30 degrees about z
    from scipy.spatial.transform import Rotation

    q0 = np.tile([0.0, 0.0, 0.0, 1.0], (len(single), 1))
    turned = Rotation.from_euler("z", 30, degrees=True).as_quat()
    half = single.positions[:, 0] > single.cell[0, 0] / 2
    q0[half] = turned
    two = segment(single, q0, np.ones(len(single), bool), min_size=10)
    angle = two.misorientation(0, 1) if len(two.grains) == 2 else float("nan")
    ok &= check(
        "two orientations 30° apart about z",
        "2 grains, 30.00°",
        f"{len(two.grains)} grains, {angle:.2f}°",
        len(two.grains) == 2 and abs(angle - 30.0) < 1e-6,
    )
    q0[half] = Rotation.from_euler("z", 90, degrees=True).as_quat()
    same = segment(single, q0, np.ones(len(single), bool), min_size=10)
    ok &= check(
        "... and 90° apart, which a cubic lattice cannot tell from 0°",
        "1 grain",
        f"{len(same.grains)} grain",
        len(same.grains) == 1,
    )
    return ok


def main() -> int:
    ok = vdos_checks()
    ok &= sq_checks()
    ok &= ring_checks()
    ok &= surface_checks()
    ok &= grain_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<40}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
