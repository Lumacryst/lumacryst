"""Validation for the radiation-damage tools (R37-R40, ``analysis.radiation``).

1. **The recoil has the energy and direction asked for.** The kinetic energy of the
   atom, worked out from its velocity and mass with ASE's units, is the recoil
   energy; the velocity lies along the crystal direction; the other atoms keep
   their velocities; added to a thermal velocity it is the vector sum.
2. **The damage energy is Lindhard's, in Robinson's fit.** For iron self-recoils it
   reproduces the pairs of cascade energy and recoil energy tabulated by Stoller
   (the standard table of MD cascade energies in iron: 5, 10, 20, 40 and 100 keV of
   damage energy for recoils of 6.6, 13.7, 28.8, 61.3 and 175.8 keV).
3. **NRT is the standard's piecewise formula**: none below E_d, one up to 2E_d/0.8,
   0.8 T/2E_d above; 100 displacements for 10 keV of damage energy in iron.
4. **arc-dpa has its limits right**: equal to NRT at the onset of multiplication, a
   fraction c of NRT at high energy, never above NRT, and for 10 keV in iron about a
   third of NRT (the surviving fraction MD cascades give).
5. **Frenkel pairs are counted exactly.** Known numbers of vacancies and split
   interstitials are put into a thermally displaced crystal, in an orthogonal cell
   and in a triclinic one, across the periodic boundary; the count is the number put
   in, and the atoms on shared sites are the ones moved.
6. **Clusters are sized by the defects in them**: a divacancy, a lone vacancy and a
   di-interstitial are found as groups of 2, 1 and 2.
7. **The whole chain on a real cascade.** A copper crystal at rest is given a 120 eV
   recoil and run with velocity Verlet and EMT for about 1 ps. Energy is conserved;
   the number of Frenkel pairs rises to a peak and falls back; and what survives is
   no more than the NRT estimate plus one.

Run: python validation/radiation.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk

from lumacryst.analysis import radiation as rad

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def recoil() -> bool:
    ok = True
    atoms = bulk("Fe", cubic=True, a=2.87) * (5, 5, 5)
    out, report = rad.set_recoil(atoms, 7, 2500.0, (1, 3, 5), crystal=True)
    v = out.get_velocities()
    energy = 0.5 * out.get_masses()[7] * float(v[7] @ v[7])
    ok &= check("kinetic energy of the recoil", "2500 eV", f"{energy:.6f} eV",
                abs(energy - 2500.0) < 1e-6)  # fmt: skip
    along = v[7] / np.linalg.norm(v[7])
    want = np.array([1, 3, 5]) / np.sqrt(35.0)
    ours = " ".join(f"{x:.4f}" for x in along)
    ok &= check("direction [1 3 5] in a cubic cell", "(1 3 5)/sqrt(35)", ours,
                np.allclose(along, want, atol=1e-12))  # fmt: skip
    others = np.delete(np.arange(len(out)), 7)
    ok &= check("other atoms untouched", "0", f"{np.abs(v[others]).max():.1e}",
                np.abs(v[others]).max() == 0.0)  # fmt: skip
    speed = np.linalg.norm(v[7]) * units.fs
    ok &= check("reported speed", f"{speed:.6f} Å/fs", f"{report.speed:.6f} Å/fs",
                abs(speed - report.speed) < 1e-12)  # fmt: skip
    ok &= check("suggested first step", "0.02 Å / speed", f"{report.timestep:.5f} fs",
                abs(report.timestep * report.speed - 0.02) < 1e-12)  # fmt: skip
    thermal = atoms.copy()
    rng = np.random.default_rng(3)
    thermal.set_velocities(rng.normal(scale=0.02, size=(len(thermal), 3)))
    kicked, _ = rad.set_recoil(thermal, 7, 2500.0, (0, 0, 1))
    added = kicked.get_velocities()[7] - thermal.get_velocities()[7]
    ok &= check("added to the thermal velocity", "the vector sum",
                f"{added[2] * units.fs:.6f} Å/fs",
                np.allclose(added, [0, 0, report.speed / units.fs], atol=1e-12))  # fmt: skip
    hexagonal = bulk("Ti", "hcp", a=2.95, c=4.68) * (3, 3, 2)
    out, report = rad.set_recoil(hexagonal, 0, 100.0, (1, 0, 0), crystal=True)
    a1 = hexagonal.cell.array[0] / np.linalg.norm(hexagonal.cell.array[0])
    ok &= check("crystal direction in a hexagonal cell", "along a", "along a",
                np.allclose(report.direction, a1, atol=1e-12))  # fmt: skip
    return ok


def partition() -> bool:
    ok = True
    for damage, pka in ((5.0, 6.6), (10.0, 13.7), (20.0, 28.8), (40.0, 61.3), (100.0, 175.8)):
        ours = rad.damage_energy(pka * 1000.0, 26, 55.845) / 1000.0
        ok &= check(f"Fe recoil of {pka} keV: damage energy", f"{damage:g} keV (Stoller)",
                    f"{ours:.2f} keV", abs(ours - damage) / damage < 0.01)  # fmt: skip
    low = rad.damage_energy(100.0, 26, 55.845)
    ok &= check("little electronic loss at 100 eV", "> 85 eV of 100", f"{low:.1f} eV", low > 85.0)
    return ok


def standard() -> bool:
    ok = True
    for damage, want in ((39.0, 0.0), (40.0, 1.0), (99.0, 1.0), (100.0, 1.0), (1000.0, 10.0),
                         (10000.0, 100.0)):  # fmt: skip
        ours = rad.nrt(damage, 40.0)
        ok &= check(f"NRT, E_d 40 eV, T = {damage:g} eV", f"{want:g}", f"{ours:g}",
                    abs(ours - want) < 1e-12)  # fmt: skip
    onset = 2 * 40.0 / 0.8
    b, c = rad.ARC_DPA["Fe"][1:]
    at_onset = rad.arc_dpa(onset * (1 + 1e-12), 40.0, b, c)
    ok &= check("arc-dpa at the onset of multiplication", "NRT = 1", f"{at_onset:.6f}",
                abs(at_onset - 1.0) < 1e-6)  # fmt: skip
    high = rad.arc_efficiency(1e12, 40.0, b, c)
    ok &= check("arc-dpa survival at high energy", f"c = {c}", f"{high:.4f}", abs(high - c) < 1e-3)
    grid = np.logspace(1, 7, 400)
    below = all(rad.arc_dpa(t, 40.0, b, c) <= rad.nrt(t, 40.0) + 1e-12 for t in grid)
    ok &= check("arc-dpa never above NRT", "true", str(below), below)
    report = rad.displacements(13700.0, "Fe")
    ours = f"{report.arc:.1f} / {report.nrt:.1f}"
    ok &= check("10 keV cascade in Fe: arc-dpa / NRT", "about a third (MD)", ours,
                0.25 < report.efficiency < 0.45)  # fmt: skip
    return ok


def _with_defects(atoms, pairs: int, seed: int):
    """Take ``pairs`` atoms off their sites and put each beside another atom, sharing
    that atom's site as a split pair. Returns the atoms and the moved indices."""
    rng = np.random.default_rng(seed)
    out = atoms.copy()
    out.rattle(0.06, seed=seed)
    chosen = rng.choice(len(out), size=2 * pairs, replace=False)
    donors, hosts = chosen[:pairs], chosen[pairs:]
    positions = out.get_positions()
    sites = atoms.get_positions()
    for donor, host in zip(donors, hosts, strict=True):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        positions[host] = sites[host] + 0.5 * axis
        positions[donor] = sites[host] - 0.5 * axis
    out.set_positions(positions)
    out.wrap()
    return out, donors, hosts


def counting() -> bool:
    ok = True
    cells = {
        "orthogonal bcc Fe": bulk("Fe", cubic=True, a=2.87) * (8, 8, 8),
        "triclinic fcc Cu (primitive cell)": bulk("Cu", a=3.61) * (9, 9, 9),
    }
    for name, perfect in cells.items():
        clean = perfect.copy()
        clean.rattle(0.06, seed=11)
        clean.translate(perfect.cell.array.sum(axis=0) * 0.5)  # through the boundary
        clean.wrap()
        shifted = perfect.copy()
        shifted.translate(perfect.cell.array.sum(axis=0) * 0.5)
        found = rad.frame_defects(shifted, clean)
        ok &= check(f"{name}: thermal crystal", "0 pairs",
                    f"{found.n_vacancies} vac, {found.n_interstitials} int",
                    found.n_vacancies == 0 and found.n_interstitials == 0)  # fmt: skip
        for pairs in (1, 7, 25):
            damaged, donors, hosts = _with_defects(perfect, pairs, seed=pairs)
            found = rad.frame_defects(perfect, damaged)
            on_shared = set(np.flatnonzero(np.isin(found.site_of_atom,
                                                   found.interstitial_sites)).tolist())  # fmt: skip
            right = (found.n_vacancies == pairs and found.n_interstitials == pairs
                     and set(found.vacancies.tolist()) == set(donors.tolist())
                     and on_shared == set(donors.tolist()) | set(hosts.tolist()))  # fmt: skip
            ok &= check(f"{name}: {pairs} Frenkel pairs put in", f"{pairs}, at those sites",
                        f"{found.n_vacancies} vac, {found.n_interstitials} int", right)  # fmt: skip
    return ok


def clustering() -> bool:
    perfect = bulk("Fe", cubic=True, a=2.87) * (8, 8, 8)
    sites = perfect.get_positions()

    def at(point):
        return int(np.argmin(np.linalg.norm(sites - np.asarray(point) * 2.87, axis=1)))

    removed = [at((2, 2, 2)), at((2.5, 2.5, 2.5)), at((6, 6, 2))]  # a divacancy and one alone
    hosts = [at((2, 6, 6)), at((2.5, 6.5, 6.5))]  # two neighbouring sites take the atoms
    damaged = perfect.copy()
    positions = damaged.get_positions()
    for moved, host in zip(removed[:2], hosts, strict=True):
        positions[host] = sites[host] + (0.5, 0, 0)
        positions[moved] = sites[host] - (0.5, 0, 0)
    damaged.set_positions(positions)
    del damaged[removed[2]]
    found = rad.frame_defects(perfect, damaged)
    cutoff = rad.suggested_cluster_cutoff(perfect)
    groups = rad.defect_clusters(perfect, found, cutoff)
    ok = check("cluster cutoff of bcc Fe", "between a and a·sqrt(2)", f"{cutoff:.3f} Å",
               2.87 < cutoff < 2.87 * np.sqrt(2))  # fmt: skip
    ok &= check("vacancy clusters", "[2, 1]", str(groups.vacancy_sizes.tolist()),
                groups.vacancy_sizes.tolist() == [2, 1])  # fmt: skip
    ok &= check("interstitial clusters", "[2]", str(groups.interstitial_sizes.tolist()),
                groups.interstitial_sizes.tolist() == [2])  # fmt: skip
    return ok


def cascade() -> bool:
    from ase.calculators.emt import EMT
    from ase.md.verlet import VelocityVerlet

    perfect = bulk("Cu", cubic=True, a=3.61) * (6, 6, 6)
    start, _ = rad.set_recoil(perfect, 400, 120.0, (1, 3, 5), crystal=True)
    start.calc = EMT()
    frames = [start.copy()]
    first = start.get_total_energy()
    # short steps while the recoil is fast, longer ones once the energy is shared
    for step, blocks in ((0.25, 20), (1.0, 100)):
        dynamics = VelocityVerlet(start, timestep=step * units.fs)
        for _ in range(blocks):
            dynamics.run(10)
            frames.append(start.copy())
    drift = abs(start.get_total_energy() - first)
    ok = check("energy conserved through the cascade", "< 1 % of the recoil",
               f"{drift:.3f} eV of 120 eV", drift < 1.2)  # fmt: skip
    series = rad.frenkel_pairs(perfect, frames)
    ok &= check("the cascade displaces atoms", "peak >= 2 pairs", f"peak {series.peak}",
                series.peak >= 2)  # fmt: skip
    ok &= check("the peak comes after the start", "frame > 1", f"frame {series.peak_frame + 1}",
                series.peak_frame > 0 and series.vacancies[0] == 0)  # fmt: skip
    ok &= check("recombination: fewer survive than at the peak", f"< {series.peak}",
                f"{series.surviving}", series.surviving < series.peak)  # fmt: skip
    limit = rad.nrt(120.0, rad.ARC_DPA["Cu"][0])
    ok &= check("survivors against NRT for 120 eV in Cu", f"<= {limit:.1f} + 1",
                f"{series.surviving}", series.surviving <= limit + 1)  # fmt: skip
    same = bool((series.vacancies == series.interstitials).all())
    ok &= check("vacancies = interstitials (atoms conserved)", "equal in every frame",
                "equal" if same else "differ", same)  # fmt: skip
    return ok


def inputs() -> bool:
    """R41: the recoil reaches LAMMPS with its energy, and the border is the thickness
    asked for, in a tilted box as in a cubic one."""
    import tempfile

    from lumacryst.io import cascade_inputs as ci

    atoms = bulk("W", "bcc", 3.165, cubic=True) * (8, 8, 8)
    kicked, _report = rad.set_recoil(atoms, 256, 2000.0, (1, 3, 5), crystal=True,
                                     keep_thermal=False)  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        ci.write(kicked, folder, ci.CascadeSettings(potential="W.eam.fs", pair_style="eam/fs"))
        text = (Path(folder) / ci.DATA_NAME).read_text()
    row = next(line.split() for line in text.split("Velocities")[1].splitlines()
               if line.split()[:1] == ["257"])  # fmt: skip
    v = np.array([float(x) for x in row[1:4]]) * 100.0  # metal units, Å/ps = 100 m/s
    mass = 183.84 * 1.66053906660e-27  # kg (W)
    energy = 0.5 * mass * float(v @ v) / 1.602176634e-19  # eV, in SI from scratch
    ok = check("recoil energy in the LAMMPS data file", "2000 eV", f"{energy:.2f} eV",
               abs(energy - 2000.0) < 0.5)  # fmt: skip
    tilted = bulk("W", "bcc", 3.165) * (12, 12, 12)
    cell = ci._lammps_cell(tilted)
    region, _f = ci.inner_region(cell, 6.0)
    lo = np.array([float(x) for x in region.split()[3:9:2]])
    gaps = []
    for k in range(3):
        n = np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])
        gaps.append(abs(lo @ n) / np.linalg.norm(n))
    worst = max(abs(g - 6.0) for g in gaps)
    ok &= check("border shell in a tilted (primitive bcc) box", "6 Å from every face",
                " ".join(f"{g:.4f}" for g in gaps), worst < 1e-6)  # fmt: skip
    return ok


def main() -> int:
    ok = recoil() & partition() & standard() & counting() & clustering() & cascade()
    ok &= inputs()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<28}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
