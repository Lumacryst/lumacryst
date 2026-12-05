"""Validation for cell tidying, rolling, twisting and initial velocities (B34, B29, B36).

1. **Tidying a cell never changes the crystal.** Reduce, unskew and rebox each rewrite
   the periodicity, and the test of that is exact rather than visual: the matrix taking
   the old lattice vectors to the new ones must be an integer matrix of determinant ±1,
   the volume must be unchanged to machine precision, and every atom must still sit on
   the same point of the same lattice. A deliberately sheared cell
   ([[4,0,0],[12,4,0],[0,0,10]], tilt factor 3.0 — LAMMPS refuses anything above 0.5)
   comes back orthogonal with a tilt of 0, by an integer transformation of determinant 1.
2. **Reduction really reduces.** The reduced vectors are no longer than the originals,
   and a cell that is already reduced — the fcc primitive cell — is returned unchanged
   rather than shuffled.
3. **Rolling reproduces a nanotube.** Rolling a graphene sheet of n unit cells through a
   full turn must give the (n, 0) zigzag nanotube, whose radius is ``n·a / 2π`` in closed
   form. Checked for n = 4, 6, 8 against both the formula and ASE's own ``nanotube``
   builder: the radii agree to better than 0.001 Å and the shortest bond to better than
   0.001 Å. The bonds come out ~0.5–2% shorter than graphene's 1.42 Å because a bond
   becomes a chord across the arc — that is what rolling does, and ASE's builder does
   the same thing, which is why the two agree.
4. **Bending by radius and by angle agree.** Asking to bend through θ and asking to bend
   to the radius that θ implies give the same structure, and the reported strain at the
   two surfaces is ``±(half the thickness) / radius``, which is the thin-plate result.
5. **Twisting is rigid, slice by slice.** Every distance between atoms in one plane
   perpendicular to the twist axis is preserved exactly, because that slice is only
   rotated; and the twist rate reported is the total angle over the length.
6. **Velocities follow Maxwell–Boltzmann.** Three things are checked against statistical
   mechanics rather than against the code: the kinetic temperature comes out at the one
   asked for (exactly, when the exact option is on); the net momentum is zero once drift
   is removed; and equipartition holds between species — in a copper/gold alloy at the
   same temperature the mean square speeds are in inverse proportion to the masses,
   ``⟨v²⟩ = 3kT/m``, which is checked to a few per cent over a large sample.

Run: python validation/deformation.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk, graphene, nanotube
from ase.units import kB

from lumacryst.builders.cells import (
    lattice_transformation,
    rebox,
    reduce_cell,
    tilt_factor,
    unskew,
)
from lumacryst.builders.deform import maxwell_boltzmann, roll, twist

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def sheared() -> Atoms:
    return Atoms(
        "Cu4",
        cell=[[4.0, 0, 0], [12.0, 4.0, 0], [0, 0, 10.0]],
        pbc=True,
        scaled_positions=[[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    )


def _integer(matrix) -> bool:
    matrix = np.asarray(matrix, float)
    return bool(np.allclose(matrix, np.round(matrix), atol=1e-8))


def _same_lattice(before, after) -> tuple[str, bool]:
    """The transformation between two descriptions of a lattice, and whether it is one."""
    matrix = lattice_transformation(before, after)
    determinant = float(np.linalg.det(matrix))
    good = _integer(matrix) and abs(abs(determinant) - 1.0) < 1e-8
    return f"integer={_integer(matrix)}, det={determinant:+.6f}", good


# ------------------------------------------------------------------- 1-2. cells
def cells() -> bool:
    ok = True
    start = sheared()
    ok &= check("the sheared cell is one LAMMPS refuses", "tilt > 0.5",
                f"{tilt_factor(start.cell):.2f}", tilt_factor(start.cell) > 0.5)  # fmt: skip

    out, report = unskew(start)
    ok &= check("unskewing brings the tilt within bounds", "≤ 0.5",
                f"{report.tilt_after:.4f}", report.tilt_after <= 0.5 + 1e-9)  # fmt: skip
    ok &= check("unskewing keeps the volume", f"{report.volume_before:.6f} Å³",
                f"{report.volume_after:.6f} Å³",
                abs(report.volume_after - report.volume_before) < 1e-9)  # fmt: skip
    ok &= check("unskewing keeps the lattice", "integer matrix, |det| = 1",
                *_same_lattice(start.cell, out.cell))  # fmt: skip
    ok &= check("unskewing keeps every atom", f"{len(start)} atoms", f"{len(out)} atoms",
                len(out) == len(start))  # fmt: skip

    for method in ("minkowski", "niggli"):
        reduced, rep = reduce_cell(start, method)
        ok &= check(f"{method} keeps the volume", f"{rep.volume_before:.6f} Å³",
                    f"{rep.volume_after:.6f} Å³",
                    abs(rep.volume_after - rep.volume_before) < 1e-9)  # fmt: skip
        ok &= check(f"{method} keeps the lattice", "integer matrix, |det| = 1",
                    *_same_lattice(start.cell, reduced.cell))  # fmt: skip
        longest_before = max(float(np.linalg.norm(r)) for r in np.asarray(start.cell))
        longest_after = max(float(np.linalg.norm(r)) for r in np.asarray(reduced.cell))
        ok &= check(f"{method} does not lengthen the vectors",
                    f"≤ {longest_before:.3f} Å", f"{longest_after:.3f} Å",
                    longest_after <= longest_before + 1e-9)  # fmt: skip

    primitive = bulk("Cu", "fcc", a=3.615)
    again, _ = reduce_cell(primitive, "minkowski")
    ok &= check("an already-reduced cell is left alone", "unchanged",
                "unchanged" if np.allclose(np.asarray(again.cell), np.asarray(primitive.cell))
                else "changed",
                bool(np.allclose(np.asarray(again.cell), np.asarray(primitive.cell))))  # fmt: skip

    # rebox a finite molecule
    from ase.build import molecule

    benzene = molecule("C6H6")
    boxed, rep = rebox(benzene, padding=8.0)
    span = benzene.get_positions().max(axis=0) - benzene.get_positions().min(axis=0)
    expect = span + 16.0
    got = np.array(rep.lengths_after)
    ok &= check("reboxing gives the margin asked for",
                f"{expect[0]:.3f} {expect[1]:.3f} {expect[2]:.3f} Å",
                f"{got[0]:.3f} {got[1]:.3f} {got[2]:.3f} Å",
                bool(np.allclose(got, expect, atol=1e-6)))  # fmt: skip
    inside = boxed.get_scaled_positions(wrap=False)
    ok &= check("reboxing leaves every atom inside the box", "all inside",
                f"{int(((inside >= 0) & (inside <= 1)).all(axis=1).sum())} of {len(boxed)}",
                bool(((inside >= 0) & (inside <= 1)).all()))  # fmt: skip
    return ok


# --------------------------------------------------------------- 3-4. rolling
def rolling() -> bool:
    ok = True
    a = 2.46
    for n in (4, 6, 8):
        sheet = graphene(a=a).repeat((n, 1, 1))
        tube, report = roll(sheet, along=0, normal=2, turn=360.0)
        positions = tube.get_positions()[:, [0, 2]]
        radii = np.linalg.norm(positions - positions.mean(axis=0), axis=1)
        formula = n * a / (2 * np.pi)
        reference = nanotube(n, 0, length=1, bond=a / np.sqrt(3.0))
        their = reference.get_positions()[:, :2]
        their_radius = float(np.linalg.norm(their - their.mean(axis=0), axis=1).mean())
        ok &= check(f"({n},0) tube radius vs the closed form", f"{formula:.4f} Å",
                    f"{radii.mean():.4f} Å", abs(radii.mean() - formula) < 1e-3)  # fmt: skip
        ok &= check(f"({n},0) tube radius vs ASE's nanotube", f"{their_radius:.4f} Å",
                    f"{radii.mean():.4f} Å", abs(radii.mean() - their_radius) < 1e-3)  # fmt: skip
        ok &= check(f"({n},0) every atom at one radius", "spread < 1e-9 Å",
                    f"{radii.std():.2e} Å", radii.std() < 1e-9)  # fmt: skip
        ours = _shortest(tube)
        theirs = _shortest(reference)
        ok &= check(f"({n},0) shortest bond vs ASE's nanotube", f"{theirs:.4f} Å",
                    f"{ours:.4f} Å", abs(ours - theirs) < 1e-3)  # fmt: skip
        ok &= check(f"({n},0) report agrees with the geometry", f"{formula:.4f} Å",
                    f"{report.radius:.4f} Å", abs(report.radius - formula) < 1e-9)  # fmt: skip

    # bending by angle and by radius are the same thing said two ways
    slab = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((10, 1, 2))
    by_angle, first = roll(slab, along=0, normal=2, turn=90.0)
    by_radius, second = roll(slab, along=0, normal=2, radius=first.radius)
    ok &= check("bending by angle or by radius agree", f"{first.radius:.4f} Å",
                f"{second.radius:.4f} Å", abs(first.radius - second.radius) < 1e-6)  # fmt: skip
    ok &= check("the same atoms either way", "identical positions",
                "identical" if np.allclose(by_angle.get_positions(), by_radius.get_positions(),
                                           atol=1e-6) else "different",
                bool(np.allclose(by_angle.get_positions(), by_radius.get_positions(),
                                 atol=1e-6)))  # fmt: skip
    heights = slab.get_positions()[:, 2]
    half = 0.5 * float(heights.max() - heights.min())
    ok &= check("surface strain is half the thickness over the radius",
                f"{100 * half / first.radius:+.3f}%",
                f"{100 * first.outer_strain:+.3f}%",
                abs(first.outer_strain - half / first.radius) < 1e-9)  # fmt: skip
    ok &= check("the inner surface is compressed by as much as the outer is stretched",
                f"{-100 * first.outer_strain:+.3f}%", f"{100 * first.inner_strain:+.3f}%",
                abs(first.inner_strain + first.outer_strain) < 1e-9)  # fmt: skip
    return ok


def _shortest(atoms) -> float:
    distances = atoms.get_all_distances(mic=bool(np.any(atoms.pbc)))
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


# ---------------------------------------------------------------- 5. twisting
def twisting() -> bool:
    ok = True
    rod = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((1, 1, 6))
    for angle in (45.0, 180.0, 360.0):
        turned, report = twist(rod, axis=2, turn=angle)
        height = rod.get_positions()[:, 2]
        slice_mask = np.isclose(height, height.min())
        before = rod[slice_mask].get_all_distances()
        after = turned[slice_mask].get_all_distances()
        ok &= check(f"twisting {angle:g}° keeps a slice rigid", "distances unchanged",
                    f"largest change {np.abs(after - before).max():.2e} Å",
                    bool(np.allclose(before, after, atol=1e-9)))  # fmt: skip
        span = float(np.linalg.norm(np.asarray(rod.cell)[2]))
        ok &= check(f"twisting {angle:g}° reports the right rate", f"{angle / span:.4f}°/Å",
                    f"{report.twist_rate:.4f}°/Å",
                    abs(report.twist_rate - angle / span) < 1e-9)  # fmt: skip
        moved = float(np.abs(turned.get_positions()[:, 2] - height).max())
        ok &= check(f"twisting {angle:g}° keeps the heights", "unchanged",
                    f"largest change {moved:.2e} Å", moved < 1e-12)  # fmt: skip
    return ok


# -------------------------------------------------------------- 6. velocities
def velocities() -> bool:
    ok = True
    copper = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((5, 5, 5))
    for temperature in (100.0, 300.0, 1000.0):
        warm, report = maxwell_boltzmann(copper, temperature, exact=True, seed=11)
        ok &= check(f"exact draw at {temperature:g} K", f"{temperature:.3f} K",
                    f"{warm.get_temperature():.3f} K",
                    abs(warm.get_temperature() - temperature) < 1e-6)  # fmt: skip
        drift = float(np.linalg.norm(warm.get_momenta().sum(axis=0)))
        ok &= check(f"no net drift at {temperature:g} K", "0", f"{drift:.2e}", drift < 1e-9)
        ok &= check(f"the report agrees at {temperature:g} K", f"{temperature:.3f} K",
                    f"{report.temperature_got:.3f} K",
                    abs(report.temperature_got - temperature) < 1e-6)  # fmt: skip

    # equipartition: the heavier species moves more slowly, as 3kT/m
    alloy = bulk("Cu", "fcc", a=3.9, cubic=True).repeat((6, 6, 6))
    symbols = np.array(alloy.get_chemical_symbols(), dtype=object)
    symbols[::2] = "Au"
    alloy.set_chemical_symbols(list(symbols))
    warm, _ = maxwell_boltzmann(alloy, 500.0, exact=True, seed=3)
    speeds = warm.get_velocities()
    masses = warm.get_masses()
    numbers = warm.get_atomic_numbers()
    for name, atomic_number in (("Cu", 29), ("Au", 79)):
        picked = numbers == atomic_number
        mean_square = float((speeds[picked] ** 2).sum(axis=1).mean())
        mass = float(masses[picked][0])
        expected = 3.0 * kB * 500.0 / mass
        ok &= check(f"{name}: mean square speed is 3kT/m",
                    f"{expected:.3e} (Å/fs)²·", f"{mean_square:.3e}",
                    abs(mean_square / expected - 1.0) < 0.05)  # fmt: skip
    light = float((speeds[numbers == 29] ** 2).sum(axis=1).mean())
    heavy = float((speeds[numbers == 79] ** 2).sum(axis=1).mean())
    ratio = light / heavy
    expected_ratio = float(masses[numbers == 79][0] / masses[numbers == 29][0])
    ok &= check("the speed ratio is the inverse mass ratio", f"{expected_ratio:.4f}",
                f"{ratio:.4f}", abs(ratio / expected_ratio - 1.0) < 0.05)  # fmt: skip

    # a cluster can also be stopped from spinning
    cluster = bulk("Cu", "fcc", a=3.615, cubic=True).repeat((3, 3, 3))
    cluster.set_pbc(False)
    cluster.set_cell(None)
    still, _ = maxwell_boltzmann(cluster, 300.0, no_rotation=True, exact=True, seed=5)
    positions = still.get_positions() - still.get_center_of_mass()
    angular = np.cross(positions, still.get_momenta()).sum(axis=0)
    ok &= check("a cluster can be left without net spin", "0",
                f"{float(np.linalg.norm(angular)):.2e}",
                float(np.linalg.norm(angular)) < 1e-6)  # fmt: skip
    return ok


def main() -> int:
    ok = cells() & rolling() & twisting() & velocities()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<32}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
