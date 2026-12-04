"""Validation for potential alignment and band offsets (F13).

Every number here has an exact answer, either from the geometry of the average or
from the published definition of the quantity:

1. **A constant potential.** Site averages of a constant field equal that constant
   exactly, whatever the radius or the cell, and the spheres hold the number of grid
   points their volume says (within the discretisation).
2. **A plane wave.** The average of ``cos(k·r)`` over a ball of radius R is the value
   at the centre times ``3(sin x − x cos x)/x³`` with ``x = |k|R`` — the exact
   spherical average of a plane wave. Checked in a triclinic cell at several radii,
   so the sphere really is a sphere and not a box of grid points.
3. **A known shift.** A defect supercell whose potential is the perfect one plus a
   constant returns exactly that constant as ΔV, with zero spread, for a vacancy, an
   interstitial and a substitution, and for several radii — this is the quantity that
   enters the formation energy as qΔV (Lany & Zunger 2008).
4. **A real defect-like field.** A screened Coulomb tail ``A·exp(−r/λ)/r`` around the
   defect plus a constant shift: the sites far from the defect recover the shift to a
   few millielectronvolts, while averaging *every* site is wrong by the tail — which
   is the whole reason the far region is used. Pulling the cutoff inwards shows the
   error grow, which is what the reported spread warns about.
5. **Band offsets.** The Van de Walle–Martin expression is checked against worked
   numbers, is antisymmetric under swapping the two sides, and moves one-for-one with
   the lineup; a conduction offset follows the valence one plus the gap difference.
6. **Against the planar average.** For a field that depends on one coordinate only,
   the site potentials equal the planar average at the same height, and a cosine
   whose period equals the macroscopic averaging window is removed exactly (the two
   routes to a reference level agree).

Run: python validation/alignment.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase import Atoms
from ase.build import bulk

from lumacryst.analysis.alignment import (
    band_offset,
    defect_alignment,
    site_potentials,
)
from lumacryst.analysis.potential import macroscopic_average, planar_average
from lumacryst.core.data import Structure, VolumetricGrid

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def grid_from(structure: Structure, values: np.ndarray) -> VolumetricGrid:
    return VolumetricGrid({"potential": np.asarray(values, np.float32)}, structure.cell,
                          kind="potential", units={"potential": "eV"})  # fmt: skip


def field(structure: Structure, n: int, function) -> np.ndarray:
    """Sample ``function(cartesian positions)`` on an n³ grid of the cell."""
    f = np.arange(n) / n
    a, b, c = np.meshgrid(f, f, f, indexing="ij")
    fractional = np.stack([a, b, c], axis=-1).reshape(-1, 3)
    points = fractional @ np.asarray(structure.cell, float)
    return function(points).reshape(n, n, n)


def minimum_image(points: np.ndarray, centre: np.ndarray, cell: np.ndarray) -> np.ndarray:
    delta = points - centre
    fractional = delta @ np.linalg.inv(cell)
    fractional -= np.rint(fractional)
    return fractional @ cell


def constant_and_linear() -> bool:
    ok = True
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    s = Structure.from_ase(atoms)
    n = 48
    constant = np.full((n, n, n), 3.5)
    sp = site_potentials(s, grid_from(s, constant), radius=1.0)
    ok &= check("constant potential of 3.5 eV", "3.5 eV at every site",
                f"mean {sp.values.mean():.6f}, spread {sp.values.std():.1e} eV",
                abs(sp.values.mean() - 3.5) < 1e-5 and sp.values.std() < 1e-6)  # fmt: skip

    volume = abs(np.linalg.det(np.asarray(s.cell, float)))
    expected = 4 / 3 * np.pi * 1.0**3 / (volume / n**3)
    ok &= check("points in a 1.0 Å sphere", f"{expected:.0f} (sphere volume / voxel)",
                f"{sp.counts[0]}", abs(sp.counts[0] - expected) / expected < 0.1)  # fmt: skip

    # a plane wave in a triclinic cell: the exact spherical average is known
    triclinic = Atoms("Ar8", cell=[[7.0, 0, 0], [1.8, 6.4, 0], [1.1, 0.9, 6.9]], pbc=True,
                      scaled_positions=np.random.default_rng(3).random((8, 3)))  # fmt: skip
    t = Structure.from_ase(triclinic)
    cell = np.asarray(t.cell, float)
    reciprocal = 2 * np.pi * np.linalg.inv(cell).T
    k = reciprocal[0] + reciprocal[2]  # a wave commensurate with the cell
    grid_n = 72
    wave = field(t, grid_n, lambda p: np.cos(p @ k))
    sp_grid = grid_from(t, wave)
    f = np.rint((t.positions @ np.linalg.inv(cell)) * grid_n).astype(int) % grid_n
    at_site = np.cos((f / grid_n @ cell) @ k)  # the wave at the atoms' own grid points
    for radius in (0.6, 1.0, 1.4):
        x = np.linalg.norm(k) * radius
        factor = 3 * (np.sin(x) - x * np.cos(x)) / x**3  # average over a ball
        values = site_potentials(t, sp_grid, radius=radius).values
        error = float(np.abs(values - at_site * factor).max())
        ok &= check(f"plane wave in a triclinic cell, r = {radius} Å",
                    f"value x 3(sin x - x cos x)/x^3 = x{factor:.4f}",
                    f"largest difference {error:.3f} eV", error < 0.03)  # fmt: skip
    return ok


def _defect_cells():
    """(name, defect structure) for a vacancy, an interstitial and a substitution."""
    atoms = bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    perfect = Structure.from_ase(atoms)
    vacancy = atoms.copy()
    del vacancy[0]
    interstitial = atoms.copy()
    interstitial.append(Atoms("H", positions=[atoms.cell.array.sum(axis=0) / 2])[0])
    substitution = atoms.copy()
    substitution[5].symbol = "Ge"
    return perfect, [("vacancy", Structure.from_ase(vacancy)),
                     ("interstitial", Structure.from_ase(interstitial)),
                     ("substitution", Structure.from_ase(substitution))]  # fmt: skip


def known_shift() -> bool:
    ok = True
    perfect, defects = _defect_cells()
    n = 48
    base = field(perfect, n, lambda p: 1.5 + 0.2 * np.sin(2 * np.pi * p[:, 0] / 5.43))
    bulk_grid = grid_from(perfect, base)
    shift = 0.3717
    for name, defect in defects:
        defect_grid = grid_from(defect, base + shift)
        for radius in (0.8, 1.2):
            result = defect_alignment(defect, defect_grid, perfect, bulk_grid, radius=radius)
            good = abs(result.shift - shift) < 1e-4 and result.spread < 1e-4
            ok &= check(f"{name}: ΔV with r = {radius} Å", f"{shift:+.4f} eV, spread 0",
                        f"{result.shift:+.4f} eV, spread {result.spread:.1e} eV", good)  # fmt: skip
    result = defect_alignment(defects[0][1], grid_from(defects[0][1], base + shift),
                              perfect, bulk_grid)  # fmt: skip
    for q in (-2, 1, 3):
        ok &= check(f"formation-energy term at q = {q:+d}", f"{q * shift:+.4f} eV",
                    f"{result.correction(q):+.4f} eV",
                    abs(result.correction(q) - q * shift) < 1e-4)  # fmt: skip
    return ok


def screened_tail() -> bool:
    """A real defect's potential decays; only the far sites give the shift."""
    ok = True
    perfect, defects = _defect_cells()
    defect = defects[0][1]
    n = 56
    cell = np.asarray(perfect.cell, float)
    centre = np.asarray(perfect.positions[0], float)
    shift, amplitude, screening = 0.25, 6.0, 0.9

    def tail(points):
        r = np.linalg.norm(minimum_image(points, centre, cell), axis=1)
        r = np.maximum(r, 0.5)
        return shift + amplitude * np.exp(-r / screening) / r

    bulk_grid = grid_from(perfect, np.zeros((n, n, n)))
    defect_grid = grid_from(defect, field(defect, n, tail))
    result = defect_alignment(defect, defect_grid, perfect, bulk_grid, radius=1.0)
    all_sites = float(result.differences.mean())
    ok &= check("screened tail: ΔV from the far sites", f"{shift:+.4f} eV",
                f"{result.shift:+.4f} eV (spread {result.spread:.1e})",
                abs(result.shift - shift) < 5e-3)  # fmt: skip
    near = defect_alignment(defect, defect_grid, perfect, bulk_grid, radius=1.0, far=1.5)
    ok &= check("screened tail: cutoff pulled in to 1.5 Å", "further from the true shift",
                f"{near.shift:+.4f} eV, off by {near.shift - shift:+.4f}",
                abs(near.shift - shift) > abs(result.shift - shift))  # fmt: skip
    ok &= check("screened tail: averaging every site instead", "wrong, by the tail",
                f"{all_sites:+.4f} eV, off by {all_sites - shift:+.4f}",
                abs(all_sites - shift) > 5e-3)  # fmt: skip
    ok &= check("screened tail: near sites are above the far ones", "yes",
                f"near {result.differences[~result.far].mean():+.4f} eV, "
                f"far {result.differences[result.far].mean():+.4f} eV",
                result.differences[~result.far].mean() > result.shift)  # fmt: skip
    return ok


def offsets() -> bool:
    ok = True
    # worked example: A edge 4.8 eV above its reference, B 2.9 eV, lineup +0.3 eV
    offset = band_offset(a_edge=-0.2, a_reference=-5.0, b_edge=-1.1, b_reference=-4.0,
                         lineup=0.3)  # fmt: skip
    ok &= check("valence offset (Van de Walle--Martin)", "(4.8 - 2.9) + 0.3 = +2.200 eV",
                f"{offset.offset:+.3f} eV", abs(offset.offset - 2.2) < 1e-9)  # fmt: skip
    swapped = band_offset(-1.1, -4.0, -0.2, -5.0, -0.3)
    same = abs(swapped.offset + offset.offset) < 1e-9
    ok &= check("swapping the two sides", f"{-offset.offset:+.3f} eV",
                f"{swapped.offset:+.3f} eV", same)  # fmt: skip
    moved = band_offset(-0.2, -5.0, -1.1, -4.0, 0.8)
    shifted = abs(moved.offset - offset.offset - 0.5) < 1e-9
    ok &= check("a lineup 0.5 eV larger", f"{offset.offset + 0.5:+.3f} eV",
                f"{moved.offset:+.3f} eV", shifted)  # fmt: skip
    gap_a, gap_b = 1.12, 0.66
    conduction = band_offset(-0.2 + gap_a, -5.0, -1.1 + gap_b, -4.0, 0.3, kind="conduction")
    ok &= check("conduction offset = valence + gap difference",
                f"{offset.offset + gap_a - gap_b:+.3f} eV", f"{conduction.offset:+.3f} eV",
                abs(conduction.offset - (offset.offset + gap_a - gap_b)) < 1e-9)  # fmt: skip
    return ok


def against_planar_average() -> bool:
    """A field that varies along c only: site potentials agree with the macroscopic
    average at the same height."""
    atoms = bulk("Al", "fcc", a=4.05, cubic=True) * (1, 1, 4)
    s = Structure.from_ase(atoms)
    n = 64
    c = float(np.asarray(s.cell, float)[2, 2])
    period = c / 4  # the layer spacing, which is also the wave's period below

    def slow(points):
        return 2.0 + 0.5 * np.sin(2 * np.pi * points[:, 2] / period)

    grid = grid_from(s, field(s, n, slow))
    sites = site_potentials(s, grid, radius=0.8)
    average = planar_average(grid, "potential", axis=2)
    macro = macroscopic_average(average, period)
    heights = np.asarray(s.positions, float)[:, 2]
    at_site = np.interp(heights, average.z, average.values, period=c)
    error = float(np.abs(sites.values - at_site).max())
    flat = float(np.abs(np.asarray(macro) - 2.0).max())
    ok = check("site potentials vs the planar average", "equal within the sphere size",
               f"largest difference {error:.3f} eV", error < 0.03)  # fmt: skip
    mean = float(np.asarray(macro).mean())
    ok &= check("macroscopic average removes its own period", "2.000 eV everywhere",
                f"{mean:.4f} eV, deviation {flat:.1e}",
                abs(mean - 2.0) < 1e-3 and flat < 5e-3)  # fmt: skip
    return ok


def main() -> int:
    ok = (constant_and_linear() & known_shift() & screened_tail() & offsets()
          & against_planar_average())  # fmt: skip
    w = max(len(r[0]) for r in rows)
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<42}  {ours:<46}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
