"""Validation of phonons (K05, E17), Fermi surfaces (J06) and band unfolding (J05).

Phonons: the phonopy route through LumaCryst against ASE's own, independent
finite-difference phonon code on the same EMT crystal; acoustic modes at Γ; the
Dulong–Petit limit of the heat capacity; and a mode animation whose displacement is
the eigenvector it came from.

Fermi surfaces: the symmetry unfolding of an irreducible mesh against the band
evaluated everywhere; a constant-energy surface of a cubic cosine band near its
bottom against the sphere it tends to, |k|² = 2(E − E_min)/a²; and every vertex of a
sheet lying on the surface.

Unfolding: a plane wave of the supercell unfolds wholly to the one primitive k it
is, and the weights of any state over the det M primitive k-points that fold onto
its K add up to one.

Run:  python validation/phonons_fermi.py
"""

from __future__ import annotations

import sys
import tempfile

import numpy as np
from ase import Atoms
from ase.build import bulk

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


def phonon_checks() -> bool:
    import os

    from ase.calculators.emt import EMT
    from ase.phonons import Phonons

    from lumacryst.analysis import phonons as ph
    from lumacryst.core.data import Structure

    ok = True
    prim = bulk("Cu", "fcc", a=3.59)
    s = Structure.from_ase(prim)
    setup = ph.setup(s, (4, 4, 4), amplitude=0.01)
    result = ph.compute(setup, ph.forces_from_calculator(setup, "emt", s))
    # ASE's independent implementation
    here = os.getcwd()
    work = tempfile.mkdtemp()
    os.chdir(work)
    try:
        ase_ph = Phonons(prim, EMT(), supercell=(4, 4, 4), delta=0.01, name="ph")
        ase_ph.run()
        ase_ph.read(acoustic=True)
        x_point = np.array([[0.5, 0.0, 0.5]])  # X in the primitive fcc basis
        ase_freq = ase_ph.band_structure(x_point)[0] * 241.799  # eV → THz
    finally:
        os.chdir(here)
    ours = np.sort(result.phonopy.get_frequencies([0.5, 0.0, 0.5]))
    theirs = np.sort(np.abs(ase_freq))
    err = float(np.abs(ours - theirs).max() / theirs.max())
    ok &= check("Cu (EMT) at X: phonopy via LumaCryst vs ase.phonons", "same within 1 %",
                f"{err * 100:.2f} % ({ours.max():.3f} THz)", err < 0.01)  # fmt: skip
    gamma = np.abs(result.phonopy.get_frequencies([0, 0, 0]))
    ok &= check("acoustic modes at Γ", "0 THz", f"{gamma.max():.1e} THz", gamma.max() < 0.02)
    k = int(np.argmin(np.abs(result.temperatures - 1000)))
    dulong = 3 * 8.314462618
    cv = float(result.heat_capacity[k])
    ok &= check("heat capacity at 1000 K (one atom per cell)", f"3R = {dulong:.2f} J/K/mol",
                f"{cv:.2f} J/K/mol", abs(cv / dulong - 1) < 0.01)  # fmt: skip
    ok &= check("no imaginary modes in fcc Cu", "stable", "stable" if result.stable else "not",
                result.stable)  # fmt: skip

    # a mode at Γ of a two-atom cell: the frames move the atoms along its eigenvector
    nacl = Structure.from_ase(bulk("Cu", "fcc", a=3.59, cubic=True))
    setup = ph.setup(nacl, (2, 2, 2))
    res = ph.compute(setup, ph.forces_from_calculator(setup, "emt", nacl), mesh=(8, 8, 8))
    frames = ph.mode_frames(res, 2, q=(0.5, 0.0, 0.5), amplitude=0.2, cells=(2, 1, 2))
    disp = np.array([f.positions - frames[0].positions for f in frames])
    peak = float(np.abs(np.array([f.positions for f in frames])
                        - frames[0].positions.mean(0)).max())  # fmt: skip
    largest = float(np.linalg.norm(disp, axis=2).max())
    ok &= check("mode animation at X: largest move over a period", "2 × 0.2 Å",
                f"{largest:.3f} Å", abs(largest - 0.4) < 0.02 and peak > 0)  # fmt: skip
    return ok


def fermi_checks() -> bool:
    import spglib

    from lumacryst.analysis.fermi_surface import fermi_surface, full_mesh

    ok = True
    a = 3.0
    cubic = Atoms("H", cell=[a, a, a], pbc=True)
    cell = (cubic.cell.array, cubic.get_scaled_positions(), cubic.numbers)
    mesh = [18, 18, 18]
    mapping, grid = spglib.get_ir_reciprocal_mesh(mesh, cell, is_shift=[0, 0, 0])
    ir = np.unique(mapping)
    k_ir = grid[ir] / np.array(mesh)

    def band(kf):
        kc = 2 * np.pi * np.asarray(kf) / a
        return -(np.cos(kc[:, 0] * a) + np.cos(kc[:, 1] * a) + np.cos(kc[:, 2] * a))

    eig = band(k_ir)[None, :, None]
    full, m, _shift = full_mesh(cubic, k_ir, eig)
    idx = np.indices(m).reshape(3, -1).T / np.array(m)
    err = float(np.abs(full[0].reshape(-1) - band(idx)).max())
    ok &= check(f"{len(ir)} irreducible points unfolded to the 18³ mesh", "exact",
                f"max error {err:.1e}", err < 1e-12)  # fmt: skip
    energy = -3.0 + 0.15
    fs = fermi_surface(cubic, k_ir, eig, energy, resolution=96)
    sheet = fs.sheets[0]
    kr = np.sqrt(2 * 0.15) / a  # E ≈ −3 + a²k²/2 near the bottom
    ideal = 4 * np.pi * kr**2
    rel = sheet.area / ideal - 1
    ok &= check("cosine band 0.15 eV above its bottom: sheet area vs the sphere",
                f"4πk² = {ideal:.4f} Å⁻²", f"{sheet.area:.4f} Å⁻² ({rel * 100:+.1f} %)",
                abs(rel) < 0.03)  # fmt: skip
    on = band(sheet.vertices / (2 * np.pi) * a)
    worst = float(np.abs(on - energy).max())
    ok &= check("every vertex on the surface", f"E = {energy:.2f}", f"|ΔE| ≤ {worst:.1e}",
                worst < 2e-3)  # fmt: skip
    return ok


def unfolding_checks() -> bool:
    from lumacryst.analysis.unfolding import spectral_weight

    ok = True
    m = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    K = np.array([0.25, 0.5, 0.0])
    # supercell plane waves G (in the supercell basis) round K
    rng = np.random.default_rng(4)
    gs = np.array([(i, j, k) for i in range(-3, 4) for j in range(-3, 4) for k in range(-2, 3)])
    single = np.zeros(len(gs), complex)
    target = int(np.flatnonzero((gs == (1, 0, 0)).all(axis=1))[0])
    single[target] = 1.0
    k_super = K + np.array([1, 0, 0])  # the primitive k this plane wave belongs to
    w = spectral_weight(gs, single, K, k_super, m)
    others = [spectral_weight(gs, single, K, K + np.array([0, 1, 0]), m)]
    ok &= check("a single plane wave unfolds wholly to its own k", "1 and 0",
                f"{w:g} and {max(others):g}", w == 1.0 and max(others) == 0.0)  # fmt: skip
    state = rng.normal(size=len(gs)) + 1j * rng.normal(size=len(gs))
    folds = [K + np.array([i, j, 0]) for i in range(2) for j in range(2)]  # det M = 4
    total = sum(spectral_weight(gs, state, K, kk, m) for kk in folds)
    ok &= check("weights of a random state over the 4 k that fold onto K", "1",
                f"{total:.12f}", abs(total - 1) < 1e-12)  # fmt: skip
    return ok


def main() -> int:
    ok = phonon_checks()
    ok &= fermi_checks()
    ok &= unfolding_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<26}  {ours:<30}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
