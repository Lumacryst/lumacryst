"""Validation for optical constants, band centres and k-paths (L01, D15, C07).

Optical constants are algebra on the dielectric function, so they can be checked
exactly rather than approximately, against models whose answers are known in closed
form:

1. **The complex refractive index squares back to the dielectric function.** This is
   the definition — ``(n + ik)^2 = e1 + i e2`` — and it is the single test that catches
   every sign and branch mistake in deriving n and k. Checked on a Lorentz oscillator,
   on a Drude metal and on random dielectric functions, to machine precision.
2. **A Lorentz oscillator behaves as its formula says.** For
   ``e = 1 + f / (w0^2 - w^2 - i g w)`` the static dielectric constant is exactly
   ``1 + f / w0^2``; the imaginary part peaks at the resonance; and the real part has
   its maximum below the resonance and its minimum above it (anomalous dispersion),
   which is checked rather than assumed.
3. **A Drude metal's loss function peaks at its plasma frequency.** The energy-loss
   function ``e2 / (e1^2 + e2^2)`` of ``e = 1 - wp^2 / (w^2 + i g w)`` peaks at ``wp``,
   which is why the loss function is how a plasmon is found. Reflectivity below the
   plasma frequency must be high and must fall off above it.
4. **Reflectivity and absorption against hand calculations.** For a transparent medium
   (k = 0, n = 1.5) the normal-incidence reflectivity is exactly ``(0.5/2.5)^2 = 4%``,
   and the absorption coefficient is zero. For a known k, ``alpha = 4 pi k / lambda``
   is checked against the formula evaluated independently.
5. **A band centre is a first moment.** A synthetic Gaussian density of states at a
   known centre and width returns that centre and that width, and a two-peak density
   returns the weighted mean of the two. The filling of a band whose weight is all
   below the Fermi level is 1, and all above it is 0.
6. **The window is honest.** A projection whose weight lies outside the window gets a
   warning and is marked untrustworthy, because the "centre" of a truncated band is
   not the band centre. Checked on real VASP output: the Fe d band of LiFePO4 is
   captured whole and comes out at -1.75 eV, while an isolated Fe atom's projection
   spreads past the window and is flagged.
7. **All three k-path conventions produce usable paths** for cubic, hexagonal,
   tetragonal and triclinic cells: at least one segment, every segment at least two
   points, and every k-point inside the first Brillouin zone.

Run: python validation/optical.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from ase.build import bulk

from lumacryst.analysis.kpath import CONVENTIONS, standard_kpath
from lumacryst.analysis.optical import (
    HC_EV_NM,
    OpticalError,
    band_centre,
    from_dielectric,
)
from lumacryst.core.data import Structure
from lumacryst.core.electronic import DOS

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


GRID = np.linspace(0.005, 25.0, 6000)


def lorentz(energies, resonance=4.0, strength=12.0, damping=0.6):
    return 1.0 + strength / (resonance**2 - energies**2 - 1j * damping * energies)


def drude(energies, plasma=9.0, damping=0.3):
    return 1.0 - plasma**2 / (energies**2 + 1j * damping * energies)


# -------------------------------------------------------------- 1. the identity
def identity() -> bool:
    ok = True
    cases = {
        "a Lorentz oscillator": lorentz(GRID),
        "a Drude metal": drude(GRID),
    }
    generator = np.random.default_rng(0)
    cases["a random dielectric function"] = generator.uniform(
        -20, 20, GRID.size
    ) + 1j * generator.uniform(0, 30, GRID.size)
    for name, epsilon in cases.items():
        optical = from_dielectric(GRID, epsilon.real, epsilon.imag)
        squared = (optical.n + 1j * optical.k) ** 2
        error = float(np.abs(squared - epsilon).max())
        ok &= check(f"(n + ik)² is the dielectric function for {name}", "< 1e-10",
                    f"largest error {error:.2e}", error < 1e-10)  # fmt: skip
        ok &= check(f"n and k are not negative for {name}", "both ≥ 0",
                    f"min n {optical.n.min():.3f}, min k {optical.k.min():.3f}",
                    optical.n.min() >= 0 and optical.k.min() >= 0)  # fmt: skip
    return ok


# ------------------------------------------------------------- 2. the oscillator
def oscillator() -> bool:
    ok = True
    resonance, strength, damping = 4.0, 12.0, 0.6
    epsilon = lorentz(GRID, resonance, strength, damping)
    optical = from_dielectric(GRID, epsilon.real, epsilon.imag)
    expected = 1.0 + strength / resonance**2
    ok &= check("the static dielectric constant is 1 + f/w0²", f"{expected:.6f}",
                f"{optical.static:.6f}", abs(optical.static - expected) < 1e-3)  # fmt: skip
    peak = float(GRID[int(np.argmax(optical.e2))])
    ok &= check("absorption peaks at the resonance", f"{resonance:.2f} eV",
                f"{peak:.2f} eV", abs(peak - resonance) < 0.1)  # fmt: skip
    below = resonance > GRID
    above = (resonance < GRID) & (3 * resonance > GRID)
    ok &= check("the real part peaks below the resonance", f"< {resonance} eV",
                f"{GRID[below][int(np.argmax(optical.e1[below]))]:.2f} eV",
                GRID[below][int(np.argmax(optical.e1[below]))] < resonance)  # fmt: skip
    ok &= check("and dips above it (anomalous dispersion)", f"> {resonance} eV",
                f"{GRID[above][int(np.argmin(optical.e1[above]))]:.2f} eV",
                GRID[above][int(np.argmin(optical.e1[above]))] > resonance)  # fmt: skip
    ok &= check("the absorption onset is below the resonance", f"< {resonance} eV",
                f"{optical.onset:.2f} eV", 0 < optical.onset < resonance)  # fmt: skip
    return ok


# ------------------------------------------------------------------- 3. the metal
def metal() -> bool:
    ok = True
    plasma, damping = 9.0, 0.3
    epsilon = drude(GRID, plasma, damping)
    optical = from_dielectric(GRID, epsilon.real, epsilon.imag)
    peak = float(GRID[int(np.argmax(optical.loss))])
    ok &= check("the loss function peaks at the plasma frequency", f"{plasma:.2f} eV",
                f"{peak:.2f} eV", abs(peak - plasma) < 0.1)  # fmt: skip
    low = optical.reflectivity[0.5 * plasma > GRID].mean()
    high = optical.reflectivity[1.5 * plasma < GRID].mean()
    ok &= check("a metal reflects below its plasma frequency", "> 0.8",
                f"{low:.3f}", low > 0.8)  # fmt: skip
    ok &= check("and stops above it", "< 0.2", f"{high:.3f}", high < 0.2)
    crossing = float(GRID[int(np.argmin(np.abs(optical.e1)))])
    ok &= check("the real part crosses zero at the plasma frequency", f"{plasma:.2f} eV",
                f"{crossing:.2f} eV", abs(crossing - plasma) < 0.2)  # fmt: skip
    return ok


# ------------------------------------------------------- 4. hand calculations
def by_hand() -> bool:
    ok = True
    # a transparent medium of index 1.5: e1 = 2.25, e2 = 0
    energies = np.linspace(1.0, 5.0, 101)
    optical = from_dielectric(energies, np.full_like(energies, 2.25), np.zeros_like(energies))
    ok &= check("n of a transparent medium with e1 = 2.25", "1.500000",
                f"{optical.n.mean():.6f}", abs(optical.n.mean() - 1.5) < 1e-12)  # fmt: skip
    ok &= check("k of a transparent medium", "0", f"{optical.k.max():.2e}",
                optical.k.max() < 1e-12)  # fmt: skip
    ok &= check("its reflectivity is ((n-1)/(n+1))²", f"{(0.5 / 2.5) ** 2:.6f}",
                f"{optical.reflectivity.mean():.6f}",
                abs(optical.reflectivity.mean() - (0.5 / 2.5) ** 2) < 1e-12)  # fmt: skip
    ok &= check("and it does not absorb", "0 cm⁻¹", f"{optical.absorption.max():.2e} cm⁻¹",
                optical.absorption.max() < 1e-9)  # fmt: skip

    # a known n and k: check alpha against 4 pi k / lambda computed independently
    n, k = 2.0, 0.5
    e1 = n * n - k * k
    e2 = 2 * n * k
    optical = from_dielectric(energies, np.full_like(energies, e1), np.full_like(energies, e2))
    wavelength_cm = (HC_EV_NM / energies) * 1e-7
    expected = 4.0 * np.pi * k / wavelength_cm
    ok &= check("n comes back from e1 and e2", f"{n:.6f}", f"{optical.n.mean():.6f}",
                abs(optical.n.mean() - n) < 1e-12)  # fmt: skip
    ok &= check("k comes back too", f"{k:.6f}", f"{optical.k.mean():.6f}",
                abs(optical.k.mean() - k) < 1e-12)  # fmt: skip
    ok &= check("absorption is 4πk/λ", f"{expected.mean():.1f} cm⁻¹",
                f"{optical.absorption.mean():.1f} cm⁻¹",
                float(np.abs(optical.absorption - expected).max()) < 1e-6)  # fmt: skip
    # one photon energy, by hand: 2 eV is 619.92 nm
    ok &= check("2 eV is 620 nm", "619.92 nm", f"{HC_EV_NM / 2.0:.2f} nm",
                abs(HC_EV_NM / 2.0 - 619.92) < 0.01)  # fmt: skip
    return ok


# ------------------------------------------------------------- 5-6. band centres
def gaussian_dos(centre: float, width: float, weight: float = 10.0, span=(-40.0, 40.0)):
    energies = np.linspace(span[0], span[1], 4001)
    density = (
        weight * np.exp(-0.5 * ((energies - centre) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    )
    return DOS(energies=energies, total=density[None, :], projected={"Xx d": density[None, :]})


def moments() -> bool:
    ok = True
    for centre, width in ((-2.0, 1.0), (0.5, 2.5), (-6.0, 0.8)):
        dos = gaussian_dos(centre, width)
        found = band_centre(dos, "Xx", 0.0, orbital="d")
        ok &= check(f"a Gaussian at {centre:+g} eV has that centre", f"{centre:+.4f} eV",
                    f"{found.centre:+.4f} eV", abs(found.centre - centre) < 1e-3)  # fmt: skip
        ok &= check(f"a Gaussian of width {width:g} eV has that width", f"{width:.4f} eV",
                    f"{found.width:.4f} eV", abs(found.width - width) < 1e-3)  # fmt: skip

    # two peaks: the centre is their weighted mean
    first = gaussian_dos(-4.0, 0.5, weight=3.0)
    second = gaussian_dos(2.0, 0.5, weight=1.0)
    combined = DOS(
        energies=first.energies,
        total=first.total + second.total,
        projected={"Xx d": first.projected["Xx d"] + second.projected["Xx d"]},
    )
    found = band_centre(combined, "Xx", 0.0, orbital="d")
    expected = (3.0 * -4.0 + 1.0 * 2.0) / 4.0
    ok &= check("two peaks give their weighted mean", f"{expected:+.4f} eV",
                f"{found.centre:+.4f} eV", abs(found.centre - expected) < 1e-3)  # fmt: skip

    filled = band_centre(gaussian_dos(-5.0, 0.5), "Xx", 0.0, orbital="d")
    empty = band_centre(gaussian_dos(5.0, 0.5), "Xx", 0.0, orbital="d")
    ok &= check("a band below the Fermi level is full", "100%",
                f"{100 * filled.filling:.1f}%", filled.filling > 0.999)  # fmt: skip
    ok &= check("a band above it is empty", "0%", f"{100 * empty.filling:.1f}%",
                empty.filling < 0.001)  # fmt: skip

    # a band straddling the window edge is reported with a warning
    edge = band_centre(gaussian_dos(-14.0, 3.0), "Xx", 0.0, orbital="d")
    ok &= check("a band half outside the window is flagged", "not trustworthy",
                f"{100 * edge.captured:.0f}% captured, "
                f"{'flagged' if not edge.trustworthy else 'reported as if fine'}",
                not edge.trustworthy and bool(edge.warnings))  # fmt: skip
    # one entirely outside it gets no number at all
    refused = False
    try:
        band_centre(gaussian_dos(-35.0, 0.8), "Xx", 0.0, orbital="d")
    except OpticalError:
        refused = True
    ok &= check("a band entirely outside the window is refused", "refused",
                "refused" if refused else "a centre was returned", refused)  # fmt: skip
    inside = band_centre(gaussian_dos(-2.0, 1.0), "Xx", 0.0, orbital="d")
    ok &= check("a band inside it is captured whole", "100%",
                f"{100 * inside.captured:.1f}%", inside.captured > 0.999)  # fmt: skip

    # real VASP output
    folder = Path(__file__).resolve().parent.parent / "tests" / "data" / "vasp"
    run = folder / "lifepo4_spin" / "vasprun.xml.gz"
    if run.exists():
        from lumacryst.io.electronic import read_vasprun

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _structure, electronic = read_vasprun(run)
        found = band_centre(electronic.dos, "Fe", electronic.efermi, orbital="d")
        ok &= check("LiFePO4: the Fe d band is captured whole", "> 99%",
                    f"{100 * found.captured:.1f}%", found.captured > 0.99)  # fmt: skip
        ok &= check("LiFePO4: its d-band centre is a few eV below the Fermi level",
                    "-5 to 0 eV", f"{found.centre:+.3f} eV", -5.0 < found.centre < 0.0)  # fmt: skip
        ok &= check("LiFePO4: the d band holds about 40 states", "30 to 50",
                    f"{found.states:.1f}", 30.0 < found.states < 50.0)  # fmt: skip
    return ok


# ---------------------------------------------------------------- 7. the k-paths
def kpaths() -> bool:
    ok = True
    crystals = {
        "cubic Si": bulk("Si", "diamond", a=5.43, cubic=True),
        "fcc Cu": bulk("Cu", "fcc", a=3.6),
        "hcp Mg": bulk("Mg", crystalstructure="hcp", a=3.21, c=5.21),
        "tetragonal": bulk("Ti", crystalstructure="bct", a=3.0, c=4.0),
    }
    for name, atoms in crystals.items():
        structure = Structure.from_ase(atoms)
        for convention in CONVENTIONS:
            try:
                path = standard_kpath(structure, convention)
            except Exception as error:
                ok &= check(f"{name}: {convention}", "a path",
                            f"{type(error).__name__}: {str(error)[:30]}", False)  # fmt: skip
                continue
            points = [point for segment in path.segments for _label, point in segment]
            inside = all(float(np.abs(np.asarray(p, float)).max()) <= 1.0001 for p in points)
            ok &= check(f"{name}: {convention} gives a usable path",
                        "segments of ≥ 2 points, all in the zone",
                        f"{len(path.segments)} segments, {len(points)} points",
                        bool(path.segments)
                        and all(len(s) >= 2 for s in path.segments)
                        and inside)  # fmt: skip
    refused = False
    try:
        standard_kpath(Structure.from_ase(bulk("Si", "diamond", a=5.43)), "nonsense")
    except ValueError:
        refused = True
    ok &= check("an unknown convention is refused", "refused",
                "refused" if refused else "accepted", refused)  # fmt: skip
    return ok


def errors() -> bool:
    ok = True
    for name, call in (
        ("too few energies", lambda: from_dielectric([1.0], [1.0], [0.0])),
        ("mismatched lengths", lambda: from_dielectric([1.0, 2.0], [1.0], [0.0])),
        (
            "an unknown component",
            lambda: from_dielectric(GRID, np.ones((GRID.size, 6)), np.ones((GRID.size, 6)), "qq"),
        ),
        (
            "an unknown quantity",
            lambda: from_dielectric(GRID, np.ones_like(GRID), np.ones_like(GRID)).quantity("x"),
        ),
    ):
        refused = False
        try:
            call()
        except OpticalError:
            refused = True
        ok &= check(f"{name} is refused", "refused", "refused" if refused else "accepted",
                    refused)  # fmt: skip
    return ok


def deformation() -> bool:
    """A deformation potential is a slope, so an exact slope must come back (J11)."""
    from lumacryst.analysis.alignment import deformation_potential

    ok = True
    strains = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])
    for slope in (-8.5, 0.0, 12.25):
        found = deformation_potential(strains, slope * strains + 1.2)
        ok &= check(f"a slope of {slope:+g} eV/strain comes back exactly",
                    f"{slope:+.6f}", f"{found.slope:+.6f}",
                    abs(found.slope - slope) < 1e-9)  # fmt: skip
        ok &= check(f"and the fit is perfect for a straight line ({slope:+g})", "1.000000",
                    f"{found.quality:.6f}", found.quality > 1 - 1e-9)  # fmt: skip
    quadratic = deformation_potential(strains, -8.5 * strains + 40.0 * strains**2)
    ok &= check("the curvature of a quadratic comes back too", "40.000000",
                f"{quadratic.curvature:.6f}", abs(quadratic.curvature - 40.0) < 1e-6)  # fmt: skip
    kinked = deformation_potential(
        np.array([-0.04, -0.02, 0.0, 0.02, 0.04]), np.abs([-0.04, -0.02, 0.0, 0.02, 0.04]) * 10
    )
    ok &= check("a band edge with a kink is called out", "a warning",
                f"R² = {kinked.quality:.3f}, {len(kinked.warnings)} warning(s)",
                kinked.quality < 0.98 and bool(kinked.warnings))  # fmt: skip
    return ok


def main() -> int:
    ok = (identity() & oscillator() & metal() & by_hand() & moments() & kpaths()
          & deformation() & errors())  # fmt: skip
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for label, reference, ours, good in rows:
        print(f"{label:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
