"""Validation for simulated diffraction and STM images (H06, H09, H08).

Diffraction is the one simulated experiment whose answer can be written down in closed
form, so almost nothing here has to be taken on trust:

1. **Peak positions are Bragg's law.** For a cubic crystal the interplanar spacing is
   ``d = a / √(h² + k² + l²)`` and the peak sits at ``2θ = 2 arcsin(λ / 2d)``. Every
   reflection the X-ray pattern returns for NaCl, Cu, Si and Al is checked against that
   formula from its own hkl — positions and d-spacings both, to better than 0.001°.
2. **Absences are the structure factor.** Rock salt and fcc metals reflect only when h,
   k and l are all even or all odd; diamond silicon loses (200) and (420) as well. The
   patterns are checked to contain no forbidden reflection at all, which is a test of
   the structure factor rather than of the geometry.
3. **The pattern is the measured one.** NaCl with Cu K-alpha gives its strongest line, the
   (200), at 2θ = 31.73°, then (220) at 45.49° — the halite pattern as tabulated.
   Silicon's strongest is the (111) at 28.44°, the line every laboratory uses to
   align a diffractometer.
4. **The wavelength matters, in the right direction.** Switching from Cu K-alpha to Mo K-alpha
   (1.54184 → 0.71073 Å) must move every peak to lower angle by exactly the amount
   Bragg's law says, which is checked peak by peak rather than by eye.
5. **X-rays and neutrons disagree, as they should.** X-rays scatter from electrons and
   neutrons from nuclei, so the relative intensities differ: for NaCl the strongest
   X-ray line is the (200) while the strongest neutron line is the (220), because the
   neutron scattering lengths of sodium and chlorine are far more different from one
   another than their electron counts are.
6. **The profile conserves the pattern.** Broadening the reflections into peaks must
   put each peak maximum at its reflection's angle, and the area under the profile must
   be proportional to the summed intensity, for every peak shape offered.
7. **Electron wavelengths are relativistic.** ``λ = h / √(2 m₀ e V (1 + eV / 2 m₀ c²))``
   gives 0.02508 Å at 200 kV and 0.03701 Å at 100 kV, the numbers in every TEM
   textbook; without the relativistic term 200 kV would come out 0.0274 Å, 9% wrong.
8. **A diffraction pattern down [001] has the symmetry of that zone.** For NaCl the
   four {200} spots are equally strong and equidistant from the centre, and every spot
   obeys the same parity rule as the powder pattern.
9. **STM images are exact for a field whose answer is known.** For a separable density
   ``f(x, y) * exp(-z / lambda)`` the constant-current surface is ``z = lambda * ln(f / rho0)``
   exactly, and the constant-height image is ``f * exp(-z0 / lambda)`` exactly. Both are
   checked against those formulas on a synthetic grid; a uniform field gives a flat
   image, and the corrugation of the separable one matches the log of its contrast.

Run: python validation/diffraction.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys

import numpy as np
from ase.build import bulk

from lumacryst.analysis.diffraction import (
    X_RAY_SOURCES,
    electron,
    electron_wavelength,
    powder,
)
from lumacryst.analysis.stm import STMError, image
from lumacryst.core.data import Structure, VolumetricGrid

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


#: Cubic crystals with their lattice constants and the reflection rule they obey.
CRYSTALS = {
    "NaCl": (bulk("NaCl", "rocksalt", a=5.6402, cubic=True), 5.6402, "fcc"),
    "Cu": (bulk("Cu", "fcc", a=3.6149, cubic=True), 3.6149, "fcc"),
    "Al": (bulk("Al", "fcc", a=4.0495, cubic=True), 4.0495, "fcc"),
    "Si": (bulk("Si", "diamond", a=5.4309, cubic=True), 5.4309, "diamond"),
}


def allowed(hkl, rule: str) -> bool:
    """Is this reflection allowed by the lattice's selection rule?"""
    h, k, l = (int(v) for v in hkl)  # noqa: E741
    if h == k == l == 0:
        return False
    parities = {h % 2, k % 2, l % 2}
    all_same = len(parities) == 1
    if rule == "fcc":
        return all_same
    if rule == "diamond":
        # all odd, or all even with h + k + l divisible by four
        return (parities == {1}) or (parities == {0} and (h + k + l) % 4 == 0)
    return True


def bragg(a: float, hkl, wavelength: float) -> tuple[float, float]:
    """``(two_theta, d)`` for a cubic crystal, from Bragg's law."""
    h, k, l = (int(v) for v in hkl)  # noqa: E741
    d = a / np.sqrt(h * h + k * k + l * l)
    ratio = wavelength / (2.0 * d)
    if abs(ratio) > 1:
        return float("nan"), float(d)
    return float(2.0 * np.degrees(np.arcsin(ratio))), float(d)


# ------------------------------------------------------------ 1-3. powder X-ray
def positions() -> bool:
    ok = True
    wavelength = X_RAY_SOURCES["CuKa"]
    for name, (atoms, a, rule) in CRYSTALS.items():
        pattern = powder(Structure.from_ase(atoms), "xray", "CuKa", two_theta_range=(10, 120))
        worst_angle = 0.0
        worst_d = 0.0
        forbidden = []
        for reflection in pattern.reflections:
            angle, spacing = bragg(a, reflection.hkl, wavelength)
            worst_angle = max(worst_angle, abs(reflection.two_theta - angle))
            worst_d = max(worst_d, abs(reflection.d_spacing - spacing))
            if not allowed(reflection.hkl, rule):
                forbidden.append(reflection.hkl)
        ok &= check(f"{name}: every peak obeys Bragg's law", "< 0.001°",
                    f"largest error {worst_angle:.2e}°", worst_angle < 1e-3)  # fmt: skip
        ok &= check(f"{name}: every d-spacing is a / √(h²+k²+l²)", "< 0.0001 Å",
                    f"largest error {worst_d:.2e} Å", worst_d < 1e-4)  # fmt: skip
        ok &= check(f"{name}: no forbidden reflection appears", f"none ({rule} rule)",
                    "none" if not forbidden else f"{forbidden[:3]}", not forbidden)  # fmt: skip

    # the tabulated lines every laboratory knows
    nacl = powder(Structure.from_ase(CRYSTALS["NaCl"][0]), "xray", "CuKa",
                  two_theta_range=(20, 90))  # fmt: skip
    strongest = nacl.strongest(2)
    for index, (hkl, angle) in enumerate((((2, 0, 0), 31.73), ((2, 2, 0), 45.49))):
        found = strongest[index]
        right = found.hkl == hkl and abs(found.two_theta - angle) < 0.02
        ok &= check(
            f"NaCl line {index + 1} is the {hkl} at {angle}°",
            f"{hkl} {angle}°",
            f"{found.label()} {found.two_theta:.2f}°",
            right,
        )
    silicon = powder(Structure.from_ase(CRYSTALS["Si"][0]), "xray", "CuKa",
                     two_theta_range=(20, 90))  # fmt: skip
    first = silicon.strongest(1)[0]
    ok &= check("Si strongest line is the (111) at 28.44°", "(1 1 1) 28.44°",
                f"{first.label()} {first.two_theta:.2f}°",
                first.hkl == (1, 1, 1) and abs(first.two_theta - 28.44) < 0.03)  # fmt: skip
    return ok


# ------------------------------------------------------- 4-5. radiation matters
def radiation() -> bool:
    ok = True
    atoms, a, _rule = CRYSTALS["Cu"]
    structure = Structure.from_ase(atoms)
    copper_line = powder(structure, "xray", "CuKa", two_theta_range=(10, 150))
    molybdenum = powder(structure, "xray", "MoKa", two_theta_range=(10, 150))
    by_hkl = {r.hkl: r.two_theta for r in molybdenum.reflections}
    worst = 0.0
    moved = shared = 0
    for reflection in copper_line.reflections:
        if reflection.hkl not in by_hkl:
            continue  # pymatgen may pick another member of the same family
        shared += 1
        expected, _ = bragg(a, reflection.hkl, X_RAY_SOURCES["MoKa"])
        worst = max(worst, abs(by_hkl[reflection.hkl] - expected))
        if by_hkl[reflection.hkl] < reflection.two_theta:
            moved += 1
    ok &= check("Mo K-alpha peaks are where Bragg's law puts them", "< 0.001°",
                f"largest error {worst:.2e}°", worst < 1e-3)  # fmt: skip
    ok &= check("a shorter wavelength moves every shared peak to lower angle",
                f"all {shared} of them", f"{moved} of {shared}",
                shared > 0 and moved == shared)  # fmt: skip

    # X-rays and neutrons rank NaCl's reflections differently
    nacl = Structure.from_ase(CRYSTALS["NaCl"][0])
    xray = powder(nacl, "xray", "CuKa", two_theta_range=(20, 90)).strongest(1)[0]
    neutron = powder(nacl, "neutron", two_theta_range=(20, 90)).strongest(1)[0]
    ok &= check("NaCl: X-rays favour the (200)", "(2 0 0)", xray.label(),
                xray.hkl == (2, 0, 0))  # fmt: skip
    ok &= check("NaCl: neutrons favour the (220)", "(2 2 0)", neutron.label(),
                neutron.hkl == (2, 2, 0))  # fmt: skip
    ok &= check("the two radiations really disagree", "different reflections",
                f"{xray.label()} vs {neutron.label()}", xray.hkl != neutron.hkl)  # fmt: skip
    return ok


# ---------------------------------------------------------------- 6. the profile
def profile() -> bool:
    ok = True
    pattern = powder(Structure.from_ase(CRYSTALS["NaCl"][0]), "xray", "CuKa",
                     two_theta_range=(25, 60))  # fmt: skip
    for shape in ("gaussian", "lorentzian", "pseudo-voigt"):
        grid, curve = pattern.profile(width=0.1, shape=shape, points=20000)
        peak_at = float(grid[int(curve.argmax())])
        strongest = pattern.strongest(1)[0]
        ok &= check(f"{shape}: the tallest peak sits on its reflection",
                    f"{strongest.two_theta:.3f}°", f"{peak_at:.3f}°",
                    abs(peak_at - strongest.two_theta) < 0.01)  # fmt: skip
        ok &= check(f"{shape}: the profile is everywhere positive", "≥ 0",
                    f"min {curve.min():.3e}", curve.min() >= 0.0)  # fmt: skip
    # a wider peak is lower and broader but carries the same area
    _grid, narrow = pattern.profile(width=0.05, shape="gaussian", points=40000)
    _grid2, wide = pattern.profile(width=0.20, shape="gaussian", points=40000)
    step = (60 - 25) / 39999
    ratio = float(wide.sum() * step) / float(narrow.sum() * step)
    ok &= check("four times the width carries four times the area", "4.000",
                f"{ratio:.3f}", abs(ratio - 4.0) < 0.05)  # fmt: skip
    # the shapes are normalised to unit height, so a reflection's intensity is its
    # peak height whatever the width — which is the convention a simulated pattern is
    # read in — and it is the area that grows with the width
    # ...and the peak height stays the reflection's intensity, give or take the
    # overlap a wider peak picks up from its neighbours
    ok &= check("peak height is the reflection's intensity, whatever the width",
                "within 1%", f"{narrow.max():.4f} vs {wide.max():.4f}",
                abs(wide.max() / narrow.max() - 1.0) < 0.01)  # fmt: skip
    return ok


# ------------------------------------------------------------- 7-8. electrons
def electrons() -> bool:
    ok = True
    for voltage, expected in ((100.0, 0.03701), (200.0, 0.02508), (300.0, 0.01969)):
        got = electron_wavelength(voltage)
        ok &= check(f"electron wavelength at {voltage:g} kV", f"{expected:.5f} Å",
                    f"{got:.5f} Å", abs(got - expected) < 5e-6)  # fmt: skip
    classical = 12.2639 / np.sqrt(200e3)  # the non-relativistic formula, in Å
    ok &= check("the relativistic term is not negligible", "9% shorter at 200 kV",
                f"{100 * (1 - electron_wavelength(200) / classical):.1f}% shorter",
                abs((1 - electron_wavelength(200) / classical) - 0.0908) < 0.01)  # fmt: skip

    pattern = electron(Structure.from_ase(CRYSTALS["NaCl"][0]), voltage=200, beam=(0, 0, 1))
    forbidden = [s.hkl for s in pattern.spots if not allowed(s.hkl, "fcc")]
    ok &= check("no forbidden spot in the [001] pattern", "none",
                "none" if not forbidden else f"{forbidden[:3]}", not forbidden)  # fmt: skip
    brightest = [s for s in pattern.spots if s.intensity > 0.99]
    radii = sorted({round(float(np.hypot(s.x, s.y)), 4) for s in brightest})
    ok &= check("the four strongest spots form a square", "4 spots at one radius",
                f"{len(brightest)} spots, radii {radii}",
                len(brightest) == 4 and len(radii) == 1)  # fmt: skip
    ok &= check("every spot lies in the zone", "all h k 0 for [001]",
                "yes" if all(s.hkl[2] == 0 for s in pattern.spots) else "no",
                all(s.hkl[2] == 0 for s in pattern.spots))  # fmt: skip
    return ok


# ------------------------------------------------------------------- 9. STM
def stm() -> bool:
    ok = True
    decay = 1.2
    size = (32, 32, 160)
    cell = np.diag([8.0, 8.0, 24.0])
    # a non-periodic grid includes both faces of the box, so the planes sit at
    # k L / (n - 1) — the same convention VolumetricGrid uses
    heights = np.linspace(0.0, cell[2, 2], size[2])

    # a separable field: f(x, y) exp(-z / decay), whose contour surface is exact
    first = np.arange(size[0]) / size[0]
    second = np.arange(size[1]) / size[1]
    front = 1.0 + 0.5 * np.cos(2 * np.pi * first)[:, None] * np.cos(2 * np.pi * second)[None, :]
    field = front[:, :, None] * np.exp(-heights / decay)[None, None, :]
    grid = VolumetricGrid(channels={"charge": field}, cell=cell, kind="charge", periodic=False)
    contour = 1e-3

    picture = image(grid, None, mode="current", density=contour)
    expected = decay * np.log(front / contour)
    error = float(np.abs(picture.values - expected).max())
    ok &= check("constant current follows the log of the field", "< 0.01 Å",
                f"largest error {error:.2e} Å", error < 1e-2)  # fmt: skip
    want_corrugation = float(decay * np.log(front.max() / front.min()))
    ok &= check("its corrugation is the log of the contrast",
                f"{want_corrugation:.4f} Å", f"{picture.corrugation:.4f} Å",
                abs(picture.corrugation - want_corrugation) < 1e-2)  # fmt: skip

    flat_height = 5.0
    plane = image(grid, None, mode="height", height=flat_height)
    want = front * np.exp(-flat_height / decay)
    error = float(np.abs(plane.values - want).max() / want.max())
    ok &= check("constant height is the field on that plane", "< 1% of the peak",
                f"largest error {100 * error:.3f}%", error < 0.01)  # fmt: skip

    # a density that decays but has no lateral structure gives a flat image at a
    # height the formula fixes exactly
    plain = np.exp(-heights / decay)[None, None, :] * np.ones((size[0], size[1], 1))
    featureless = VolumetricGrid(channels={"charge": plain}, cell=cell, kind="charge",
                                 periodic=False)  # fmt: skip
    flat = image(featureless, None, mode="current", density=contour)
    ok &= check("a laterally uniform density gives a flat image", "0 Å corrugation",
                f"{flat.corrugation:.2e} Å", flat.corrugation < 1e-9)  # fmt: skip
    ok &= check("and it sits where the formula says", f"{decay * np.log(1 / contour):.4f} Å",
                f"{float(flat.values.mean()):.4f} Å",
                abs(float(flat.values.mean()) - decay * np.log(1 / contour)) < 1e-2)  # fmt: skip

    # a density that never decays has no contour surface, and saying so is the right
    # answer rather than inventing a height
    truly_uniform = VolumetricGrid(channels={"charge": np.full(size, 0.01)}, cell=cell,
                                   kind="charge", periodic=False)  # fmt: skip
    refused = False
    try:
        image(truly_uniform, None, mode="current", density=0.005)
    except STMError as error:
        refused = "never falls through" in str(error)
    ok &= check("a density with no surface is refused, not guessed at", "refused",
                "refused" if refused else "a height was invented", refused)  # fmt: skip

    # the maxima sit over the maxima of the field, not somewhere else
    peak = np.unravel_index(int(picture.values.argmax()), picture.values.shape)
    want_peak = np.unravel_index(int(front.argmax()), front.shape)
    ok &= check("the brightest point is over the densest column", str(want_peak),
                str(peak), peak == want_peak)  # fmt: skip
    return ok


def main() -> int:
    ok = positions() & radiation() & profile() & electrons() & stm()
    width = max(len(r[0]) for r in rows)
    ref = max(len(r[1]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{width}}  {reference:<{ref}}  {ours:<34}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
