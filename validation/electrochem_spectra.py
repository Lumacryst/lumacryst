"""Validation of surface electrochemistry (D25, D26, D27) and of spectra (H12, H13, H14).

Each against something known without the code under test:

* hydrogen electrode: formation energies written out reaction by reaction; the shift
  with potential, one electron at a time; the four oxygen steps adding up to 4.92 eV
  whatever the surface; a catalyst with four equal steps having no overpotential;
* surface Pourbaix: boundaries that are differences of formation energies; the same
  diagram found by trying every surface at every potential; 59.16 mV per pH at 25 °C;
* volcano: with ΔG_OOH = ΔG_OH + 3.2 eV the least overpotential for oxygen evolution
  is (3.2 − 2.46)/2 = 0.37 V (Man et al. 2011) and the best limiting potential for
  reduction (4.92 − 3.2)/2 = 0.86 V; the scaling recovered from data that obey it;
* G(r): the neighbour distances and counts of fcc; the straight line −4·π·n0·r below
  the first neighbour; pair weights of rock salt from atomic numbers and from tabulated
  neutron scattering lengths; broadening that widens peaks without changing areas;
* EXAFS shells: fcc and rock-salt shells; the spread of a bond length when every atom
  is displaced at random, 2·s² for a displacement s per direction;
* infrared: Z²/μ for two ions and nothing for the acoustic modes; the sum rule over a
  full set of modes, Σ I = Σ_a |Z*_a|²/m_a; VASP's units from the SI constants.

Run:  python validation/electrochem_spectra.py
"""

from __future__ import annotations

import sys

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


SLAB, WATER, H2 = -100.0, -14.22, -6.80
ENERGIES = {"OH": (-110.652, 1, 1, 0.35), "O": (-105.871, 1, 0, 0.05),
            "OOH": (-115.123, 2, 1, 0.40), "H": (-103.598, 0, 1, 0.24)}  # fmt: skip


def electrode(potential: float = 0.0):
    from lumacryst.analysis import electrochemistry as ec

    species = [ec.Adsorbate(k, *v) for k, v in ENERGIES.items()]
    return ec.hydrogen_electrode(species, SLAB, WATER, H2, potential)


# ------------------------------------------------------------------ D25
def electrode_checks() -> bool:
    from lumacryst.analysis import electrochemistry as ec

    r = electrode()
    ours = {row.label: row.at_zero for row in r.rows}
    e = {k: v[0] + v[3] for k, v in ENERGIES.items()}
    by_hand = {
        "OH": e["OH"] + 0.5 * H2 - SLAB - WATER,  # * + H2O → *OH + ½H2
        "O": e["O"] + H2 - SLAB - WATER,  # * + H2O → *O + H2
        "OOH": e["OOH"] + 1.5 * H2 - SLAB - 2 * WATER,  # * + 2H2O → *OOH + 3/2 H2
        "H": e["H"] - SLAB - 0.5 * H2,  # * + ½H2 → *H
    }
    ok = check(
        "formation from water, reaction by reaction (eV)",
        "  ".join(f"{k} {v:+.3f}" for k, v in by_hand.items()),
        "  ".join(f"{k} {ours[k]:+.3f}" for k in by_hand),
        all(abs(ours[k] - by_hand[k]) < 1e-9 for k in by_hand),
    )
    u = 0.7
    shifted = {row.label: row.at_potential for row in electrode(u).rows}
    electrons = {"OH": 1, "O": 2, "OOH": 3, "H": -1}
    ok &= check(
        f"at {u} V each electron given up is worth −{u} eV",
        "  ".join(f"{k} {by_hand[k] - n * u:+.3f}" for k, n in electrons.items()),
        "  ".join(f"{k} {shifted[k]:+.3f}" for k in electrons),
        all(abs(shifted[k] - by_hand[k] + n * u) < 1e-9 for k, n in electrons.items()),
    )
    steps = r.oxygen["steps"]
    ok &= check(
        "the four oxygen steps add up to 4 × 1.23 eV",
        "4.920",
        f"{sum(steps):.3f}",
        abs(sum(steps) - 4.92) < 1e-9,
    )
    hand_steps = [by_hand["OH"], by_hand["O"] - by_hand["OH"], by_hand["OOH"] - by_hand["O"],
                  4.92 - by_hand["OOH"]]  # fmt: skip
    ok &= check(
        "overpotentials: largest step − 1.23 (evolution), 1.23 − smallest (reduction)",
        f"{max(hand_steps) - 1.23:.3f}, {1.23 - min(hand_steps):.3f} V",
        f"{r.oxygen['oer_overpotential']:.3f}, {r.oxygen['orr_overpotential']:.3f} V",
        abs(r.oxygen["oer_overpotential"] - max(hand_steps) + 1.23) < 1e-9
        and abs(r.oxygen["orr_overpotential"] - 1.23 + min(hand_steps)) < 1e-9,
    )
    ideal = ec.oxygen_steps(1.23, 2.46, 3.69)
    ok &= check(
        "a catalyst with four steps of 1.23 eV has no overpotential either way",
        "0.000, 0.000 V",
        f"{ideal['oer_overpotential']:.3f}, {ideal['orr_overpotential']:.3f} V",
        abs(ideal["oer_overpotential"]) < 1e-9 and abs(ideal["orr_overpotential"]) < 1e-9,
    )
    parsed = ec.parse_adsorbates("# comment\nOH -110.652 1 1 0.35\nO, -105.871, 1, 0\n")
    ok &= check(
        "the table is read with or without commas and a correction",
        "OH (1 e⁻, +0.35), O (2 e⁻, +0.00)",
        ", ".join(f"{a.label} ({a.electrons:g} e⁻, {a.correction:+.2f})" for a in parsed),
        [(a.label, a.electrons, a.correction) for a in parsed] == [("OH", 1, 0.35), ("O", 2, 0.0)],
    )
    return ok


# ------------------------------------------------------------------ D26
def pourbaix_checks() -> bool:
    from lumacryst.analysis import electrochemistry as ec

    r = electrode()
    g = {row.label: row.at_zero for row in r.rows}
    p = ec.surface_pourbaix(ec.pourbaix_rows(r))
    hand = [-g["H"], g["OH"], g["O"] - g["OH"], g["OOH"] - g["O"]]
    ours = [t[0] for t in p.transitions]
    ok = check(
        "boundaries are differences of formation energies (V, RHE)",
        "  ".join(f"{v:+.3f}" for v in hand),
        "  ".join(f"{v:+.3f}" for v in ours),
        len(ours) == 4 and np.allclose(ours, hand, atol=1e-9),
    )
    order = [p.labels[k] for _lo, _hi, k in p.stable]
    ok &= check(
        "order with rising potential: most reduced to most oxidised",
        "H, clean, OH, O, OOH",
        ", ".join(order),
        order == ["H", "clean", "OH", "O", "OOH"],
    )
    # the same by trying every surface at every potential
    u = np.linspace(-1.0, 3.0, 4001)
    n = {"clean": 0, "OH": 1, "O": 2, "OOH": 3, "H": -1}
    free = {"clean": 0.0, **g}
    names = list(n)
    table = np.array([[free[k] - n[k] * v for k in names] for v in u])
    brute = [names[k] for k in table.argmin(axis=1)]
    mine = [p.labels[k] for k in p.stable_at(u)]
    wrong = sum(a != b for a, b in zip(brute, mine, strict=True))
    ok &= check(
        "the same as trying every surface at 4001 potentials",
        "0 differences",
        f"{wrong} differences",
        wrong <= 4,  # a grid point may sit on a boundary
    )
    ok &= check(
        "slope of every boundary at 25 °C (ln 10 · kT/e)",
        "59.16 mV per pH",
        f"{1000 * p.slope:.2f} mV per pH",
        abs(1000 * p.slope - 59.16) < 0.01,
    )
    at7 = p.stable_at(np.array([g["OH"] - 7 * p.slope - 0.01, g["OH"] - 7 * p.slope + 0.01]), 7.0)
    ok &= check(
        "at pH 7 the clean/OH boundary sits 7 × 59.16 mV lower (V, SHE)",
        "clean just below, OH just above",
        " then ".join(p.labels[k] for k in at7),
        [p.labels[k] for k in at7] == ["clean", "OH"],
    )
    hidden = ec.surface_pourbaix([("clean", 0, 0.0), ("OH", 1, 2.0), ("O", 2, 2.5)])
    ok &= check(
        "a surface that is never the lowest is left out (OH above the clean–O line)",
        "clean, O with the boundary at 1.250 V",
        ", ".join(hidden.labels[k] for _a, _b, k in hidden.stable)
        + f" with the boundary at {hidden.transitions[0][0]:.3f} V",
        [hidden.labels[k] for _a, _b, k in hidden.stable] == ["clean", "O"]
        and abs(hidden.transitions[0][0] - 1.25) < 1e-9,
    )
    return ok


# ------------------------------------------------------------------ D27
def volcano_checks() -> bool:
    from lumacryst.analysis import electrochemistry as ec

    x, y = ec.volcano_top("oer")
    ok = check(
        "oxygen evolution: least overpotential the 3.2 eV scaling allows",
        "0.37 V at ΔG_O − ΔG_OH = 1.60 eV (Man 2011)",
        f"{y:.2f} V at {x:.2f} eV",
        abs(y - 0.37) < 1e-9 and abs(x - 1.6) < 1e-9,
    )
    x, y = ec.volcano_top("orr")
    ok &= check(
        "oxygen reduction: best limiting potential, (4.92 − 3.2)/2",
        "0.86 V at ΔG_OH = 0.86 eV",
        f"{y:.2f} V at {x:.2f} eV",
        abs(y - 0.86) < 1e-9 and abs(x - 0.86) < 1e-9,
    )
    grid = np.linspace(-1, 4, 5001)
    for reaction, better in (("orr", np.argmax), ("oer", np.argmin), ("her", np.argmax)):
        line = ec.volcano_line(reaction, grid)
        top = ec.volcano_top(reaction)
        k = better(line)
        ok &= check(
            f"{reaction}: the top is the best point of the line",
            f"{top[0]:.3f}, {top[1]:.3f}",
            f"{grid[k]:.3f}, {line[k]:.3f}",
            abs(grid[k] - top[0]) < 2e-3 and abs(line[k] - top[1]) < 2e-3,
        )
    oh = np.array([0.2, 0.6, 1.0, 1.4])
    catalysts = [(f"c{k}", v, 2 * v, v + 3.05) for k, v in enumerate(oh)]
    v = ec.volcano("orr", catalysts)
    slope, intercept, rms = v.fitted
    ok &= check(
        "the scaling in data built with ΔG_OOH = ΔG_OH + 3.05 eV",
        "slope 1.00, intercept 3.05 eV",
        f"slope {slope:.2f}, intercept {intercept:.2f} eV",
        abs(slope - 1) < 1e-9 and abs(intercept - 3.05) < 1e-9 and rms < 1e-9,
    )
    own = [p.own for p in v.points]
    hand = [ec.oxygen_steps(a, 2 * a, a + 3.05)["orr_limiting"] for a in oh]
    ok &= check(
        "each catalyst's own limiting potential is its smallest step",
        "  ".join(f"{h:.2f}" for h in hand),
        "  ".join(f"{o:.2f}" for o in own),
        np.allclose(own, hand),
    )
    return ok


# ------------------------------------------------------------------ H12
def pdf_checks() -> bool:
    from ase.build import bulk

    from lumacryst.analysis import spectra as sp

    a = 3.61
    cu = bulk("Cu", a=a, cubic=True) * (4, 4, 4)
    p = sp.pair_distribution([cu], rmax=7.0, width=0.05)
    hand = [a / np.sqrt(2), a, a * np.sqrt(1.5), a * np.sqrt(2)]
    ours = [r for r, _g in p.peaks(4)]
    ok = check(
        "fcc: peaks of G(r) at a/√2, a, a√(3/2), a√2 (Å)",
        "  ".join(f"{v:.3f}" for v in hand),
        "  ".join(f"{v:.3f}" for v in ours),
        np.allclose(ours, hand, atol=0.011),
    )
    counts = [p.coordination(2.2, 3.0), p.coordination(3.2, 4.0), p.coordination(4.05, 4.75)]
    ok &= check(
        "areas under R(r): neighbours in the first three shells",
        "12, 6, 24",
        ", ".join(f"{c:.2f}" for c in counts),
        np.allclose(counts, [12, 6, 24], atol=0.05),
    )
    low = (p.r > 0.3) & (p.r < 2.0)
    off = np.abs(p.reduced[low] + 4 * np.pi * (4 / a**3) * p.r[low]).max()
    ok &= check(
        "below the first neighbour G(r) = −4·π·n0·r, n0 = 4/a³",
        "0 off the line",
        f"{off:.1e} off the line",
        off < 1e-9,
    )
    wide = sp.pair_distribution([cu], rmax=7.0, width=0.12)
    first = (p.r > 2.0) & (p.r < 3.1)

    def spread(result):
        weight = result.radial[first] / result.r[first] ** 2  # back to g(r)
        mean = (weight * result.r[first]).sum() / weight.sum()
        return np.sqrt((weight * (result.r[first] - mean) ** 2).sum() / weight.sum())

    ok &= check(
        "broadening 0.05 and 0.12 Å: width of the first peak, its area unchanged",
        "0.050, 0.120 Å; 12 neighbours",
        f"{spread(p):.3f}, {spread(wide):.3f} Å; {wide.coordination(2.0, 3.1):.2f} neighbours",
        abs(spread(p) - 0.05) < 0.006
        and abs(spread(wide) - 0.12) < 0.006
        and abs(wide.coordination(2.0, 3.1) - 12) < 0.05,
    )
    nacl = bulk("NaCl", "rocksalt", a=5.64, cubic=True) * (3, 3, 3)
    for kind, (b_na, b_cl) in (("xray", (11.0, 17.0)), ("neutron", (3.63, 9.577))):
        mean = 0.5 * (b_na + b_cl)
        hand_w = {"Na-Na": 0.25 * b_na**2 / mean**2, "Cl-Cl": 0.25 * b_cl**2 / mean**2,
                  "Na-Cl": 0.5 * b_na * b_cl / mean**2}  # fmt: skip
        q = sp.pair_distribution([nacl], rmax=6.0, weighting=kind)
        got = {("Na-Cl" if set(k.split("-")) == {"Na", "Cl"} else k): v
               for k, v in q.weights.items()}  # fmt: skip
        ok &= check(
            f"rock salt, {kind}: share of Na–Na, Na–Cl, Cl–Cl",
            "  ".join(f"{hand_w[k]:.4f}" for k in ("Na-Na", "Na-Cl", "Cl-Cl")),
            "  ".join(f"{got[k]:.4f}" for k in ("Na-Na", "Na-Cl", "Cl-Cl")),
            all(abs(got[k] - hand_w[k]) < 2e-3 for k in hand_w)
            and abs(sum(got.values()) - 1) < 1e-12,
        )
    scale, rw = sp.compare(p, p.r[::3], 2.5 * p.reduced[::3])
    ok &= check(
        "a 'measured' curve that is 2.5 × the calculated one",
        "scale 2.500, R_w 0.0 %",
        f"scale {scale:.3f}, R_w {100 * rw:.1f} %",
        abs(scale - 2.5) < 1e-6 and rw < 1e-6,
    )
    return ok


# ------------------------------------------------------------------ H13
def exafs_checks() -> bool:
    from ase.build import bulk

    from lumacryst.analysis import spectra as sp

    a = 3.61
    cu = bulk("Cu", a=a, cubic=True) * (5, 5, 5)
    s = sp.exafs_shells([cu], "Cu", 5.3).shells
    ok = check(
        "fcc shells: N at R",
        "12 at 2.553, 6 at 3.610, 24 at 4.421, 12 at 5.105",
        ", ".join(f"{x.count:g} at {x.distance:.3f}" for x in s),
        [round(x.count) for x in s] == [12, 6, 24, 12]
        and np.allclose([x.distance for x in s], a * np.sqrt([0.5, 1, 1.5, 2]), atol=1e-6),
    )
    b = 5.64
    nacl = bulk("NaCl", "rocksalt", a=b, cubic=True) * (3, 3, 3)
    s = sp.exafs_shells([nacl], "Na", 5.0).shells
    ok &= check(
        "rock salt round Na: 6 Cl at a/2, 12 Na at a/√2, 8 Cl at a√3/2",
        f"Cl 6 {b / 2:.3f}, Na 12 {b / np.sqrt(2):.3f}, Cl 8 {b * np.sqrt(3) / 2:.3f}",
        ", ".join(f"{x.element} {x.count:g} {x.distance:.3f}" for x in s),
        [(x.element, round(x.count)) for x in s] == [("Cl", 6), ("Na", 12), ("Cl", 8)]
        and np.allclose([x.distance for x in s], [b / 2, b / np.sqrt(2), b * np.sqrt(3) / 2]),
    )
    rng = np.random.default_rng(7)
    sigma = 0.05
    frames = []
    for _ in range(4):
        shaken = cu.copy()
        shaken.positions += rng.normal(0, sigma, shaken.positions.shape)
        frames.append(shaken)
    first = sp.exafs_shells(frames, "Cu", 3.1).shells[0]
    # along the bond the two atoms' displacements add: 2·s²; across it they lengthen the
    # bond a little, by s²·2/R, which adds almost nothing to the spread
    ok &= check(
        f"every atom displaced by {sigma} Å per direction: σ² of the bond = 2·s²",
        f"N 12, σ² {2 * sigma**2:.5f} Å²",
        f"N {first.count:.2f}, σ² {first.spread:.5f} Å²",
        abs(first.count - 12) < 1e-9 and abs(first.spread / (2 * sigma**2) - 1) < 0.04,
    )
    text = sp.feff_input(bulk("Cu", a=a, cubic=True), 0, 4.0)
    atoms = text.split("ATOMS")[1].strip().splitlines()
    listed = [line.split() for line in atoms if line.strip() and not line.startswith(("*", "END"))]
    ok &= check(
        "FEFF input, 4 Å round one Cu: the absorber and its 12 + 6 neighbours",
        "19 atoms, the absorber first with potential 0, K edge",
        f"{len(listed)} atoms, first potential {listed[0][3]}, "
        f"{'K edge' if 'EDGE K' in text else 'no edge'}",
        len(listed) == 19 and listed[0][3] == "0" and "EDGE K" in text,
    )
    return ok


# ------------------------------------------------------------------ H14
def infrared_checks() -> bool:
    from lumacryst.analysis import spectra as sp

    z = 1.1
    m = np.array([22.99, 35.45])
    born = np.array([np.eye(3) * z, -np.eye(3) * z])
    reduced = m[0] * m[1] / m.sum()
    modes = []
    for axis in range(3):
        optical = np.zeros((2, 3))
        optical[0, axis], optical[1, axis] = np.sqrt(m[1] / m.sum()), -np.sqrt(m[0] / m.sum())
        acoustic = np.zeros((2, 3))
        acoustic[0, axis], acoustic[1, axis] = np.sqrt(m[0] / m.sum()), np.sqrt(m[1] / m.sum())
        modes += [optical, acoustic]
    r = sp.infrared(born, np.array(modes), m, np.array([170.0, 0.0] * 3))
    ok = check(
        "two ions ±Z: the optical mode has Z²/μ, the acoustic none (e²/amu)",
        f"{z * z / reduced:.5f}, 0",
        f"{r.intensities[0]:.5f}, {r.intensities[1]:.1e}",
        np.allclose(r.intensities[::2], z * z / reduced)
        and np.abs(r.intensities[1::2]).max() < 1e-12,
    )
    rng = np.random.default_rng(3)
    n = 5
    charges = rng.normal(0, 1.5, (n, 3, 3))
    charges -= charges.mean(axis=0)  # neutral
    masses = rng.uniform(1, 60, n)
    basis, _ = np.linalg.qr(rng.normal(size=(3 * n, 3 * n)))
    vectors = basis.T.reshape(3 * n, n, 3)
    full = sp.infrared(charges, vectors, masses, np.linspace(50, 900, 3 * n))
    rule = sum((charges[a] ** 2).sum() / masses[a] for a in range(n))
    ok &= check(
        "sum rule over a full set of modes: Σ I = Σ_a |Z*_a|²/m_a",
        f"{rule:.6f}",
        f"{full.intensities.sum():.6f}",
        abs(full.intensities.sum() / rule - 1) < 1e-10,
    )
    loops = []
    for k in range(3 * n):
        dipole = np.zeros(3)
        for a in range(n):
            for i in range(3):
                for j in range(3):
                    dipole[i] += charges[a, i, j] * vectors[k, a, j] / np.sqrt(masses[a])
        loops.append((dipole**2).sum())
    ok &= check(
        "each mode against the formula written as plain loops",
        "largest difference 0",
        f"largest difference {np.abs(np.array(loops) - full.intensities).max():.1e}",
        np.allclose(loops, full.intensities, rtol=1e-12, atol=1e-14),
    )
    doubled = sp.infrared(charges, 3.0 * vectors, masses, np.linspace(50, 900, 3 * n))
    ok &= check(
        "eigenvectors that are not unit length give the same intensities",
        "unchanged",
        "unchanged" if np.allclose(doubled.intensities, full.intensities) else "changed",
        np.allclose(doubled.intensities, full.intensities),
    )
    x, y = full.curve(width=8.0, points=40000)
    area = float(np.trapezoid(y, x))
    ok &= check(
        "the drawn curve holds the intensity (Lorentzians, less their far tails)",
        f"{full.intensities.sum():.3f}",
        f"{area:.3f}",
        0.97 < area / full.intensities.sum() <= 1.0,
    )
    ev, amu, c = 1.602176634e-19, 1.66053906660e-27, 299792458.0
    unit = np.sqrt(ev / 1e-20 / amu) / (2 * np.pi * c) / 100.0
    w = sp.vasp_wavenumbers([-1.0, -0.25, 0.04])
    ok &= check(
        "VASP's eigenvalues (eV/Å²/amu, sign reversed) as wavenumbers, from SI constants",
        f"{unit:.2f}, {unit / 2:.2f}, {-0.2 * unit:.2f} cm⁻¹",
        ", ".join(f"{v:.2f}" for v in w) + " cm⁻¹",
        np.allclose(w, [unit, unit / 2, -0.2 * unit], rtol=1e-5),
    )
    lopsided = sp.infrared(born + 0.2 * np.eye(3), np.array(modes), m, np.array([170.0, 0.0] * 3))
    ok &= check(
        "charges that do not add up to zero are reported",
        "a note",
        "a note" if lopsided.notes else "nothing",
        bool(lopsided.notes),
    )
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = electrode_checks()
    ok &= pourbaix_checks()
    ok &= volcano_checks()
    ok &= pdf_checks()
    ok &= exafs_checks()
    ok &= infrared_checks()
    w = max(len(r[0]) for r in rows)
    for name, reference, ours, good in rows:
        print(f"{name:<{w}}  {reference:<50}  {ours:<50}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
