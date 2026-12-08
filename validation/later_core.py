"""Validation of core-shell models (B35), space-group settings (C06), and Berry
curvature and spin texture (J09).

Each against something known without the code under test:

* shells: counts, charge and mass are conserved; a displaced shell's dipole is its
  charge times its offset; shells wrapped away from their cores come back; the
  LAMMPS file is read back line by line (types, bonds, CS-Info, total charge);
* settings: every tabulated setting of five crystals is reached, confirmed by
  comparing the operations of the result with spglib's table for that setting, and
  the crystal is the same one (pymatgen's StructureMatcher, which shares nothing
  with this code); Pnma to Pbnm permutes the cell lengths as the name says; diamond's
  two origins differ by (1/8, 1/8, 1/8); hexagonal and rhombohedral corundum hold 30
  and 10 atoms; typed transformations round-trip;
* Berry curvature: for a two-band model H = d(k)·sigma the curvature has the closed
  form (1/2) d·(dx d × dy d)/|d|³, which is compared point by point; Chern numbers of
  the Qi-Wu-Zhang model (0, ±1 with the mass) and of Haldane's model (±1 inside the
  lobes |M| < 3√3 t2 sin φ, 0 outside, sign with φ); the integral of the Kubo
  curvature equals 2π times the link-variable Chern number, two methods that share
  only the Hamiltonian; the massive Dirac cone carries half a quantum;
* spin texture: the Rashba model, where the spin is known exactly: perpendicular to
  k, of length 1, opposite in the two branches, winding once round the origin; and a
  PROCAR written in VASP's layout from that model and read back.

Run:  python validation/later_core.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, good: bool) -> bool:
    rows.append((name, reference, ours, bool(good)))
    return bool(good)


# ------------------------------------------------------------------ B35
def shell_checks() -> bool:
    from ase.build import bulk

    from lumacryst.builders import coreshell as cs

    ok = True
    mgo = bulk("MgO", "rocksalt", a=4.212, cubic=True) * (2, 2, 2)
    mgo.set_initial_charges([2.0 if s == "Mg" else -2.0 for s in mgo.get_chemical_symbols()])
    mass = mgo.get_masses().sum()
    out, report = cs.add_shells(mgo, ["O"], {"O": -2.86}, 0.1)
    n_o = mgo.get_chemical_symbols().count("O")
    ok &= check("shells on the oxygens of MgO (64 atoms)", f"{n_o} shells, {64 + n_o} particles",
                f"{report.shells} shells, {len(out)} particles",
                report.shells == n_o == report.cores and len(out) == 64 + n_o)  # fmt: skip
    q = out.get_initial_charges()
    shell = cs.shell_mask(out)
    ok &= check("... charges: shell −2.86, core +0.86, cell neutral", "−2.86, +0.86, 0",
                f"{q[shell].mean():.2f}, {q[~shell & (cs.pair_ids(out) > 0)].mean():+.2f}, "
                f"{q.sum():+.1e}",
                np.allclose(q[shell], -2.86) and abs(q.sum()) < 1e-9
                and np.allclose(q[~shell & (cs.pair_ids(out) > 0)], 0.86))  # fmt: skip
    ok &= check("... mass conserved, a tenth of each oxygen in its shell",
                f"{mass:.4f} u, shell {15.999 * 0.1:.4f} u",
                f"{out.get_masses().sum():.4f} u, shell {out.get_masses()[shell].mean():.4f} u",
                abs(out.get_masses().sum() - mass) < 1e-9
                and np.allclose(out.get_masses()[shell], 15.999 * 0.1, atol=1e-3))  # fmt: skip
    moved = out.copy()
    offset = np.array([0.05, -0.02, 0.03])
    moved.positions[shell] += offset
    dipole = cs.report(moved).dipole
    ok &= check("... every shell moved by (0.05, −0.02, 0.03) Å: dipole = q × offset × N",
                np.array2string(-2.86 * n_o * offset, precision=4),
                np.array2string(np.array(dipole), precision=4),
                np.allclose(dipole, -2.86 * n_o * offset))  # fmt: skip
    # wrap the shells away from their cores, forget the pairing, and bind again
    lost = moved.copy()
    lost.positions[shell] += lost.cell.array[0] - lost.cell.array[2]
    lost.set_array("cs_id", np.where(shell, 0, cs.pair_ids(lost)))
    rng = np.random.default_rng(1)
    order = rng.permutation(len(lost))
    lost = lost[order]
    _bound, r2 = cs.bind_shells(lost)
    ok &= check("... shells a lattice vector away, unpaired and shuffled: bound again",
                f"{n_o} pairs, each {np.linalg.norm(offset):.4f} Å apart",
                f"{r2.cores} pairs, largest {r2.largest:.4f} Å",
                r2.cores == n_o and abs(r2.largest - np.linalg.norm(offset)) < 1e-9
                and np.allclose(r2.dipole, dipole))  # fmt: skip
    bare = moved.copy()
    for name in ("shell", "cs_id"):
        del bare.arrays[name]
    guessed, r3 = cs.guess_shells(bare)
    ok &= check("... labels deleted: shells found from the short distances alone",
                f"{n_o} shells, the later atom of each pair",
                f"{r3.shells} shells", r3.shells == n_o
                and (cs.shell_mask(guessed) == shell).all())  # fmt: skip
    back, _r4 = cs.remove_shells(out)
    ok &= check("... shells removed: the structure and its charges as they were",
                "64 atoms, O at −2, masses restored",
                f"{len(back)} atoms, O at {back.get_initial_charges()[back.numbers == 8].mean():g}",
                len(back) == 64 and np.allclose(back.get_initial_charges(),
                                                mgo.get_initial_charges())
                and np.allclose(back.get_masses(), mgo.get_masses())
                and "shell" not in back.arrays)  # fmt: skip
    text = cs.lammps_data(moved)
    sections: dict[str, list[list[str]]] = {}
    name = None
    for line in text.splitlines():
        words = line.split("#")[0].split()
        if len(words) == 1 and words[0] in ("Masses", "Atoms", "Bonds", "CS-Info"):
            name = words[0]
            sections[name] = []
        elif name and words:
            sections[name].append(words)
    atoms_rows = sections["Atoms"]
    bonds = sections["Bonds"]
    info = {int(a): int(b) for a, b in sections["CS-Info"]}
    paired = all(info[int(b[2])] == info[int(b[3])] for b in bonds)
    total = sum(float(a[3]) for a in atoms_rows)
    ok &= check("LAMMPS core-shell file read back",
                f"{len(moved)} atoms, 3 types (Mg, O core, O shell), {n_o} bonds whose two "
                "atoms share a CS-Info number, charge 0",
                f"{len(atoms_rows)} atoms, {len(sections['Masses'])} types, {len(bonds)} bonds, "
                f"paired {paired}, charge {total:+.1e}",
                len(atoms_rows) == len(moved) and len(sections["Masses"]) == 3
                and len(bonds) == n_o and paired and abs(total) < 1e-6
                and len(set(info.values())) == len(moved) - n_o)  # fmt: skip
    gulp = cs.gulp_input(moved)
    ok &= check("GULP input", f"{64} core lines, {n_o} shel lines",
                f"{gulp.count(' core ')} core, {gulp.count(' shel ')} shel",
                gulp.count(" core ") == 64 and gulp.count(" shel ") == n_o)  # fmt: skip
    return ok


# ------------------------------------------------------------------ C06
def crystals():
    from ase.build import bulk
    from ase.spacegroup import crystal

    perovskite = crystal(["Ca", "Ti", "O", "O"],
                         [(0.0065, 0.25, 0.9643), (0, 0, 0.5), (0.4714, 0.25, 0.0711),
                          (0.2896, 0.0389, 0.7106)], spacegroup=62,
                         cellpar=[5.44, 7.64, 5.38, 90, 90, 90])  # fmt: skip
    corundum = crystal(["Al", "O"], [(0, 0, 0.352), (0.306, 0, 0.25)], spacegroup=167,
                       cellpar=[4.76, 4.76, 12.99, 90, 90, 120])  # fmt: skip
    monoclinic = crystal(["Zr", "O", "O"],
                         [(0.2754, 0.0395, 0.2083), (0.0700, 0.3317, 0.3447),
                          (0.4496, 0.7569, 0.4792)], spacegroup=14,
                         cellpar=[5.15, 5.21, 5.32, 90, 99.2, 90])  # fmt: skip
    anatase = crystal(["Ti", "O"], [(0, 0, 0), (0, 0, 0.2081)], spacegroup=141,
                      cellpar=[3.785, 3.785, 9.514, 90, 90, 90])  # fmt: skip
    return {"Si (Fd-3m)": bulk("Si", "diamond", a=5.431, cubic=True),
            "CaTiO3 (Pnma)": perovskite, "Al2O3 (R-3c)": corundum,
            "ZrO2 (P2_1/c)": monoclinic, "TiO2 anatase (I4_1/amd)": anatase}  # fmt: skip


def setting_checks() -> bool:
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    from lumacryst.builders import settings as st

    ok = True
    matcher = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=0.01, primitive_cell=True,
                               scale=False)  # fmt: skip
    to_pmg = AseAtomsAdaptor.get_structure
    expected = {"Si (Fd-3m)": 2, "CaTiO3 (Pnma)": 6, "Al2O3 (R-3c)": 2, "ZrO2 (P2_1/c)": 9,
                "TiO2 anatase (I4_1/amd)": 2}  # fmt: skip
    for name, atoms in crystals().items():
        found = st.settings(atoms)
        confirmed = same = positive = 0
        for s in found:
            out, _report = st.change_setting(atoms, s.hall_number)
            confirmed += st.identify(out) == s.hall_number
            same += bool(matcher.fit(to_pmg(atoms), to_pmg(out)))
            positive += out.cell.volume > 0 and float(np.linalg.det(out.cell.array)) > 0
        n = len(found)
        ok &= check(f"{name}: every tabulated setting reached",
                    f"{expected[name]} settings; operations equal spglib's table; the same "
                    "crystal; right-handed",
                    f"{n} settings, {confirmed} confirmed, {same} the same crystal",
                    n == expected[name] and confirmed == same == positive == n)  # fmt: skip
    cells = crystals()
    pnma = cells["CaTiO3 (Pnma)"]
    pbnm = next(s for s in st.settings(pnma) if s.choice == "cab")
    out, _report = st.change_setting(pnma, pbnm.hall_number)
    lengths = out.cell.cellpar()[:3]
    ok &= check("CaTiO3 from Pnma to Pbnm (axes c, a, b)",
                "P 21/b 21/n 21/m; cell 5.38, 5.44, 7.64 Å",
                f"{pbnm.symbol}; cell {lengths[0]:.2f}, {lengths[1]:.2f}, {lengths[2]:.2f} Å",
                pbnm.symbol == "P 21/b 21/n 21/m"
                and np.allclose(lengths, [5.38, 5.44, 7.64]))  # fmt: skip
    typed, _ = st.transform(pnma, "c,a,b")
    ok &= check("... the same by typing c,a,b", "identical atoms",
                f"largest difference {np.abs(typed.positions - out.positions).max():.1e} Å",
                np.allclose(typed.positions, out.positions)
                and np.allclose(typed.cell.array, out.cell.array))  # fmt: skip
    silicon = cells["Si (Fd-3m)"]
    second = next(s for s in st.settings(silicon) if s.choice == "2")
    out, _ = st.change_setting(silicon, second.hall_number)
    x = np.sort(np.mod(out.get_scaled_positions(), 0.25).ravel())
    ok &= check("diamond, origin choice 2: every atom at an odd multiple of 1/8",
                "coordinates 1/8 modulo 1/4", f"{x.min():.4f} to {x.max():.4f} modulo 1/4",
                np.allclose(x, 0.125))  # fmt: skip
    corundum = cells["Al2O3 (R-3c)"]
    rhombohedral = next(s for s in st.settings(corundum) if s.choice == "R")
    out, _ = st.change_setting(corundum, rhombohedral.hall_number)
    a, b, c, alpha, beta, gamma = out.cell.cellpar()
    ok &= check("corundum on rhombohedral axes",
                "10 atoms, a third of the volume, a = b = c, alpha = beta = gamma",
                f"{len(out)} atoms, volume ratio {corundum.cell.volume / out.cell.volume:.4f}, "
                f"a {a:.3f} {b:.3f} {c:.3f}, alpha {alpha:.2f} {beta:.2f} {gamma:.2f}",
                len(out) == 10 and abs(corundum.cell.volume / out.cell.volume - 3) < 1e-9
                and np.ptp([a, b, c]) < 1e-6 and np.ptp([alpha, beta, gamma]) < 1e-6)  # fmt: skip
    back, _ = st.change_setting(out, st.settings(corundum)[0].hall_number)
    ok &= check("... and back to hexagonal axes", "30 atoms, the same crystal",
                f"{len(back)} atoms, same {bool(matcher.fit(to_pmg(corundum), to_pmg(back)))}",
                len(back) == 30 and matcher.fit(to_pmg(corundum), to_pmg(back)))  # fmt: skip
    zirconia = cells["ZrO2 (P2_1/c)"]
    unique_c = next(s for s in st.settings(zirconia) if s.choice == "c1")
    out, _ = st.change_setting(zirconia, unique_c.hall_number)
    angles = out.cell.cellpar()[3:]
    ok &= check("monoclinic ZrO2 with the unique axis along c",
                "alpha = beta = 90°, gamma = 99.2° (or its supplement)",
                f"alpha {angles[0]:.2f}, beta {angles[1]:.2f}, gamma {angles[2]:.2f}",
                np.allclose(angles[:2], 90) and min(abs(angles[2] - 99.2),
                                                    abs(angles[2] - 80.8)) < 0.01)  # fmt: skip
    q, p = st.parse_transformation("a-b,a+b,c;0,0,1/4")
    text = st.format_transformation(q, p)
    doubled, _ = st.transform(silicon, "a-b,a+b,c")
    ok &= check("typed axes a-b,a+b,c;0,0,1/4 parsed and written back; a doubled cell filled",
                "a-b,a+b,c;0,0,1/4; 16 atoms", f"{text}; {len(doubled)} atoms",
                text == "a-b,a+b,c;0,0,1/4" and len(doubled) == 16
                and matcher.fit(to_pmg(silicon), to_pmg(doubled)))  # fmt: skip
    refused = []
    for bad in ("b,a,c", "a,b", "1/2a,b,c", "a,b,a+b"):
        try:
            st.transform(silicon, bad)
            refused.append(False)
        except st.SettingError:
            refused.append(True)
    ok &= check("left-handed axes, two axes, a cell that is not the crystal's, flat axes",
                "all refused", f"{sum(refused)} of 4 refused", all(refused))  # fmt: skip
    return ok


# ------------------------------------------------------------------ J09
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]], complex)
SZ = np.array([[1, 0], [0, -1]], complex)
T = 2 * np.pi


def qwz_vector(kx, ky, m):
    return np.array([np.sin(T * kx), np.sin(T * ky), m + np.cos(T * kx) + np.cos(T * ky)])


def qwz(m):
    def h(kx, ky):
        d = qwz_vector(kx, ky, m)
        return d[0] * SX + d[1] * SY + d[2] * SZ

    return h


def haldane(mass, t2, phi, t1=1.0):
    """Haldane's honeycomb model as hoppings on the lattice vectors (a1, a2)."""
    from lumacryst.analysis.berry import TightBinding

    hop: dict[tuple[int, int, int], np.ndarray] = {}

    def add(vector, i, j, value):
        hop.setdefault(vector, np.zeros((2, 2), complex))[i, j] += value

    add((0, 0, 0), 0, 0, mass)
    add((0, 0, 0), 1, 1, -mass)
    for vector in ((0, 0, 0), (-1, 0, 0), (0, -1, 0)):  # A to its three B neighbours
        add(vector, 0, 1, t1)
        add(tuple(-x for x in vector), 1, 0, t1)
    for vector in ((1, 0, 0), (-1, 1, 0), (0, -1, 0)):  # second neighbours, one sense
        add(vector, 0, 0, t2 * np.exp(1j * phi))
        add(tuple(-x for x in vector), 0, 0, t2 * np.exp(-1j * phi))
        add(vector, 1, 1, t2 * np.exp(-1j * phi))
        add(tuple(-x for x in vector), 1, 1, t2 * np.exp(1j * phi))
    return TightBinding(np.array(list(hop)), np.array(list(hop.values())))


def berry_checks() -> bool:
    from lumacryst.analysis import berry as b

    ok = True
    model = b.from_function(qwz(1.0), 2, reach=1)
    rng = np.random.default_rng(3)
    k = np.column_stack([rng.random(40), rng.random(40), np.zeros(40)])
    ours = b.berry_curvature(model, k)[:, 0, 2]
    h = 1e-5
    exact = []
    for kx, ky, _ in k:
        d = qwz_vector(kx, ky, 1.0)
        dx = (qwz_vector(kx + h, ky, 1.0) - qwz_vector(kx - h, ky, 1.0)) / (2 * h)
        dy = (qwz_vector(kx, ky + h, 1.0) - qwz_vector(kx, ky - h, 1.0)) / (2 * h)
        exact.append(0.5 * d @ np.cross(dx, dy) / np.linalg.norm(d) ** 3)
    worst = float(np.abs(ours - np.array(exact)).max())
    ok &= check("two-band model: Kubo curvature of the lower band at 40 random k-points",
                "(1/2) d·(∂x d × ∂y d)/|d|³", f"largest difference {worst:.1e}",
                worst < 1e-6)  # fmt: skip
    both = b.berry_curvature(model, k)[:, :, 2].sum(axis=1)
    ok &= check("... the two bands' curvatures add to zero", "0",
                f"{np.abs(both).max():.1e}", np.abs(both).max() < 1e-9)  # fmt: skip
    found = {}
    for m in (-3.0, -1.0, 1.0, 3.0):
        tb = b.from_function(qwz(m), 2, reach=1)
        found[m] = (b.chern_number(tb, 1, 24), b.curvature_map(tb, 1, 120).integral)
    links = [found[m][0] for m in (-3.0, -1.0, 1.0, 3.0)]
    kubo = [found[m][1] for m in (-3.0, -1.0, 1.0, 3.0)]
    ok &= check(
        "Qi-Wu-Zhang model, m = −3, −1, 1, 3: Chern number of the lower band",
        "0, ∓1, ±1, 0 (opposite for m of opposite sign); Kubo integral the same",
        "links "
        + ", ".join(f"{c:+.3f}" for c in links)
        + "; Kubo "
        + ", ".join(f"{c:+.3f}" for c in kubo),
        abs(links[0]) < 1e-6
        and abs(links[3]) < 1e-6
        and abs(abs(links[1]) - 1) < 1e-6
        and abs(links[1] + links[2]) < 1e-6
        and np.allclose(links, kubo, atol=2e-3),
    )
    edge = 3 * np.sqrt(3) * 0.1 * np.sin(np.pi / 2)
    cases = {"inside, φ = +π/2": haldane(0.5 * edge, 0.1, np.pi / 2),
             "inside, φ = −π/2": haldane(0.5 * edge, 0.1, -np.pi / 2),
             "outside (M = 1.5 × the edge)": haldane(1.5 * edge, 0.1, np.pi / 2),
             "no flux (φ = 0)": haldane(0.2, 0.1, 0.0)}  # fmt: skip
    values = {name: b.chern_number(tb, 1, 48) for name, tb in cases.items()}
    numbers = list(values.values())
    ok &= check("Haldane's model: Chern number inside and outside the lobe |M| < 3√3 t2 sin φ",
                "±1, ∓1, 0, 0", ", ".join(f"{v:+.3f}" for v in numbers),
                abs(abs(numbers[0]) - 1) < 1e-6 and abs(numbers[0] + numbers[1]) < 1e-6
                and abs(numbers[2]) < 1e-6 and abs(numbers[3]) < 1e-6)  # fmt: skip
    tb = cases["inside, φ = +π/2"]
    kubo = b.curvature_map(tb, 1, 150).integral
    ok &= check("... Kubo integral against the link-variable number (150 × 150 k-points)",
                f"{numbers[0]:+.3f}", f"{kubo:+.4f}", abs(kubo - numbers[0]) < 5e-3)  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "haldane_hr.dat"
        b.write_hr(tb, path)
        again = b.read_hr(path)
    kk = rng.random((20, 3))
    ok &= check("Wannier90 hr file written and read back", "the same bands",
                f"largest difference {np.abs(again.bands(kk) - tb.bands(kk)).max():.1e} eV",
                np.allclose(again.bands(kk), tb.bands(kk), atol=1e-8)
                and again.hermitian_error() < 1e-9)  # fmt: skip
    # a square lattice of side 3 Å: curvature in Å², and the quantised Hall conductance
    cell = np.diag([3.0, 3.0, 10.0])
    square = b.curvature_map(b.from_function(qwz(1.0), 2, reach=1), 1, 120, lattice=cell)
    area = float(square.curvature.mean()) * (T / 3.0) ** 2  # mean × zone area = 2π C
    quantum = -b.E2_OVER_HBAR * 1e8 * square.chern * T / (T**2) / 10.0 * (3.0 * 3.0) / 9.0
    ok &= check("curvature in Å² on a 3 Å square lattice: integral over the zone",
                f"2π × {square.chern:+.0f}", f"{area:+.4f}",
                abs(area - T * square.chern) < 2e-2)  # fmt: skip
    ok &= check(
        "... Hall conductivity of a stack of such layers 10 Å apart",
        f"C e²/h per layer = {quantum:+.1f} S/cm (sign by convention)",
        f"{square.hall:+.1f} S/cm",
        abs(square.hall - quantum) < 0.02 * abs(quantum),
    )
    return ok


def rashba(alpha=0.4):
    def h(kx, ky):
        return (-(np.cos(T * kx) + np.cos(T * ky)) * np.eye(2)
                + alpha * (np.sin(T * ky) * SX - np.sin(T * kx) * SY))  # fmt: skip

    return h


def write_procar(path, kpoints, energies, spin, ions=2):
    """A PROCAR in VASP's layout for a spin-orbit run (LORBIT = 11): for every band,
    the table of weights and then the x, y and z spin, by ion and orbital."""
    orbitals = ["s", "py", "pz", "px", "dxy", "dyz", "dz2", "dxz", "x2-y2", "tot"]
    out = ["PROCAR lm decomposed",
           f"# of k-points:{len(kpoints):5d}         # of bands:{energies.shape[1]:5d}"
           f"         # of ions:{ions:5d}", ""]  # fmt: skip
    for ik, k in enumerate(kpoints):
        out += [f" k-point{ik + 1:6d} :   {k[0]:11.8f}{k[1]:11.8f}{k[2]:11.8f}"
                f"     weight = {1 / len(kpoints):.8f}", ""]  # fmt: skip
        for ib in range(energies.shape[1]):
            out += [f"band{ib + 1:6d} # energy{energies[ik, ib]:14.8f} # occ.{1.0 - ib:12.8f}", ""]
            out.append("ion " + " ".join(f"{o:>6s}" for o in orbitals))
            for total in (0.8, *(0.8 * spin[ik, ib])):
                share = [0.7 * total, 0.3 * total]  # two atoms carry the state unequally
                for ion in range(ions):
                    row = [0.0] * 9 + [share[ion]]
                    row[0] = share[ion]
                    out.append(f"{ion + 1:5d} " + " ".join(f"{v:6.3f}" for v in row[:9])
                               + f" {row[9]:.8f}")  # fmt: skip
                out.append("tot   " + " ".join(f"{0.0:6.3f}" for _ in range(9))
                           + f" {total:.8f}")  # fmt: skip
            out.append("")
    Path(path).write_text("\n".join(out) + "\n")


def spin_checks() -> bool:
    from lumacryst.analysis import berry as b

    ok = True
    model = b.from_function(rashba(), 2, reach=1)
    k = b.ring(0.06, 48)
    lower, upper = b.model_texture(model, 1, k), b.model_texture(model, 2, k)
    exact = np.column_stack([np.sin(T * k[:, 1]), -np.sin(T * k[:, 0])])
    exact /= np.linalg.norm(exact, axis=1)[:, None]
    worst = max(float(np.abs(np.abs((lower.spin[:, :2] * exact).sum(axis=1)) - 1).max()),
                float(np.abs(lower.spin + upper.spin).max()))  # fmt: skip
    dot = float(np.abs((lower.spin[:, :2] * k[:, :2]).sum(axis=1)).max() / 0.06)
    ok &= check("Rashba model on a ring round Γ: spin along ±(sin ky, −sin kx), opposite "
                "in the two branches", "exact; |s| = 1; no z component",
                f"largest error {worst:.1e}; |s| {lower.length.min():.6f}; "
                f"sz {np.abs(lower.spin[:, 2]).max():.1e}",
                worst < 1e-9 and abs(lower.length.min() - 1) < 1e-9
                and np.abs(lower.spin[:, 2]).max() < 1e-9)  # fmt: skip
    ok &= check("... perpendicular to k (to first order in k)", "s·k/|k| below 0.01",
                f"{dot:.4f}", dot < 0.01)  # fmt: skip
    turns = (b.winding_number(lower.spin[:, 0], lower.spin[:, 1]),
             b.winding_number(upper.spin[:, 0], upper.spin[:, 1]))  # fmt: skip
    ok &= check("... the spin turns once going round the ring, in both branches", "+1, +1",
                f"{turns[0]:+d}, {turns[1]:+d}", turns == (1, 1))  # fmt: skip
    interleaved = b.spin_expectation(model, k, "interleaved")
    ok &= check("one orbital: the two orderings of the spinors agree", "identical",
                f"{np.abs(interleaved[:, 0] - lower.spin).max():.1e}",
                np.allclose(interleaved[:, 0], lower.spin))  # fmt: skip
    mesh = b.plane_mesh(7, 2, 0.0, shift=0.31)
    energies = model.bands(mesh)
    spins = b.spin_expectation(model, mesh)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "PROCAR"
        write_procar(path, mesh, energies, spins)
        read = b.read_procar_spin(path)
        collinear = Path(folder) / "PROCAR_plain"
        text = path.read_text().split("\n")
        collinear.write_text("\n".join(line for n, line in enumerate(text)
                                       if n < 12 and not line.startswith("tot")))  # fmt: skip
        try:
            b.read_procar_spin(collinear)
            refused = False
        except b.BerryError:
            refused = True
    ok &= check("PROCAR of a spin-orbit run in VASP's layout (49 k-points, 2 bands, 2 atoms)",
                "k-points, energies and 0.8 × the model's spin, added over the atoms",
                f"k {np.abs(read.kpoints - mesh).max():.1e}, E "
                f"{np.abs(read.energies - energies).max():.1e}, spin "
                f"{np.abs(read.spin - 0.8 * spins).max():.1e}",
                np.allclose(read.kpoints, mesh, atol=1e-7)
                and np.allclose(read.energies, energies, atol=1e-7)
                and np.allclose(read.spin, 0.8 * spins, atol=1e-6)
                and read.highest_filled() == 1 and b.plane_of(read.kpoints) == 2)  # fmt: skip
    ok &= check("... a PROCAR without spin tables", "refused, with the INCAR tags to set",
                "refused" if refused else "accepted", refused)  # fmt: skip
    return ok


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = shell_checks()
    ok &= setting_checks()
    ok &= berry_checks()
    ok &= spin_checks()
    width = max(len(r[0]) for r in rows) + 2
    for name, reference, ours, good in rows:
        print(f"{name:<{width}} {reference:<45} {ours:<45} {'ok' if good else 'FAILED'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
