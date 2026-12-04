"""Validation for electronic structure (A03, J01-J03) on real VASP output.

Data: tests/data/vasp (from pymatgen's test suite, MIT). Checks:

1. Electron count. The integrated DOS at the Fermi level equals NELECT for
   self-consistent mesh runs (insulator, metal, spin-polarised magnet).
2. DOS array. Summing the DOS bins over the valence window reproduces VASP's own
   integrated DOS over the same window.
3. Band gap. Our gap analysis (from occupations) against pymatgen's
   (BandStructureSymmLine.get_band_gap for the band path; eigenvalue_band_properties
   for meshes): same edges, same gap, same direct/indirect verdict. Where the verdicts
   differ we say why.
4. Physics. Silicon's conduction-band minimum lies on Γ–X at about 85 % of the way to X
   (a textbook feature of Si); the direct gap is at Γ.
6. Effective masses (J04). Exact parabolas give back their mass, at a high-symmetry
   extremum and at one that falls between k-points; a strongly non-parabolic
   (GaAs-like Kane) band converges to its band-edge mass as step² - and is ~20 % too
   heavy at a typical 0.04 Å⁻¹ path spacing; silicon's longitudinal
   electron mass comes out near experiment (0.916 mₑ, Hensel et al., Phys. Rev. 138,
   A225 (1965)).
7. Brillouin zones (C08). For all seven lattice systems the zone volume equals the
   reciprocal-cell volume, Γ is inside, and no high-symmetry point of either standard
   path lies outside the first zone. A written line-mode KPOINTS reads back unchanged.
5. Projections. Element-resolved PDOS never exceeds the total DOS; fat-band weights
   equal VASP's raw projections summed over ions and orbitals, and are at most 1 for
   filled states (PAW projections can exceed 1 for high empty states).
8. Magnetic moments (L04). The site moments we read equal an independent text parse of
   the OUTCAR's last "magnetization (x)" table (and the y and z tables of a
   spin-orbit run), and the cell moment equals its last "number of electron ...
   magnetization" line. VASP's default when MAGMOM is unset (1 μB per atom) is checked
   against the OUTCAR itself: the starting moments we assume sum to the first cell
   magnetization VASP prints. Verdicts: NiO with spin-orbit coupling is a compensated
   antiferromagnet (moments ±1.67 μB along z, Ni d moments of NiO are 1.6-1.9 μB in
   experiment and DFT+U); the isolated Fe atom started magnetic and ended quenched,
   which the order check must flag.

Run: python validation/electronic.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import warnings
from itertools import pairwise
from pathlib import Path

import numpy as np

from lumacryst.io.electronic import read_vasprun

DATA = Path(__file__).resolve().parent.parent / "tests" / "data" / "vasp"
rows: list[tuple[str, str, str, bool]] = []


def check(name: str, reference: str, ours: str, ok: bool) -> bool:
    rows.append((name, reference, ours, ok))
    return ok


def electron_counts() -> bool:
    ok = True
    for case in ("lif", "al_metal", "lifepo4_spin", "li_no_projected"):
        _s, es = read_vasprun(DATA / case / "vasprun.xml.gz", projections=False)
        n = es.dos.integrated(es.efermi)
        ok &= check(f"electrons at E_F: {case}", f"NELECT {es.nelect:g}", f"{n:.4f}",
                    abs(n - es.nelect) < 0.01)  # fmt: skip
    return ok


def dos_array() -> bool:
    ok = True
    for case in ("lif", "al_metal", "lifepo4_spin"):
        _s, es = read_vasprun(DATA / case / "vasprun.xml.gz", projections=False)
        d = es.dos
        lo = es.bands.eigenvalues.min() + 5.0 if case != "al_metal" else d.energies[0]
        # valence window: above the deepest core level (narrow core peaks are a known
        # weakness of DOS grids), up to E_F
        lo = max(lo, d.energies[0])
        de = float(np.mean(np.diff(d.energies)))
        window = (d.energies > lo) & (d.energies <= es.efermi)
        ours = float(sum(ch[window].sum() * de for ch in d.total))
        i0 = int(np.searchsorted(d.energies, lo, side="right")) - 1
        i1 = int(np.searchsorted(d.energies, es.efermi, side="right")) - 1
        vasp = float(sum(ch[i1] - ch[i0] for ch in d.integrated_total))
        ok &= check(f"DOS bins vs VASP integral: {case}", f"{vasp:.3f}", f"{ours:.3f}",
                    abs(ours - vasp) < 0.01 * max(vasp, 1))  # fmt: skip
    return ok


def gaps() -> bool:
    from pymatgen.io.vasp.outputs import Vasprun

    ok = True
    # Band path: pymatgen's band-structure object.
    path = DATA / "si_bands" / "vasprun.xml.gz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = Vasprun(str(path), parse_projected_eigen=False, parse_potcar_file=False)
        bs = run.get_band_structure(str(DATA / "si_bands" / "KPOINTS"), line_mode=True)
        ref = bs.get_band_gap()
    _s, es = read_vasprun(path, projections=False)
    g = es.gap
    ok &= check("Si band path: gap (eV)", f"{ref['energy']:.4f}", f"{g.gap:.4f}",
                abs(ref["energy"] - g.gap) < 1e-3)  # fmt: skip
    ok &= check("Si band path: direct?", str(ref["direct"]), str(g.direct),
                ref["direct"] == g.direct)  # fmt: skip

    # Meshes and explicit paths: pymatgen's eigenvalue_band_properties.
    for case in ("si_indirect", "lif", "al_metal", "lifepo4_spin"):
        p = DATA / case / "vasprun.xml.gz"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = Vasprun(str(p), parse_projected_eigen=False, parse_potcar_file=False)
            gap, cbm, vbm, direct = run.eigenvalue_band_properties
        _s, es = read_vasprun(p, projections=False)
        g = es.gap
        if case == "al_metal":
            ok &= check(f"{case}: metal", "gap 0 (metal)", "metal" if g.is_metal else
                        f"gap {g.gap:.3f}", g.is_metal and gap == 0)  # fmt: skip
        elif case == "lifepo4_spin":
            # pymatgen's quick estimate only compares the highest filled and lowest
            # empty state. Here the number of filled states per spin changes between
            # k-points (74/75), i.e. a band is filled at some k and empty at others:
            # a partially filled band, so we report a metal. The edges must agree.
            n_occ = (es.bands.occupations > 0.5).sum(axis=2)
            varies = bool(np.any(n_occ.min(axis=1) != n_occ.max(axis=1)))
            same_edges = abs(g.vbm - vbm) < 1e-3 and abs(g.cbm - cbm) < 1e-3
            ok &= check(f"{case}: edges (verdict differs, see note)",
                        f"VBM {vbm:.3f}, CBM {cbm:.3f}, 'gap' {gap:.3f}",
                        f"VBM {g.vbm:.3f}, CBM {g.cbm:.3f}, metal={g.is_metal}",
                        same_edges and g.is_metal and varies)  # fmt: skip
        else:
            ok &= check(f"{case}: gap (eV), direct?", f"{gap:.4f}, {direct}",
                        f"{g.gap:.4f}, {g.direct}",
                        abs(gap - g.gap) < 1e-3 and bool(direct) == g.direct)  # fmt: skip
    return ok


def silicon_physics() -> bool:
    _s, es = read_vasprun(DATA / "si_bands" / "vasprun.xml.gz", projections=False)
    b, g = es.bands, es.gap
    gamma = [k for k, lab in b.labels if lab == "Γ"]
    x_pts = [k for k, lab in b.labels if lab == "X"]
    # The Γ–X segment that contains the CBM
    seg = next((a, c) for a in gamma for c in x_pts if min(a, c) <= g.cbm_k <= max(a, c))
    a, c = seg
    frac = (b.distances[g.cbm_k] - b.distances[a]) / (b.distances[c] - b.distances[a])
    ok = check("Si CBM along Γ–X (fraction)", "≈ 0.85 (Δ minimum)", f"{frac:.2f}",
               0.78 <= frac <= 0.92)  # fmt: skip
    ok &= check("Si direct gap location", "Γ", b.label_at(g.direct_gap_k) or "?",
                b.label_at(g.direct_gap_k) == "Γ")  # fmt: skip
    return ok


def projections() -> bool:
    ok = True
    for case in ("lifepo4_spin", "lif", "si_bands"):
        _s, es = read_vasprun(DATA / case / "vasprun.xml.gz")
        d, b = es.dos, es.bands
        elements = [k for k in d.projected if " " not in k]
        summed = sum(d.projected[k] for k in elements)
        excess = float(np.max(summed - d.total))
        ok &= check(f"PDOS ≤ total DOS: {case}", "Σ elements ≤ total",
                    f"max excess {excess:.2e}", excess < 1e-3 * d.total.max() + 1e-6)  # fmt: skip
        if b.projections:
            from pymatgen.io.vasp.outputs import Vasprun

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                run = Vasprun(str(DATA / case / "vasprun.xml.gz"), parse_projected_eigen=True,
                              parse_potcar_file=False)  # fmt: skip
            raw = np.stack([np.asarray(v).sum(axis=(2, 3))
                            for v in run.projected_eigenvalues.values()])  # fmt: skip
            w = sum(b.projections[k] for k in b.projections if " " not in k)
            diff = float(np.max(np.abs(w - raw[:, : w.shape[1]])))
            ok &= check(f"fat-band weights = VASP's: {case}", "Σ ions, orbitals",
                        f"max |Δ| {diff:.1e}", diff < 1e-6)  # fmt: skip
            # PAW projections may exceed 1 for high empty states; filled ones may not.
            filled = b.occupations > 0.5
            top = float(w[filled].max())
            ok &= check(f"filled-state weight ≤ 1: {case}", "≤ 1", f"max {top:.3f}",
                        top <= 1.0 + 1e-3)  # fmt: skip
    return ok


def localisation_checks() -> bool:
    """Inverse participation ratio (F12) against its exact values and real runs."""
    from lumacryst.analysis.wavefunction import (
        character,
        inverse_participation_ratio,
        localisation,
        request_for,
    )

    ok = True
    # exact values: spread evenly over N atoms -> 1/N; all on one atom -> 1
    for n in (1, 2, 8, 64):
        even = inverse_participation_ratio(np.full(n, 1.0 / n))
        ok &= check(f"IPR of a state spread over {n} atoms", f"1/{n} = {1 / n:.4f}",
                    f"{even:.6f}", abs(even - 1 / n) < 1e-12)  # fmt: skip
    one = np.zeros(32)
    one[7] = 0.9
    ok &= check("IPR of a state on one atom", "1", f"{inverse_participation_ratio(one):.6f}",
                abs(inverse_participation_ratio(one) - 1.0) < 1e-12)  # fmt: skip
    half = np.zeros(32)
    half[:2] = 0.5
    ok &= check("IPR of a state shared by two atoms", "0.5",
                f"{inverse_participation_ratio(half):.6f}",
                abs(inverse_participation_ratio(half) - 0.5) < 1e-12)  # fmt: skip
    ok &= check("IPR does not depend on the normalisation", "same for w and 10w",
                f"{inverse_participation_ratio(10 * half):.6f}",
                abs(inverse_participation_ratio(10 * half) - 0.5) < 1e-12)  # fmt: skip
    ok &= check("IPR of a state with no weight", "0", f"{inverse_participation_ratio(np.zeros(4))}",
                inverse_participation_ratio(np.zeros(4)) == 0.0)  # fmt: skip

    # real runs: every IPR lies between 1/natoms and 1, and the LiFePO4 states at the
    # top of the valence band are Fe d, as the Mott-insulator picture says
    for case, natoms in (("si_bands", 2), ("lifepo4_spin", 28)):
        _s, es = read_vasprun(DATA / case / "vasprun.xml.gz")
        loc = localisation(es)
        inside = loc.values[loc.reliable()]
        lower = float(inside.min())
        upper = float(inside.max())
        ok &= check(f"IPR within [1/N, 1]: {case}", f"N = {es.bands.site_projections.shape[-1]}",
                    f"{lower:.4f} … {upper:.4f}",
                    lower >= 1.0 / es.bands.site_projections.shape[-1] - 1e-9
                    and upper <= 1.0 + 1e-9)  # fmt: skip
        difference = _projection_difference(es)
        ok &= check(f"site projections sum to the fat bands: {case}", "equal",
                    f"max |Δ| {difference:.1e}", difference < 1e-5)  # fmt: skip
        _ = natoms

    _s, es = read_vasprun(DATA / "lifepo4_spin" / "vasprun.xml.gz")
    top = localisation(es).most_localised(5)
    state = character(es, *top[0][:3])
    ok &= check("LiFePO4: the most localised state", "mostly Fe d, on ~1 atom",
                f"{state.main_character()}, {state.participation:.2f} atoms",
                "Fe d" in state.main_character() and state.participation < 2.0)  # fmt: skip
    request = request_for([state])
    ok &= check("PARCHG request counts from 1 (VASP)", f"band {state.band + 1}",
                f"IBAND {request.bands[0]}", request.bands[0] == state.band + 1)  # fmt: skip
    return ok


def _projection_difference(es) -> float:
    """Site projections summed over atoms should equal the element fat bands."""
    sites = np.asarray(es.bands.site_projections, float).sum(axis=-1)
    elements = sum(v for k, v in es.bands.projections.items() if " " not in k)
    return float(np.max(np.abs(sites - np.asarray(elements, float))))


def _parabolic_es(mass_e: float, mass_h: float, step: float, offset: float = 0.0,
                  kane_alpha: float = 0.0):  # fmt: skip
    """Two-band model along Γ→X: conduction minimum at ``offset`` (Å⁻¹ from Γ), valence
    maximum at Γ. Kane: E(1 + alpha E) = hbar^2 k^2 / 2m for the conduction band."""
    from lumacryst.analysis.effective_mass import HBAR2_OVER_ME
    from lumacryst.analysis.electronic import band_gap
    from lumacryst.core.electronic import Bands, ElectronicStructure

    k = np.arange(0, 1.0 + 1e-9, step)
    nk = len(k)
    t = HBAR2_OVER_ME / 2 * (k - offset) ** 2 / mass_e
    if kane_alpha:
        t = (-1 + np.sqrt(1 + 4 * kane_alpha * t)) / (2 * kane_alpha)
    conduction = 1.0 + t
    valence = -HBAR2_OVER_ME / 2 * k**2 / mass_h
    eig = np.stack([valence, conduction], axis=1)[None]
    occ = np.zeros_like(eig)
    occ[..., 0] = 1
    kpts = np.stack([k / k[-1] * 0.5, np.zeros(nk), np.zeros(nk)], axis=1)
    bands = Bands(kpoints=kpts, eigenvalues=eig, occupations=occ, path=True, distances=k,
                  labels=((0, "Γ"), (nk - 1, "X")))  # fmt: skip
    return ElectronicStructure(efermi=0.5, bands=bands, gap=band_gap(eig, occ))


def masses() -> bool:
    from lumacryst.analysis.effective_mass import effective_masses

    ok = True
    for offset, what in ((0.0, "at Γ"), (0.4137, "between k-points")):
        es = _parabolic_es(0.26, 0.49, step=0.05, offset=offset)
        got = {m.carrier: m.mass for m in effective_masses(es)}
        exact = abs(got["electron"] - 0.26) < 1e-6 and abs(got["hole"] - 0.49) < 1e-6
        ok &= check(f"parabola, electron minimum {what}", "m_e 0.2600, m_h 0.4900",
                    f"m_e {got['electron']:.4f}, m_h {got['hole']:.4f}", exact)  # fmt: skip
    errors = []
    for step in (0.08, 0.04, 0.02, 0.01):
        es = _parabolic_es(0.067, 0.5, step=step, kane_alpha=0.64)  # GaAs-like
        m = next(m.mass for m in effective_masses(es) if m.carrier == "electron")
        errors.append(abs(m - 0.067) / 0.067)
    # Fit error of a non-parabolic band scales as step²: ~4× smaller per halving.
    converges = all(a / b > 2.5 for a, b in pairwise(errors)) and errors[-1] < 0.02
    ok &= check("Kane band: error vs k-step 0.08→0.01 Å⁻¹", "≈ step², < 2 % at 0.01",
                " → ".join(f"{e:.1%}" for e in errors), converges)  # fmt: skip

    _s, es = read_vasprun(DATA / "si_bands" / "vasprun.xml.gz", projections=False)
    ml = next(m.mass for m in effective_masses(es) if m.carrier == "electron")
    ok &= check("Si longitudinal electron mass (PBE)", "exp. 0.916; PBE ≈ 0.92–0.96",
                f"{ml:.3f}", 0.85 <= ml <= 1.0)  # fmt: skip
    return ok


def zones() -> bool:
    from ase import Atoms
    from ase.build import bulk
    from scipy.spatial import ConvexHull

    from lumacryst.analysis.kpath import (
        brillouin_zone,
        in_first_zone,
        standard_kpath,
        write_kpoints,
    )
    from lumacryst.core.data import Structure

    def lattice_atoms(*cellpar):
        return Atoms("Si", cell=list(cellpar), pbc=True)

    systems = {
        "cubic F (Si)": bulk("Si", "diamond", a=5.43),
        "cubic I (Fe)": bulk("Fe", "bcc", a=2.87),
        "hexagonal (Mg)": bulk("Mg", "hcp", a=3.21, c=5.21),
        "tetragonal": lattice_atoms(3.0, 3.0, 4.6, 90, 90, 90),
        "orthorhombic": lattice_atoms(3.0, 4.0, 5.0, 90, 90, 90),
        "monoclinic": lattice_atoms(3.0, 4.0, 5.0, 90, 105, 90),
        "triclinic": lattice_atoms(3.0, 4.0, 5.0, 80, 85, 75),
    }
    ok = True
    for name, atoms in systems.items():
        s = Structure.from_ase(atoms)
        for conv in ("setyawan_curtarolo", "hinuma"):
            kp = standard_kpath(s, conv)
            faces = brillouin_zone(kp.reciprocal)
            verts = np.unique(np.round(np.concatenate(faces), 9), axis=0)
            vol = ConvexHull(verts).volume
            det = abs(np.linalg.det(kp.reciprocal))
            where = {lab: in_first_zone(kp.cartesian(f), kp.reciprocal, tol=1e-5)
                     for lab, f in kp.points.items()}  # fmt: skip
            outside = [lab for lab, w in where.items() if w < 0]
            surface = sum(w == 0 for w in where.values())
            good = abs(vol - det) < 1e-6 * det and where.get("Γ") == 1 and not outside
            ok &= check(f"zone {name}, {conv}", f"volume {det:.4f} Å⁻³",
                        f"{vol:.4f}; {len(where)} points, {surface} on surface"
                        + (f", OUTSIDE {outside}" if outside else ""), good)  # fmt: skip

    import tempfile

    from pymatgen.io.vasp.inputs import Kpoints

    kp = standard_kpath(Structure.from_ase(systems["cubic F (Si)"]), "setyawan_curtarolo")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "KPOINTS"
        write_kpoints(kp, path, 30)
        back = Kpoints.from_file(str(path))
    pairs = [(la, fa) for seg in kp.segments for (la, fa), _ in pairwise(seg)]
    same = back.num_kpts == 30 and np.allclose(np.asarray(back.kpts)[::2],
                                               [f for _l, f in pairs])  # fmt: skip
    ok &= check("KPOINTS round trip (Si, line mode)", "30 per segment, same points",
                f"{back.num_kpts} per segment, {len(back.kpts) // 2} segments", same)  # fmt: skip
    return ok


def _outcar_tables(path: Path) -> dict[str, np.ndarray]:
    """Independent parse: the 'tot' column of the last magnetization (x), (y) and (z)
    tables (rows that start with the ion number), and the first cell magnetization."""
    import gzip
    import re

    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            lines = f.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    out: dict = {}
    for k, line in enumerate(lines):
        hit = re.match(r"\s*magnetization \(([xyz])\)\s*$", line)
        if not hit:
            continue
        values = []
        for row in lines[k + 4 :]:  # title, blank, header, dashes
            parts = row.split()
            if not parts or not parts[0].isdigit():
                break
            values.append(float(parts[-1]))
        out[hit.group(1)] = np.array(values)  # later tables replace earlier ones
    first = next((re.search(r"magnetization\s+([-\d.]+)", x) for x in lines
                  if "number of electron" in x and "magnetization" in x), None)  # fmt: skip
    out["first_total"] = float(first.group(1)) if first else None
    return out


def magnetism() -> bool:
    from lumacryst.analysis.magnetism import classify, order_check
    from lumacryst.io.readers import read_structure

    ok = True
    for name, folder, file in (("NiO (SOC, non-collinear)", "nio_soc", "OUTCAR.gz"),
                               ("Fe atom (collinear)", "fe_monomer", "OUTCAR.gz")):  # fmt: skip
        path = DATA / folder / file
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = read_structure(path)
        m = data.magnetism
        ref = _outcar_tables(path)
        if m.collinear:
            good = np.allclose(m.moments[:, 2], ref["x"]) and not m.moments[:, :2].any()
        else:
            good = all(np.allclose(m.moments[:, k], ref[a]) for k, a in enumerate("xyz"))
        ok &= check(f"site moments: {name}", "OUTCAR tables (own parse)",
                    "equal" if good else "differ", good)  # fmt: skip
        kind = classify(m, data.structure.symbols)
        check_ = order_check(m)
        if folder == "nio_soc":
            sizes = np.linalg.norm(m.moments, axis=1)[:2]
            good = (kind.kind == "antiferromagnetic" and abs(kind.net_site_moment) < 1e-3
                    and np.allclose(sizes, 1.671) and abs(kind.total) < 1e-3)  # fmt: skip
            ok &= check("NiO SOC: order", "compensated AFM, |m(Ni)| 1.6-1.9 μB",
                        f"{kind.kind}, |m| {sizes[0]:.3f} μB, net {kind.net_site_moment:.4f}",
                        good)  # fmt: skip
        else:
            start = m.initial_values
            good = start is not None and abs(start.sum() - ref["first_total"]) < 1e-6
            first = f"OUTCAR starts at {ref['first_total']} μB"
            ok &= check("default MAGMOM (1 μB per atom)", first,
                        "n/a" if start is None else f"{start.sum():g} μB", good)  # fmt: skip
            good = (
                kind.kind == "non-magnetic"
                and check_.counts.get("quenched") == 1
                and not check_.kept
            )
            ok &= check("Fe atom: order check", "moment quenched", check_.text, good)
    # a vasprun.xml picks up its OUTCAR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = read_structure(DATA / "fe_monomer" / "vasprun.xml.gz")
    good = data.magnetism is not None and data.electronic is not None
    ok &= check("vasprun.xml + OUTCAR", "bands/DOS and moments", "both" if good else "missing",
                good)  # fmt: skip
    return ok


def main() -> int:
    ok = electron_counts() & dos_array() & gaps() & silicon_physics() & projections()
    ok &= localisation_checks()
    ok &= magnetism()
    ok &= masses() & zones()
    w = max(len(r[0]) for r in rows)
    v = max(len(r[1]) for r in rows)
    print(f"{'check':<{w}}  {'reference':<{v}}  LumaCryst")
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<{v}}  {ours}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
