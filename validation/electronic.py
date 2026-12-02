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
5. Projections. Element-resolved PDOS never exceeds the total DOS; fat-band weights
   equal VASP's raw projections summed over ions and orbitals, and are at most 1 for
   filled states (PAW projections can exceed 1 for high empty states).

Run: python validation/electronic.py   (exit status 1 on failure)
"""

from __future__ import annotations

import sys
import warnings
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


def main() -> int:
    ok = electron_counts() & dos_array() & gaps() & silicon_physics() & projections()
    w = max(len(r[0]) for r in rows)
    v = max(len(r[1]) for r in rows)
    print(f"{'check':<{w}}  {'reference':<{v}}  LumaCryst")
    for name, ref, ours, good in rows:
        print(f"{name:<{w}}  {ref:<{v}}  {ours}  {'ok' if good else 'FAIL'}")
    print("\nAll checks passed." if ok else "\nSome checks FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
