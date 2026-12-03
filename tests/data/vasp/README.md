# Reference VASP outputs

Real VASP output files used by the tests and by `validation/electronic.py`. They come
from the test suite of [pymatgen](https://github.com/materialsproject/pymatgen)
(`test-files/io/vasp`), are redistributed under pymatgen's MIT license
(`LICENSE.pymatgen`), and are unchanged apart from their names and compression:

| Folder | Original file | Contents |
|---|---|---|
| `si_bands/` | `outputs/vasprun_Si_bands.xml.gz`, `inputs/KPOINTS_Si_bands` | Si band structure, line-mode KPOINTS with labels, ISPIN = 2 |
| `si_indirect/` | `outputs/vasprun.indirect.xml.gz` | Si, explicit k-point path, indirect gap |
| `lifepo4_spin/` | `outputs/vasprun.xml.gz` | LiFePO₄ (Li Fe₄(PO₄)₄), spin polarised, projected DOS |
| `al_metal/` | `outputs/vasprun.Al.xml.gz` | fcc Al, metal (Methfessel–Paxton smearing) |
| `lif/` | `outputs/vasprun.LiF.xml.gz` | LiF, direct wide gap, tetrahedron method |
| `li_no_projected/` | `outputs/vasprun_Li_no_projected.xml.gz` | Li, no projections (LORBIT unset) |
| `fe_monomer/` | `fixtures/fe_monomer/OUTCAR` (gzipped here), `fixtures/fe_monomer/vasprun.xml.gz` | Isolated Fe atom, ISPIN = 2 without MAGMOM: starts at 1 μB, ends non-magnetic. `INCAR` is the vasprun.xml's own `<incar>` section written out by pymatgen |
| `nio_soc/` | `outputs/OUTCAR.NiO_SOC.gz` | NiO with spin-orbit coupling (non-collinear), antiferromagnetic, site moments along z |
| `dy_slab/` | `test-files/surfaces/LOCPOT.gz`, `OUTCAR.relax1.gz` | Dy(0001) slab, 9 layers, ~25 Å vacuum. **The LOCPOT is derived:** the spin-up potential averaged over 12 × 12 blocks in the surface plane (48 × 48 × 672 → 4 × 4 × 672), which leaves every planar average along c unchanged (to 1e-13 eV) and shrinks the file from 16.6 MB to 70 kB. pymatgen's `WorkFunctionAnalyzer` gives the same work function on it as on the original (3.18569516 eV, the value in pymatgen's tests) |
