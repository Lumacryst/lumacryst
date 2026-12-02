# Reference VASP outputs

Real VASP output files used by the tests and by `validation/electronic.py`. They come
from the test suite of [pymatgen](https://github.com/materialsproject/pymatgen)
(`test-files/io/vasp`), are redistributed under pymatgen's MIT license
(`LICENSE.pymatgen`), and are unchanged apart from their names:

| Folder | Original file | Contents |
|---|---|---|
| `si_bands/` | `outputs/vasprun_Si_bands.xml.gz`, `inputs/KPOINTS_Si_bands` | Si band structure, line-mode KPOINTS with labels, ISPIN = 2 |
| `si_indirect/` | `outputs/vasprun.indirect.xml.gz` | Si, explicit k-point path, indirect gap |
| `lifepo4_spin/` | `outputs/vasprun.xml.gz` | LiFePO₄ (Li Fe₄(PO₄)₄), spin polarised, projected DOS |
| `al_metal/` | `outputs/vasprun.Al.xml.gz` | fcc Al, metal (Methfessel–Paxton smearing) |
| `lif/` | `outputs/vasprun.LiF.xml.gz` | LiF, direct wide gap, tetrahedron method |
| `li_no_projected/` | `outputs/vasprun_Li_no_projected.xml.gz` | Li, no projections (LORBIT unset) |
