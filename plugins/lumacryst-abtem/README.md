# lumacryst-abtem

Adds **Analyze → TEM / STEM Image** to LumaCryst: HRTEM images, electron diffraction
patterns and annular-detector STEM images of the open structure, simulated by the
multislice method with [abTEM](https://github.com/abTEM/abTEM).

```bash
pip install ./plugins/lumacryst-abtem      # from the LumaCryst repository
```

The beam runs along the cell's c axis; orient the crystal first with Build → Orient
Crystal. The cell is repeated to the thickness and width asked for.

From a script:

```python
from ase.build import bulk
from lumacryst_abtem.simulate import TemSettings, simulate

result = simulate(bulk("Si", cubic=True), TemSettings(mode="hrtem", thickness=100))
print(result.summary())
```

**Licence: GPL-3.0-or-later**, because abTEM is. This package is not part of
LumaCryst (BSD-3-Clause) and is never bundled with it. Cite abTEM when you use it:
J. Madsen and T. Susi, *Open Research Europe* **1**, 24 (2021).
