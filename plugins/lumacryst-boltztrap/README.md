# lumacryst-boltztrap

Adds **Electronic → Transport** to LumaCryst: the Seebeck coefficient, the electrical
conductivity and the electronic thermal conductivity against the chemical potential,
from a VASP run on a uniform k-mesh, computed with
[BoltzTraP2](https://gitlab.com/sousaw/BoltzTraP2) in the constant-relaxation-time
approximation.

```bash
pip install ./plugins/lumacryst-boltztrap   # from the LumaCryst repository
```

Conductivities are reported divided by the relaxation time τ, which the method does
not give.

From a script:

```python
from lumacryst_boltztrap.transport import compute

result = compute("path/to/run", temperature=300, multiplier=5)
print(result.summary())
```

**Licence: GPL-3.0-or-later**, because BoltzTraP2 is. This package is not part of
LumaCryst (BSD-3-Clause) and is never bundled with it. Cite BoltzTraP2 when you use
it: G. K. H. Madsen, J. Carrete and M. J. Verstraete, *Comput. Phys. Commun.* **231**,
140 (2018).
