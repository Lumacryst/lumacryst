# Scripting

Anything the window does can also be done from Python or a terminal, and what you
did in the window can be written out as a script.

## The Python console

**View → Python Console** (Ctrl+`) opens a Python prompt inside the app. The open
structure is the variable `atoms`, an ASE `Atoms` object; ASE, pymatgen and NumPy
are ready to use.

```python
atoms.rattle(0.05)  # change it: the view updates, and Ctrl+Z undoes it
len(atoms), atoms.get_chemical_formula()
scene.show(other_atoms)  # put another structure on screen
app.run("view.cell")  # run any tool by its name
app.help()  # list the tools
```

A change you make to `atoms` becomes a step like any other: it can be undone, is
saved in the project and appears in the pipeline.

## Your steps as a script

**Home → Python Script** writes the steps taken so far as a script that runs on its
own. Where a step has a short ASE equivalent the script uses plain ASE; where it
does not, it calls LumaCryst and marks the line. Keep the script with your paper:
it rebuilds the structure exactly.

## The command line

`lumacryst FILE` opens a file. With options, it changes the structure without a
window, in the order you write them:

```bash
lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp
lumacryst in.cif --primitive --sort element -o POSCAR
lumacryst in.cif --duplicate 3 3 3 --rattle 0.02 --python    # print the script instead
```

| Option | Does |
|---|---|
| `--duplicate NX NY NZ` | Repeat the cell |
| `--vacuum [c] SIZE` | Vacuum along c, in Å |
| `--orient A1 A2 A3 B1 B2 B3 C1 C2 C3` | Cut a new cell along lattice directions |
| `--rattle AMOUNT [SEED]` | Random displacements, in Å |
| `--strain XX YY ZZ YZ XZ XY` | Strain (Voigt order) |
| `--sort KEY` | Sort by element, x, y, z, a, b or c |
| `--replace FROM TO` | Swap one element for another |
| `--centre [cell\|origin\|vacuum]` | Centre the structure |
| `--wrap`, `--primitive`, `--conventional`, `--symmetrize` | As their names say |
| `--remove-duplicates [TOLERANCE]` | Drop atoms on top of each other |
| `--fix-layers N` | Hold the bottom N layers still |
| `-o FILE`, `--format NAME`, `--frame N` | Output file, its format, which frame to start from |

Separate commands render pictures, convert files, fit equations of state and
elastic constants, write inputs and more: see the
[command-line reference](../reference/cli.md).

## In a Jupyter notebook

```python
from lumacryst.jupyter import view

view(atoms)  # ASE Atoms, pymatgen Structure, or a file name
view("POSCAR", mode="polyhedral", repeat=(2, 2, 1))
```

The structure appears in the cell and turns with the mouse. It needs no notebook
extension and still works after the notebook is exported to HTML. It shows; it does
not select or edit.

## As a library

Everything behind the window is an ordinary Python package and runs without a
display:

```python
from lumacryst.pipeline.document import Document
from lumacryst.pipeline.steps import Supercell

document = Document.open("POSCAR")
document.apply(Supercell((2, 2, 1)))
atoms = document.data.structure.to_ase()
```

## Plugins

A plugin adds readers, writers, steps, builders, colour schemes, tools or panels.
The smallest plugin is one `.py` file in your plugin folder; **Home → Plugins**
shows the folder, what each plugin added, and why one did not load.

```python
from lumacryst.api import PluginInfo, Step


def register(api):
    api.add_reader(".myfmt", read_my_format)  # a function returning ase.Atoms


LUMACRYST_PLUGIN = PluginInfo(name="My format", version="1.0", api="1", register=register)
```

A plugin should import only from `lumacryst.api`, which keeps its promises between
versions.

### The two GPL plugins

Two features rest on GPL-licensed software. LumaCryst itself is BSD-licensed and
never depends on GPL code, so these are separate packages with their own licence
(GPL-3.0-or-later):

| Package | Adds | Uses |
|---|---|---|
| `lumacryst-abtem` | A *TEM / STEM Image* tool on the Analyze tab: HRTEM images, diffraction patterns, STEM images by multislice | abTEM |
| `lumacryst-boltztrap` | A *Transport* tool on the Electronic tab: Seebeck coefficient, conductivity and thermal conductivity against chemical potential | BoltzTraP2 |

In the app from an installer (from version 0.1.1): **Help → Add-ons**, choose *TEM /
STEM plugin* or *Transport plugin*, press Install, and restart LumaCryst. The
transport plugin builds BoltzTraP2 from source and needs a C++ compiler on the
machine.

With LumaCryst installed by pip:

```bash
pip install lumacryst-abtem
pip install lumacryst-boltztrap
```
