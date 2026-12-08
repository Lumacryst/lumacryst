# Examples

Short scripts that use LumaCryst without its window, and the structures they read.
Each script says at its top what it does and where the same thing is in the window.

```bash
pip install "lumacryst[gui]"      # or the wheel from the Releases page
cd examples
python 01_slab_and_adsorbate.py   # results go to examples/output/
```

| Script | What it shows |
|---|---|
| `01_slab_and_adsorbate.py` | Build a Pt(111) slab, find its adsorption sites, place CO on a hollow |
| `02_supercell_and_vacancy.py` | Steps, undo and redo; write the steps out as a script that rebuilds the structure |
| `03_symmetry.py` | Space group and Wyckoff positions of the CIF files in `structures/` |
| `04_nanoparticle_sites.py` | A 147-atom gold icosahedron and its sites by vertex, edge and facet |
| `05_trajectory_rdf.py` | The radial distribution function of a short run |
| `06_web_page.py` | A structure as one web page that turns with the mouse (also the notebook view) |
| `08_particle_through_nanotube.py` | A lithium atom travelling down a carbon nanotube, as a trajectory to play |
| `07_command_line.sh` | The command line: edit, convert, compare and draw without a window |

A script takes the folder to write to as its only argument:
`python 03_symmetry.py /tmp/results`.

## The structures

`structures/` holds the structures of **Help → Examples** as ordinary files, to open
in the window or read from a script: four crystals (`.cif`), three slabs (`.vasp`),
a ribbon, a tube, a particle and a molecule (`.xyz`), and a 24-frame run
(`run.extxyz`) to play on the timeline. They are made by LumaCryst's own builders
(`python tools/examples.py` writes them again), so they are idealised structures,
not relaxed or measured ones.
