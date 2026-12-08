# File formats

LumaCryst reads and writes structures through ASE and pymatgen, so the exact list
depends on the versions installed: about seventy formats to open and sixty to save.
The Open and Save dialogs list them all, and `lumacryst info` says how many your
installation has. The commonly used ones:

## Structures

| Format | Usual names | Read | Write | Notes |
|---|---|---|---|---|
| CIF | `.cif` | yes | yes | Partial occupancy and displacement ellipsoids are read |
| VASP | `POSCAR`, `CONTCAR`, `.vasp` | yes | yes | Fixed atoms as selective dynamics |
| XYZ, extended XYZ | `.xyz`, `.extxyz` | yes | yes | Extended XYZ keeps the cell, forces, energies and per-atom columns |
| PDB | `.pdb` | yes | yes | |
| XCrySDen | `.xsf` | yes | yes | |
| LAMMPS data | `.data`, `.lmp` | yes | yes | Charges switch the file to `atom_style charge` |
| Quantum ESPRESSO | `.in`, `.pwi` | yes | yes | Through **Electronic → Other Codes**, with placeholders for pseudopotentials |
| CASTEP, FHI-aims, ABINIT, Gaussian, CP2K, GPAW… | | yes | yes | Through **Electronic → Other Codes** |
| GULP, LAMMPS core-shell | `.gin`, `.data` | | yes | For shell-model potentials, through **Electronic → Other Codes** |
| ASE trajectory, ASE database | `.traj`, `.db` | yes | yes | |
| LumaCryst project | `.lumacryst` | yes | yes | Structure, steps, look and camera |

## Trajectories

XDATCAR (fixed and variable cell), extended XYZ, LAMMPS text dumps and ASE `.traj`
open with random access to frames. `.gz`, `.bz2` and `.xz` compressed files are
unpacked once to a temporary copy.

## Volumetric data

| Format | Read | Write |
|---|---|---|
| CHGCAR, CHG, PARCHG, AECCAR | yes | yes |
| LOCPOT, ELFCAR | yes | yes |
| Gaussian cube | yes | yes |
| XSF grids | yes | yes |

Densities are kept in e/Å³ whichever format they came from, so isosurface levels
mean the same thing everywhere.

## Calculation results

| File | Used for |
|---|---|
| `vasprun.xml` | Bands, DOS, gap, effective masses, dielectric function |
| `OUTCAR` | Magnetic moments, vibrational modes, Born charges, piezoelectric tensors |
| `OSZICAR`, LAMMPS log | Energy, temperature and pressure against time |
| `WAVECAR` | Real-space states, band unfolding |
| `PROCAR` | Spin texture (spin-orbit runs) |
| `COHPCAR.lobster`, `COOPCAR.lobster`, `COBICAR.lobster` | Bonding analysis |
| Wannier90 `_hr.dat` | Berry curvature, Chern numbers |

## Pictures and models

| Output | Formats |
|---|---|
| Pictures | PNG, TIFF, JPEG, PDF |
| Vector drawings | SVG, PDF, EPS |
| 3D models | glTF/GLB, OBJ, STL, POV-Ray |
| Movies | GIF, PNG sequence, MP4 (with your own ffmpeg) |
| Web | One self-contained HTML page |
