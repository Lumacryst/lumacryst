<h1 align="center">LumaCryst</h1>

<p align="center"><b>Free, open-source crystal structure software: build, visualise and analyse materials, from the structure file to the published figure.</b></p>

<p align="center">
  <a href="https://github.com/Lumacryst/lumacryst/releases/latest"><img alt="Download" src="https://img.shields.io/github/v/release/Lumacryst/lumacryst?label=download&color=2d6cdf"></a>
  <a href="https://pypi.org/project/lumacryst/"><img alt="PyPI" src="https://img.shields.io/pypi/v/lumacryst?color=2d6cdf"></a>
  <a href="https://lumacryst.github.io/lumacryst/"><img alt="User guide" src="https://img.shields.io/badge/user%20guide-online-2d6cdf"></a>
  <a href="https://doi.org/10.5281/zenodo.25779112"><img alt="DOI" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25779112-blue"></a>
  <a href="https://github.com/Lumacryst/lumacryst/blob/main/LICENSE"><img alt="BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-green"></a>
  <img alt="Windows, macOS, Linux" src="https://img.shields.io/badge/Windows%20%7C%20macOS%20%7C%20Linux-lightgrey">
</p>

<p align="center">
  <a href="https://github.com/Lumacryst/lumacryst/releases/latest"><b>Download the installer</b></a> ·
  <a href="https://lumacryst.github.io/lumacryst/"><b>User guide</b></a> ·
  <code>pip install lumacryst</code>
</p>

> [!NOTE]
> **Still on 0.1.1? Please update.** In that version Rectangular Cell and Orient Crystal could put atoms on top of each other. [If you made structures with them in 0.1.1](#known-issue-in-lumacryst-011)

![The LumaCryst window: a copper polycrystal coloured grain by grain](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/grains.png)

LumaCryst is a desktop application for **crystallography, materials science and atomistic simulation**, on Windows, macOS and Linux. In one window you can:

- build crystals, slabs, interfaces, grain boundaries, defects and nanostructures;
- write the inputs for **VASP, LAMMPS** and fifteen other codes;
- read the band structures, phonons, charge densities and **molecular-dynamics trajectories** that come back;
- make **path-traced figures** for a paper or a cover.

It stands on [ASE](https://wiki.fysik.dtu.dk/ase/), [pymatgen](https://pymatgen.org) and [spglib](https://spglib.readthedocs.io), and adds the window, the renderers and the analyses they lack. If you use VESTA, OVITO or VASPKIT, much of it will feel familiar, in one program.


## Known issue in LumaCryst 0.1.1

**Rectangular Cell and Orient Crystal could put atoms on top of each other, and could leave atoms out.** Fixed in **0.1.2 (30 December 2026)**: please update. Affected in 0.1.1:

- **Surface → Rectangular Cell on a slab made with Cleave Slab**, for any face whose first cell side does not already run along x: fcc (111), (311) and (210), for example. A Cu(111) slab came out with 11 atoms instead of 12, two of them in the same place.
- **Build → Orient Crystal with "Turn a along x and b into the xy plane" ticked** (the default), whenever the new a is not along x. Copper turned to [1-10] [11-2] [111] had atoms 0.89 Å apart.

Not affected: slabs from **Surface → Standard Surface**, made rectangular or not.

If you cannot update yet:

- For fcc (111), (100), (110), (211), bcc (110), (100), (111), hcp (0001), (10-10) and diamond (111), (100), build the slab with **Standard Surface** and then use Rectangular Cell.
- For Orient Crystal on a bulk crystal, **untick "Turn a along x and b into the xy plane"**. The crystal is then right, only not turned.
- For other faces cut with Cleave Slab, 0.1.1 has no safe way to make the cell rectangular. Please update to 0.1.2.

Structures already made this way in 0.1.1 should be built again. A project saved in 0.1.1 builds its structures correctly when it is opened in 0.1.2.

## See what it does

<table>
  <tr>
    <td width="50%"><img alt="A polycrystal of ferrite and austenite, turning" src="https://raw.githubusercontent.com/Lumacryst/lumacryst/main/docs/gallery/turning.gif"></td>
    <td width="50%"><img alt="Nanotube: carbon in boron nitride in MoS2" src="https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/nanotube_pathtraced.jpg"></td>
  </tr>
  <tr>
    <td>A <b>two-phase polycrystal</b>: ferrite (blue) and austenite (gold) grains by volume fraction, with the Kurdjumov–Sachs orientation between them. <i>Build → Polycrystal</i></td>
    <td>A <b>nanotube of three materials</b>: carbon in boron nitride in MoS<sub>2</sub>, each wall chosen to fit the next. <i>Build → Nanotube</i></td>
  </tr>
  <tr>
    <td><img alt="The spin cycloid of CeSiI" src="https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/cycloid_pathtraced.jpg"></td>
    <td><img alt="Path-traced CO and O on Pt(111)" src="https://raw.githubusercontent.com/Lumacryst/lumacryst/main/docs/gallery/pt111_co.png"></td>
  </tr>
  <tr>
    <td>The <b>spin cycloid</b> of CeSiI on its cerium atoms, from the measured propagation vector, ready as a non-collinear VASP input. <i>Electronic → Spin Spiral</i></td>
    <td><b>CO and O on Pt(111)</b>, placed on the sites LumaCryst found and path traced. <i>Surface → Adsorption Sites</i></td>
  </tr>
</table>

Every picture here was built and drawn by LumaCryst itself.

### In the window

| Grains of a polycrystal | Phonon bands and DOS | Generalised stacking-fault energy |
| --- | --- | --- |
| ![Grains](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/grains.png) | ![Phonons](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/phonons.png) | ![Stacking faults](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/stacking_faults.png) |
| **Analyze → Grains**: orientations by polyhedral template matching, each grain its own colour | **Electronic → Phonons**: bands, DOS, thermal properties and animated modes (phonopy) | **Surface → Stacking Faults**: γ-lines and γ-surfaces from a built-in potential or your DFT runs |
| **Adatom paths over a step** | **Adsorption sites** | **Every tool, one keystroke away** |
| ![Step-edge paths](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/step_paths.png) | ![Adsorption sites on Pt(111)](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/adsorption.png) | ![Find Tool](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/find_tool.png) |
| **Surface → Step-Edge Paths**: NEB inputs and the Ehrlich–Schwoebel barrier | **Surface → Adsorption Sites**: on-top, bridge, hollow and step sites on any slab or particle | **Ctrl+K**: more than 260 tools; one that does not apply says why |
| **Coordination polyhedra** | **The steps behind a structure** | **CO on Pt(111), as opened** |
| ![SrTiO3 as polyhedra](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/polyhedra.png) | ![The pipeline](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/pipeline.png) | ![The window](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/window.png) |
| Five drawing styles, polyhedra, isosurfaces, volume clouds, slices | Every edit is a step to undo, switch off, save, replay or export as Python | Eight ribbon tabs; the guide is one key away (F1) |

### Publication figures, path traced

**Render → Path Trace** re-renders the view with [Mitsuba 3](https://www.mitsuba-renderer.org) and a denoiser: soft shadows, glossy, metallic or glass materials, studio or environment lighting, depth of field and transparent backgrounds.

| SrTiO<sub>3</sub>, polyhedra | A gold nanoparticle | C<sub>60</sub> |
| --- | --- | --- |
| ![Path-traced SrTiO3](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/srtio3_pathtraced.jpg) | ![Path-traced gold nanoparticle](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/src/lumacryst/help/images/gallery/nanoparticle_pathtraced.jpg) | ![Path-traced C60](https://raw.githubusercontent.com/Lumacryst/lumacryst/main/docs/gallery/c60.png) |

## What's inside

- **Build.**
  - Crystals from prototypes, a space group or a file.
  - Slabs with their terminations, and stepped, kinked and reconstructed surfaces.
  - Adsorbates placed on sites with a live preview.
  - Nanoparticles, wires, tubes, ribbons and moiré bilayers.
  - Interfaces and van der Waals stacks.
  - Point defects, bicrystals and coincidence grain boundaries, polycrystals, dislocations and cracks.
  - SQS alloys, near-surface alloys, molten salts and solvents.
- **Visualise.**
  - A GPU view for millions of atoms, with bonds, polyhedra and isosurfaces.
  - Volume clouds, slices, vectors, labels and split views.
  - One click to a path-traced figure; 3D models (glTF, STL) and interactive web pages.
- **Calculate.**
  - Annotated VASP inputs with your own POTCARs, inputs for fifteen other codes, and SLURM/PBS job scripts.
  - Quick relaxations and MD in the app with EMT, MACE, CHGNet or ILMlip.
- **Read results.**
  - Band structures, DOS, effective masses and Fermi surfaces.
  - Charge densities, work functions and Bader charges.
  - COHP, phonons, elastic constants and anisotropy, equations of state, optical spectra and defect formation energies.
- **Analyse simulations.**
  - Trajectories of any size: RDF, MSD, vibrational DOS and the structure factor.
  - Structure identification (PTM, CNA): grains, dislocation lines, rings, pores and short-range order.
  - Radiation damage: Frenkel pairs, defect clusters and dpa.
- **Surfaces and catalysis.**
  - Adsorption sites, coverage patterns and genetic adlayer searches.
  - Surface and grain-boundary energies, and ab initio thermodynamics.
  - The computational hydrogen electrode, Pourbaix diagrams and volcano plots.
- **Stay reproducible.**
  - Projects that open on another computer.
  - A Python console tied to the view, scripts written from what you did, and a command line for batch work.
  - Citations for the methods you used.

The window speaks English, French, Spanish, German, Korean, Swedish, Chinese and Russian.

### Coming in 0.1.3

Not in the download yet: the current release is 0.1.2.

- **Grain boundaries:** search for the lowest-energy structure of a boundary, and scan where solutes segregate, with the embrittling potency.
- **Thermal expansion**, bulk modulus and heat capacity against temperature.
- **Hydrogen diffusion** in metals and alloys: run files, D(T) and the activation energy with error bars.
- **Potentials:** DeePMD-kit models, EAM files in every calculator list, stacking faults in training sets, and new training structures picked where the models disagree.
- **Looks:** fade the host to see the solutes inside.
- **Speed:** large polycrystals no longer freeze the tools, and run folders are written and read in the background with a Stop button.

### New in 0.1.2

- **Magnetism:** spin cycloids and helices from a propagation vector, with non-collinear VASP inputs.
- **Nanotubes** with several walls, of one material or of different ones (carbon in BN in MoS₂).
- **Defects:** stacking faults, dislocation loops and two-phase polycrystals.
- **Adsorption** in the subsurface and on the bottom face of a slab.
- **Simulation set-ups:** GPUMD runs, and more control over training-set DFT jobs on a cluster.
- **Speed and looks:** files on network drives open without holding up the window; crisper grain boundaries.

### Added in 0.1.1

- **Machine-learned potentials:**
  - training sets built from your crystal, with DFT inputs for each structure;
  - MACE and NEP (GPUMD) training files and batch scripts;
  - LAMMPS and GPUMD run files;
  - parity plots and learning curves.
- **Electrochemistry:**
  - constant-potential set-ups with VASPsol or Environ;
  - the double layer from a trajectory: water orientation, potential drop and capacitance.
- **Surfaces and defects:**
  - stacking-fault energies;
  - cleavage, work of separation and Griffith toughness;
  - near-surface alloys;
  - step-edge diffusion barriers;
  - bicrystals fitted to coincidence angles, with two different crystals.
- **Phonons and electrons:**
  - the soft-mode tracker: follow an imaginary phonon into the structure it leads to;
  - superconducting Tc (McMillan and Allen–Dynes).
- **Radiation damage:** recoils, cascade analysis and LAMMPS cascade inputs.
- **Crash recovery** of unsaved tabs.

See [CHANGELOG.md](https://github.com/Lumacryst/lumacryst/blob/main/CHANGELOG.md).

## Getting it

**Installers** for Windows (`.msi`), macOS on Apple silicon (`.dmg`) and Ubuntu 24.04 / 26.04 (`.deb`) are on the [Releases page](https://github.com/Lumacryst/lumacryst/releases/latest). They are not code-signed yet, so the system warns on the first run; the release notes say what to click.

**With Python 3.12 or newer**, on any system:

```bash
pip install "lumacryst[gui,pathtrace]"
lumacryst
```

## Learning it

- **The user guide** is online at <https://lumacryst.github.io/lumacryst/>, and inside the app (**Home → User Guide**, or F1).
- **Help → Examples** opens thirteen ready-made structures and five short tutorials.
- [`examples/`](https://github.com/Lumacryst/lumacryst/tree/main/examples) has the same structures as files, and short scripts that use LumaCryst from Python and from a terminal.

## From the command line

```bash
lumacryst POSCAR                  # open a file (CIF, POSCAR, XYZ, PDB, XSF, LAMMPS, ... 77 formats)
lumacryst XDATCAR                 # a trajectory: play it; RDF and MSD under Dynamics
lumacryst CHGCAR                  # a charge density with isosurfaces
lumacryst render in.cif -o fig.png --pathtrace --quality publication --lighting studio
lumacryst electronic bands/vasprun.xml --dos-file scf/vasprun.xml -o bands.pdf
lumacryst vasp-inputs POSCAR -o relax --task relax     # INCAR, KPOINTS, POSCAR, POTCAR
lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp   # edit without a window
```

The guide's [command-line page](https://lumacryst.github.io/lumacryst/reference/cli/) lists every command.

## Developers

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
pip install -e ".[all,dev]"
pytest
ruff check . && ruff format --check .
```

The results are checked against known answers by about 50 validation scripts in [`validation/`](https://github.com/Lumacryst/lumacryst/tree/main/validation), run on every change. [`docs/design/`](https://github.com/Lumacryst/lumacryst/tree/main/docs/design) holds the feature inventory and the architecture.

## Reporting bugs and asking for features

Use **Home → Report a Bug** or **Help → Feedback** in the app, or [open an issue](https://github.com/Lumacryst/lumacryst/issues). Both open a pre-filled GitHub issue that you see before it is sent; LumaCryst never sends data on its own.

## Citing

LumaCryst is written by Dennis Boakye ([ORCID 0009-0000-5394-058X](https://orcid.org/0009-0000-5394-058X)). If it helps your research, please cite it; the metadata is in [`CITATION.cff`](https://github.com/Lumacryst/lumacryst/blob/main/CITATION.cff). Version 0.1.2 is archived on Zenodo: [doi:10.5281/zenodo.25779112](https://doi.org/10.5281/zenodo.25779112). **Home → Cite What I Used** writes BibTeX for the methods and libraries a session used.

## License

[BSD 3-Clause](https://github.com/Lumacryst/lumacryst/blob/main/LICENSE).

## Acknowledgements

The author thanks his advisor, Chuang Deng, for his support.
