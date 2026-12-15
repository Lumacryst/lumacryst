# LumaCryst

**Free, cross-platform software for building, visualizing and analysing crystal structures — with publication-quality rendering built in.**

> LumaCryst 0.1 is a first release. Its results are checked against known answers (see `validation/`), but it has had few users yet: please report what you find with **Home → Report a Bug**.

LumaCryst brings structure building, visualization, calculation setup and post-processing together in one application for Windows, Linux and macOS. It is built on [ASE](https://wiki.fysik.dtu.dk/ase/), [pymatgen](https://pymatgen.org) and [spglib](https://spglib.readthedocs.io), which do the science they already do well; LumaCryst adds the window, the renderers and the analyses they lack.

**User guide:** <https://lumacryst.github.io/lumacryst/> · **Download:** [latest release](https://github.com/Lumacryst/lumacryst/releases/latest) · **pip:** `pip install lumacryst`

![The LumaCryst window: CO on a Pt(111) slab](src/lumacryst/help/images/window.png)

## What it does

- **Build.** Crystals from prototypes or a space group; slabs with terminations, stepped and kinked surfaces; adsorbates placed on sites with a live preview; nanoparticles, wires, tubes and ribbons; moiré bilayers, interfaces and van der Waals stacks; point defects, grain boundaries, dislocations, cracks and polycrystals; alloys, molten salts and solvents.
- **Look.** A GPU view that handles millions of atoms, with five drawing styles, coordination polyhedra, isosurfaces and volume clouds, slices, vectors and labels. One click re-renders the view with a path tracer (Mitsuba 3) for cover-quality figures.
- **Set up and read calculations.** VASP inputs with your own POTCARs, inputs for fifteen other codes, job scripts; band structures, DOS, charge densities, work functions, Bader charges, COHP, phonons, Fermi surfaces, elastic and optical properties, equations of state.
- **Analyse simulations.** Trajectories of any size with RDF, MSD, vibrational spectra and structure factors; structure identification by template matching, grains, dislocation lines, rings, pores and short-range order.
- **Surfaces and catalysis.** Adsorption sites on any slab or particle, coverage patterns, surface energies, ab initio thermodynamics, the computational hydrogen electrode, Pourbaix diagrams and volcano plots.
- **Stay reproducible.** Every change is a step you can undo, switch off, edit, save in a project, replay without a window or write out as a Python script.

The ribbon holds 243 tools on eight tabs; a tool that does not apply to the open structure is greyed out and says why. **Ctrl+K** finds any tool by name. The window is available in English, French, Spanish, German, Korean, Swedish, Chinese and Russian.

| Polyhedra and styles | The steps behind a structure | Adsorption sites |
| --- | --- | --- |
| ![SrTiO3 drawn as polyhedra](src/lumacryst/help/images/polyhedra.png) | ![The pipeline panel](src/lumacryst/help/images/pipeline.png) | ![Adsorption sites on Pt(111)](src/lumacryst/help/images/adsorption.png) |

### Path-traced figures

**Render → Path Trace** (or `lumacryst render --pathtrace`) re-renders the current view with [Mitsuba 3](https://www.mitsuba-renderer.org) and Intel Open Image Denoise: soft shadows, glossy, matte, metallic or glass materials, studio or environment lighting, depth of field and transparent backgrounds.

| CO and O on Pt(111) | C<sub>60</sub> |
| --- | --- |
| ![Path-traced Pt(111) slab with CO and O](docs/gallery/pt111_co.png) | ![Path-traced C60](docs/gallery/c60.png) |

<sub>1200 × 900, 256 samples per pixel, about two minutes each on a two-core CPU.</sub>

## Getting it

**Installers** for Windows (`.msi`), macOS on Apple silicon (`.dmg`) and Ubuntu 24.04 / 26.04 (`.deb`) are on the [Releases](https://github.com/Lumacryst/lumacryst/releases) page. They are not code-signed yet, so the system warns on first run; the release notes say what to click.

**With Python 3.12 or newer**, on any system, install the wheel from the same page:

```bash
pip install "lumacryst-0.1.0-py3-none-any.whl[gui,pathtrace]"
lumacryst
```

## Learning it

- **The user guide** is inside the app (**Home → User Guide**, or F1) and in [`src/lumacryst/help/`](src/lumacryst/help/index.md); `mkdocs serve` shows it as a website.
- **Help → Examples** opens thirteen ready-made structures and five short tutorials.
- [`examples/`](examples/) has the same structures as files and short scripts that use LumaCryst from Python and from a terminal.
- [`docs/design/`](docs/design/) holds the feature inventory and the architecture, for contributors.

## Installing from source (developers)

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
pip install -e ".[all,dev]"     # everything, with the test tools
pytest                          # the tests
ruff check . && ruff format --check .
```

## Usage

```bash
lumacryst                         # open the viewer
lumacryst POSCAR                  # open a file (CIF, POSCAR/CONTCAR, XYZ, PDB, XSF, LAMMPS data, ...)
lumacryst session.lumacryst       # reopen a saved project (File → Save, Ctrl+S)
lumacryst XDATCAR                 # a trajectory: play it, RDF and MSD in the Dynamics tab
lumacryst render in.cif -o fig.png --size 3200x2400 --style space-filling --transparent
lumacryst render in.cif -o fig.png --pathtrace --quality publication --lighting studio
lumacryst CHGCAR                  # charge density with isosurfaces (also LOCPOT, ELFCAR, PARCHG, cube)
lumacryst render CHGCAR -o spin.png --iso-channel magnetization --iso-level 0.02
lumacryst vasprun.xml             # structure; bands, DOS and gap under Electronic
lumacryst electronic bands/vasprun.xml --dos-file scf/vasprun.xml -o bands.pdf --project "Fe d,O p"
lumacryst electronic bands/vasprun.xml --masses   # band gap and effective masses
lumacryst vasp-inputs POSCAR -o relax --task relax   # INCAR, KPOINTS, POSCAR, POTCAR
lumacryst info                    # system diagnostics
lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp   # edit without a window
lumacryst gui --safe-mode         # if the window will not start (or hold Shift while starting)
```

In the viewer: drag to rotate, right-drag to pan, scroll to zoom, **Ctrl+K** finds a tool,
**F1** opens the guide. The guide's reference pages list every shortcut and command.

Requires Python 3.12 or newer.

### VASP inputs and your POTCARs

**Electronic → VASP Inputs** writes annotated INCAR, KPOINTS and POSCAR files for relaxations, static runs, band structures (SCF + bands folders) and DOS. POTCARs are licensed to each VASP group, so LumaCryst never ships them: choose the folder that holds yours once (for example `potpaw_PBE.54`, or a folder containing several such sets; pymatgen's `PMG_VASP_PSP_DIR` layout works too) and it is remembered. LumaCryst then picks a POTCAR for each element (Materials Project choices by default, changeable per element), reads ENMAX and ZVAL from the files, sets ENCUT and assembles the POTCAR. Without a folder it writes `POTCAR.spec` with the symbols, so you can assemble the POTCAR on your cluster. On the command line: `lumacryst vasp-inputs POSCAR --potcar-dir ~/potcars`.

## Reporting bugs

Use **Home → Report a Bug** inside the app, or run `lumacryst report-bug`. Both open a pre-filled GitHub issue that you can review before submitting; LumaCryst never sends data on its own.

## License

LumaCryst is released under the [BSD 3-Clause License](LICENSE).

## Citing

LumaCryst is written by Dennis Boakye ([ORCID 0009-0000-5394-058X](https://orcid.org/0009-0000-5394-058X)).

If LumaCryst helps your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff). Version 0.1.0 is archived on Zenodo: [doi:10.5281/zenodo.25225680](https://doi.org/10.5281/zenodo.25225680). LumaCryst can also generate citations for the methods and libraries you used in a session.

## Acknowledgements

The author thanks his advisor, Chuang Deng, for his support.
