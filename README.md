# LumaCryst

**Free, cross-platform software for building, visualizing and analysing crystal structures — with publication-quality rendering built in.**

> LumaCryst 0.1 is a first release. Its results are checked against known answers (see `validation/`), but it has had few users yet: please report what you find with **Home → Report a Bug**.

LumaCryst brings together structure building, visualization, calculation setup and post-processing in one application for Windows, Linux and macOS. It is built on [ASE](https://wiki.fysik.dtu.dk/ase/), [pymatgen](https://pymatgen.org) and [ACAT](https://gitlab.com/asm-dtu/acat).

## Highlights

- **Beautiful by default.** A GPU viewport for millions of atoms, plus a one-click path tracer (Mitsuba 3) for cover-quality figures.
- **Build anything.** Bulk crystals, slabs, adsorbates, nanoparticles, nanowires, moiré bilayers, defects, grain boundaries, polycrystals.
- **From input to paper.** VASP (and other code) inputs, band structures, DOS, charge densities, elastic and optical properties, MD analysis.
- **Reproducible.** Every action is a recorded step you can undo, edit, save, replay headless or export as Python.
- **Everything else is a line of Python away.** A live console with ASE, pymatgen and ACAT ready to use.

**The user guide** is inside the app (**Home → User Guide**, F1) and in [`src/lumacryst/help/`](src/lumacryst/help/index.md); `mkdocs serve` shows it as a website. See [`docs/design/`](docs/design/) for the feature inventory and the architecture.

![LumaCryst Phase 0 viewer: CO on Pt(111)](docs/images/phase0-viewer.png)

### Path-traced figures

**Render → Path Trace** (or `lumacryst render --pathtrace`) re-renders the current view with
[Mitsuba 3](https://www.mitsuba-renderer.org) and Intel Open Image Denoise: soft shadows,
glossy, matte or metallic materials, studio lighting and transparent backgrounds.

| CO and O on Pt(111) | C<sub>60</sub> |
| --- | --- |
| ![Path-traced Pt(111) slab with CO and O](docs/gallery/pt111_co.png) | ![Path-traced C60](docs/gallery/c60.png) |

<sub>1200 × 900, 256 samples per pixel, about two minutes each on a two-core CPU.</sub>

## Installation (developers)

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
pip install -e ".[gui,dev]"
pip install -e ".[gui,pathtrace,dev]"   # with the publication path tracer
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
lumacryst vasprun.xml              # structure + Electronic Structure window (bands, DOS, gap)
lumacryst electronic bands/vasprun.xml --dos-file scf/vasprun.xml -o bands.pdf --project "Fe d,O p"
lumacryst electronic bands/vasprun.xml --masses   # band gap and effective masses
lumacryst vasp-inputs POSCAR -o relax --task relax   # INCAR, KPOINTS, POSCAR, POTCAR
lumacryst info                    # system diagnostics
lumacryst --safe-mode             # software-safe GPU settings, if the viewer fails to start
```

In the viewer: drag to rotate, right-drag to pan, scroll to zoom, **R** resets the view,
**O** toggles orthographic projection, **Ctrl+E** exports a high-resolution image.

Requires Python 3.12 or newer.

### VASP inputs and your POTCARs

**Electronic → VASP Inputs** writes annotated INCAR, KPOINTS and POSCAR files for relaxations, static runs, band structures (SCF + bands folders) and DOS. POTCARs are licensed to each VASP group, so LumaCryst never ships them: choose the folder that holds yours once (for example `potpaw_PBE.54`, or a folder containing several such sets; pymatgen's `PMG_VASP_PSP_DIR` layout works too) and it is remembered. LumaCryst then picks a POTCAR for each element (Materials Project choices by default, changeable per element), reads ENMAX and ZVAL from the files, sets ENCUT and assembles the POTCAR. Without a folder it writes `POTCAR.spec` with the symbols, so you can assemble the POTCAR on your cluster. On the command line: `lumacryst vasp-inputs POSCAR --potcar-dir ~/potcars`.

## Reporting bugs

Use **Help → Report a Bug** (or the toolbar button) inside the app, or run `lumacryst report-bug`. Both open a pre-filled GitHub issue that you can review before submitting; LumaCryst never sends data on its own.

## License

LumaCryst is released under the [BSD 3-Clause License](LICENSE).

## Citing

If LumaCryst helps your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff). LumaCryst can also generate citations for the methods and libraries you used in a session.
