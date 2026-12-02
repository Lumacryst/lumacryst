# LumaCryst

**Free, cross-platform software for building, visualizing and analysing crystal structures — with publication-quality rendering built in.**

> ⚠️ LumaCryst is in early development (Phase 0). Nothing here is ready for production use yet.

LumaCryst brings together structure building, visualization, calculation setup and post-processing in one application for Windows, Linux and macOS. It is built on [ASE](https://wiki.fysik.dtu.dk/ase/), [pymatgen](https://pymatgen.org) and [ACAT](https://gitlab.com/asm-dtu/acat).

## Planned highlights

- **Beautiful by default.** A GPU viewport for millions of atoms, plus a one-click path tracer (Mitsuba 3) for cover-quality figures.
- **Build anything.** Bulk crystals, slabs, adsorbates, nanoparticles, nanowires, moiré bilayers, defects, grain boundaries, polycrystals.
- **From input to paper.** VASP (and other code) inputs, band structures, DOS, charge densities, elastic and optical properties, MD analysis.
- **Reproducible.** Every action is a recorded step you can undo, edit, save, replay headless or export as Python.
- **Everything else is a line of Python away.** A live console with ASE, pymatgen and ACAT ready to use.

See [`docs/design/`](docs/design/) for the full feature inventory and architecture.

## Installation (developers)

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
pip install -e ".[dev]"
lumacryst info        # print system diagnostics
```

Requires Python 3.12 or newer.

## Reporting bugs

Use **Help → Report a Bug** inside the app (coming in Phase 0), or run `lumacryst report-bug`. Both open a pre-filled GitHub issue that you can review before submitting; LumaCryst never sends data on its own.

## License

LumaCryst is released under the [BSD 3-Clause License](LICENSE).

## Citing

If LumaCryst helps your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff). LumaCryst can also generate citations for the methods and libraries you used in a session.
