# LumaCryst: free crystal structure software

LumaCryst is a free, open-source desktop program for building, looking at and
analysing crystal structures, on Windows, Linux and macOS. One window takes you
from a structure file or an empty page to a slab with an adsorbate, the inputs for
a VASP or LAMMPS calculation, the band structure or trajectory that came back, and
a figure a journal will accept. This is its user guide.

**[Download LumaCryst](https://github.com/Lumacryst/lumacryst/releases/latest)** ·
`pip install lumacryst` ·
[Source code on GitHub](https://github.com/Lumacryst/lumacryst) ·
[Cite it (doi:10.5281/zenodo.25779112)](citing.md)

![The LumaCryst window: a copper polycrystal coloured grain by grain](images/gallery/grains.png)

## A few things it does

| | |
|---|---|
| ![Nanotube of carbon in BN in MoS2](images/gallery/nanotube_pathtraced.jpg) | ![Ferrite and austenite grains](images/gallery/phases_pathtraced.jpg) |
| Nanotubes with walls of different materials ([Building](guide/building.md)) | Two-phase polycrystals ([Building](guide/building.md)) |
| ![Spin cycloid of CeSiI](images/gallery/cycloid_pathtraced.jpg) | ![Path-traced SrTiO3](images/gallery/srtio3_pathtraced.jpg) |
| Spin cycloids and helices ([Electronic structure](guide/electronic.md)) | Path-traced figures ([Publication rendering](guide/rendering.md)) |
| ![Phonon bands and DOS](images/gallery/phonons.png) | ![Stacking-fault energy](images/gallery/stacking_faults.png) |
| Phonon bands, DOS and thermal properties ([Electronic structure](guide/electronic.md)) | Generalised stacking-fault energies ([Surfaces](guide/surfaces.md)) |
| ![Adatom paths over a step edge](images/gallery/step_paths.png) | ![Adsorption sites on Pt(111)](images/adsorption.png) |
| Adatom diffusion over a step edge ([Surfaces](guide/surfaces.md)) | Adsorption sites with a live preview ([Surfaces](guide/surfaces.md)) |
| ![Find Tool](images/gallery/find_tool.png) | ![The steps behind a structure](images/pipeline.png) |
| Every tool by name with Ctrl+K ([The window](guide/window.md)) | Every edit is a step you can change or undo ([Building](guide/building.md)) |

## Where to start

- [Install LumaCryst](install.md)
- [Your first ten minutes](getting-started.md): open a structure, turn it, select
  atoms, measure, save a picture
- [The window](guide/window.md): the ribbon, tabs, panels and how tools find you

## What you can do

| You want to… | Read |
|---|---|
| Open, save and convert files; work with projects | [Files and projects](guide/files.md) |
| Change how a structure is drawn; export pictures and 3D models | [Viewing and pictures](guide/viewing.md) |
| Build crystals, molecules, nanostructures, defects, interfaces | [Building and editing](guide/building.md) |
| Cut slabs, place adsorbates, surface thermodynamics | [Surfaces and catalysis](guide/surfaces.md) |
| Measure, find symmetry, identify structure, simulate diffraction | [Analysis](guide/analysis.md) |
| Write calculation inputs and read the results | [Electronic structure](guide/electronic.md) |
| Play trajectories and analyse molecular dynamics | [Trajectories and dynamics](guide/dynamics.md) |
| Make publication figures and movies | [Publication rendering](guide/rendering.md) |
| Script it: console, Python export, command line, notebooks, plugins | [Scripting](guide/scripting.md) |

## Reference

- [Every tool](reference/tools.md), with what it does
- [Keyboard and mouse](reference/shortcuts.md)
- [Command line](reference/cli.md)
- [File formats](reference/formats.md)

## Help

- [Troubleshooting, bug reports and privacy](troubleshooting.md)
- [Citing LumaCryst and what you used](citing.md)

> **Inside the app** this guide opens with **Home → User Guide** or the **F1** key,
> and can be searched from the box at the top left.

> **How this guide names tools.** A tool is written as the ribbon tab and the tool's
> name, for example **Build → Supercell**. If you cannot find one, press **Ctrl+K**
> and type part of its name.
