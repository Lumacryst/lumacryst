# Changelog

All notable changes to LumaCryst are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org/spec/v2.0.0.html) — while the major
version is 0, a minor bump may change behaviour.

## [Unreleased]

### Fixed
- **A POSCAR could not be saved with a line or plane constraint that is not
  along a cell axis.** The export failed outright. It now saves, writes the
  constraints a POSCAR can hold, and tells you which it could not. Other formats
  that hold no constraints say so too.
- **Adding a spring removed its atoms' line or plane constraints.**
- **Run Log found no energies in a trajectory that had them.** Energies of an
  extended-XYZ run are kept on each frame's calculator, and the reader looked
  only at the frame's info.
- **Export honours the file type you pick.** Choosing PDF and leaving the
  suggested name `structure.png` used to write a PNG. The chosen type now sets
  the suffix.
- **A PDF export is the picture you see.** PDF used to mean the vector drawing,
  which is a different rendering of the scene; that is now its own, clearly
  named choice.
- **Cleave Slab now makes the vacuum you type.** The slab generator only
  promised at least that much and rounded up to whole stacking periods, so 15 Å
  on Pt(111) came out as 22.6 Å. Slabs in existing projects are not changed.

### Changed
- **The toolbar is an even grid of icons.** Every tool is an icon tile of the
  same size, two rows to a group; a group with an odd number of tools leads with
  one double-height tile, so every group is a full rectangle. Every tab now fits
  a 1200-pixel window without scrolling (the widest needed about 2000 before).
  The name, shortcut, description, and the reason a tool is unavailable are in
  its tooltip and the status bar. View → Tool Labels brings the names back.
- Ten tools that had no icon have one, and no two tools on a tab share an icon.
- **Placing adsorbates is now a live preview (D07).** The Adsorption Sites panel
  draws what Place would add as pale atoms in the main view. The arrow buttons
  (or the Left/Right keys) step the preview from site to site, a site type can
  be chosen to step through, and Place (or Enter) adds it. Clicking a marker
  moves the preview there; clicking it again places. Before, one click placed
  at once with no chance to look first.
- **Fill many sites in one step.** "Fill every free site of this type" previews
  and places a whole layer, with an optional minimum distance for partial
  layers; the arrows then shift the layer to its other registries. One Undo
  removes the whole fill. The panel shows how many sites of each type are still
  free, and has a Done button.

### Added
- **Dynamics → Salt Interface (B38, M13, M14)**, for a molten salt on an alloy:
  - *Charges*: formal ionic charges per element, editable, with the total shown
    so you can see whether the cell is neutral. Assigning them makes a LAMMPS
    data file come out with `atom_style charge`.
  - *Profile*: how each element is distributed across the interface, averaged
    over the run.
  - *Dissolved*: which alloy atoms have moved out into the salt, frame by frame,
    with a button to select them.
  - *Coordination*: how many of one element sit round another (fluorine round
    chromium or beryllium) through the run.
- **Move and rotate the selection with the mouse (B28).** Select atoms, press G
  to move them with the pointer or R to turn them; X, Y or Z locks to an axis.
  The result shows as pale atoms. Enter or a click applies it as one undoable
  step; Esc or the right button cancels.
- **Build → Constraints (B13).** Hold the selected atoms to a line or a plane,
  or tie two atoms together with a spring. Each is drawn in the view as a blue
  guide, and a relaxation run from the app honours them.
- **The energy graph follows playback (M12).** In Dynamics → Run Log, "Read the
  open trajectory" now draws a marker on the frame in the view; it moves as the
  trajectory plays, and clicking the plot goes to that frame.
- **View → Scene (E18).** A panel listing the unit cell, the bonds and each
  element with tick boxes to hide them; double-click an element to select it.
- **Molten salts in Fill a Region (B37).** Choose FLiBe (2 LiF : 1 BeF2),
  FLiNaK, NaF-BeF2 or LiF-BeF2-ZrF4 and the region is filled with the formula
  units in the right proportion at a density near 700 °C, which you can change.
  Impurities for corrosion studies are added by name and count: CrF2, CrF3,
  FeF2, NiF2, MoF3, HF, TF (tritium fluoride), H2O, BeO, Li2O, UF4, Te, Cr.
  The result is a starting point for molecular dynamics.
- **Build → Fill a Region (B37).** Fill the whole cell, the vacuum above a slab,
  or a range you choose with an element or a molecule (water, CO2, argon…), by a
  number of copies or a density in g/cm³. Copies get random orientations and
  keep a closest distance from everything else; what does not fit is reported,
  not forced in. It makes a starting point for a relaxation or MD run.
- **Export Image: white background.** A tick box saves on white whatever the
  canvas colour, and is on by default when the canvas is dark. The view is not
  changed.
- **Export Image: more formats.** JPEG, TIFF, and a PDF holding the same picture
  as the PNG, beside the vector drawings. The path tracer saves TIFF, JPEG and
  PDF too.
- **Play a reaction path (B16).** Electronic → Interpolate a Path has a "Play
  the path" button: the images open in a new tab and play from the first to the
  last and back. The timeline has a "Back & forth" switch for any trajectory.
- **A path from a moved selection.** Select atoms, choose an axis and a distance
  (one cell length by default), and that becomes the other end of the path: an
  adsorbate hopping to the next site, or a particle travelling down a nanotube.
- **Slab position (D01).** Cleave Slab and Build → Surface can put the slab at
  the bottom of the cell with all the vacuum above it, instead of centred. The
  cell and the vacuum are the same either way; the preview shows the choice.
- **Build → Interstitials (B11): place interstitials with a live preview.** Every
  interstitial site of the structure is marked, coloured by type. The arrows step
  a pale preview atom from site to site, a site type can be chosen, and Place
  adds it; keep pressing Place to add several. "Fill every free site of this
  type" adds many in one step, optionally kept a minimum distance apart. "At
  coordinates" places at a typed Cartesian or fractional position. While the
  panel is open the atoms are drawn small so the sites inside the crystal can be
  seen; display settings are not changed.
- Interstitial sites are now found on large supercells: the old search refused
  anything over 400 atoms, the new one lists every site of a 6,900-atom cell in
  about two seconds, and also works on a cell that already holds a defect.

## [0.1.0] — 2026-12-05

First public pre-release: the first build that installs without a Python
toolchain. Phases 0 through 3 of the development plan are complete — 170 of the
211 planned features — and the remaining 41 are the P4 and later rows
(phonons, Fermi surfaces, OVITO-style structure identification, volume
rendering, dislocations).

Treat it as a pre-release. It is tested — 1294 automated tests, 15 validation
suites checking physics results against reference codes and published values, on
Windows and Linux every commit and macOS nightly — but it has had very little
use by anyone who did not write it, and the installers are unsigned.

### Structures and files
- Reads 77 formats and writes 59, taken from the installed ASE at run time
  rather than a hand-written list; VASP outputs (vasprun.xml, OUTCAR, PROCAR,
  CHGCAR and relatives), cube and XSF grids.
- Trajectories of any size: frames are indexed by byte offset, the first frame
  is drawn before the rest have been read, and the index continues on a
  background thread. Compressed trajectories (`.gz`, `.bz2`, `.xz`) too.
- Reading over a remote mount keeps several requests in flight, decided by
  timing the first block, so a far-away filesystem is not held up by latency
  while a local disk pays nothing. `lumacryst benchmark-read` measures yours.
- Projects (`.lumacryst`) save the pipeline, the view and the data files.

### Building and editing
- Bulk crystals, space-group input, slabs with terminations, nanoparticles,
  nanotubes, ribbons and wires, moiré bilayers, grain boundaries, interfaces,
  van der Waals stacks, polycrystals, carved nanocrystals, point defects,
  passivation, and the usual edits — all as undoable pipeline steps.
- A non-destructive pipeline: every step can be switched off, reordered, edited
  or removed, and written out as a Python script that runs on its own.

### Analysis
- Symmetry, coordination, polyhedron metrics, bond valence, XRD/neutron/SAED
  patterns, STM images.
- Electronic structure: bands, DOS, gaps, effective masses, Bader charges,
  work functions, optical constants, defect formation energies, piezoelectric
  and elastic tensors, equations of state, vibrational thermochemistry.
- Molecular dynamics: RDF, MSD and diffusion, displacements, distributions,
  run logs, trails, and trajectory corrections.

### Rendering
- Real-time GPU rendering of millions of atoms through ray-cast impostors, with
  ambient occlusion, soft shadows and line art.
- A physically based path tracer (Mitsuba 3) with AI denoising, a multi-panel
  figure composer at journal column widths, vector export (SVG, PDF, EPS),
  3D export (glTF, OBJ, STL, POV-Ray) and a self-contained interactive HTML page.

### Workflow
- Ribbon interface, command palette, embedded Python console synced with the
  viewer, plugin system, example gallery and tutorials.
- A chainable headless CLI: `lumacryst in.cif --duplicate 2 2 1 --vacuum c 15
  -o slab.vasp`.
- Database search (Materials Project, OPTIMADE, local ASE databases) and
  "cite what I used", which writes the BibTeX for everything a session touched.

### Privacy and support
- No network call is ever made without a button press. Crash reporting is off
  unless turned on, and sends an allow-listed, path-scrubbed report.
- VASP POTCARs are never bundled; you point LumaCryst at your own library.

### Known limitations
- **The installers are unsigned**, so Windows and macOS warn on first run.
- **No Intel-Mac installer**: Mitsuba and Open Image Denoise publish no wheels
  for it. `pip install lumacryst[gui]` works there, without path tracing.
- `pymatgen-core` is pinned below 2026.12: its 2026.12.3 release cannot build a
  coherent interface in any workable time. Reported upstream; the pin lifts when
  it is fixed.
- MP4 export appears only where the machine already has ffmpeg, which is GPL and
  so is not bundled. GIF and PNG sequences need nothing extra.
- ACAT and icet are not in the standalone builds; `pip install
  lumacryst[catalysis,alloys]` adds them.

[Unreleased]: https://github.com/Lumacryst/lumacryst/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Lumacryst/lumacryst/releases/tag/v0.1.0
