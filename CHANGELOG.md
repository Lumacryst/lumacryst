# Changelog

All notable changes to LumaCryst are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[semantic versioning](https://semver.org/spec/v2.0.0.html) — while the major
version is 0, a minor bump may change behaviour.

## [Unreleased]

## [0.1.3] — 2026-12-30

### Added

- **Fade the host, see the solutes** (E19). View → Colour → **Fade** draws an element, or
  the atoms an expression names, as a veil: impurities, clusters and boundary atoms show
  through however thick the crystal is. Also **Fade These** in Select by Expression.
  Clicks go through faded atoms. Works in saved pictures and in path tracing.
- **Stacking faults in training sets** (R60). A family for potentials meant for
  dislocations and twinning: the intrinsic and extrinsic faults, a twin, and seven frames
  of one {111} half sliding over the other, as made and rattled; I1, I2 and E for hcp;
  also at random-alloy compositions. Unticked by default.
- **Boundary Search** (R49), in **Surface → Boundary Search**: the lowest-energy structure of
  a grain boundary of one element. One grain is shifted over the other on a grid, with
  different numbers of atoms left in the boundary; every candidate is relaxed and ranked, in
  the background. The energies are absolute, from a cell with two copies of the same boundary
  and no surface. With Mishin's copper potential it gives the published 0.905 J/m² for
  Σ5 (310) and 0.022 J/m² for the coherent twin.
- **Thermal Expansion** (R51), in **Electronic → Thermal Expansion**: volume, linear
  expansion, bulk modulus and heat capacity against temperature from phonons at several
  volumes (quasi-harmonic approximation, phonopy). From a potential in the app in the
  background, or from DFT runs written with one k-point mesh and a tight convergence and read
  back. It says how much the answer depends on the outermost volumes.
- **EAM potentials** in every calculator list (I08): *A model file…* takes `.eam.alloy`,
  `.eam.fs` and `.eam` files as LAMMPS reads them, for relaxations, phonons, MD and the
  searches.
- **Segregation** (R61), in **Surface → Segregation**: a solute, or a pair, on every
  distinct site of a grain boundary and of the surface it opens into, substitutional or
  interstitial. Writes the DFT folders with job scripts and reads them back as segregation
  energies, the Rice–Wang embrittling potency, the work of separation with the solute and
  McLean's coverage against temperature.
- **Hydrogen diffusion** (R59), in **Dynamics → Hydrogen Diffusion**: hydrogen on the
  interstitial sites of the open metal or alloy, LAMMPS or GPUMD runs at several
  temperatures with job scripts, and from their frames D(T) and the activation energy with
  error bars taken from the scatter of independent hydrogens, copies and blocks.
- **DeePMD-kit** (R58). Training Files writes DeePMD data and inputs for one model or a
  committee, with a preset from Ito et al. 2025 for hydrogen in fcc alloys; LAMMPS Inputs
  and Write Run Files run them, several at once; Model Errors reads `dp test` and
  `lcurve.out`; and a frozen model works in every calculator list, run by the Python of the
  environment where DeePMD-kit is installed.
- **New Structures** (R58), in the Dynamics tab: training structures from MD runs where the
  models disagree about the forces, sent to the DFT inputs.

### Changed

- **Writing and reading run folders no longer holds the window up** (R62). Equations of
  state, elastic constants, VASP and Quantum ESPRESSO inputs, NEB images, phonon and
  frozen-phonon cells, gamma surfaces, cleavage openings, step paths, boundary shift
  grids, constant-potential series and the potentiostat work in the background, say which
  folder they are at and have a **Stop** button. The POTCAR library is read once per set
  instead of once per folder, which is most of the wait on a network drive.
- **Machine-learned potentials run in a process of their own** (I08). Loading PyTorch
  and MACE held up the window for the first seconds of a relaxation; now the view turns
  smoothly throughout. The same goes for MD, phonons, vibrations and the searches. The
  model stays loaded for the next run and gives its memory back after 15 minutes
  without work, and if it crashes or runs out of memory the window stays open and says so.

### Fixed

- **MACE-MP in Help → Add-ons on Windows** (P01) no longer has to build `python-hostlist`,
  which failed on one computer and stopped the install. MACE uses that package only for
  training on a SLURM cluster. When another package cannot be built, the add-on log now
  says why.
- **CHGNet in Help → Add-ons without a C++ compiler** (P01). CHGNet has no ready-made
  package for the Python inside the installers, so installing it needed a compiler. Its one
  compiled part is now left out; the results are the same.
- **The buttons inside the windows on large structures** (I04), pressed one by one on a
  polycrystal of 19,000 atoms. Bicrystal, Spin Spiral and Pair Distribution no longer run
  out of memory. Ring Statistics, Pores, Structure Factor, RDF, Short-Range Order and
  Similarity work in the background above 2,000 atoms, with their progress and a **Stop**
  button. Phonons, Training Files and Hydrogen Diffusion say at once that they start from a
  unit cell, and Roll refuses a crystal so thick that its atoms would land on each other.
- **A quick double-click on an atom centres the view on a slow computer too** (G01). When
  both clicks came before the view was drawn again, nothing moved and the atom was
  deselected.
- **Tools no longer freeze the window on a large polycrystal.** *MAGMOM / +U*, *VASP
  Inputs*, *QE Inputs* and *k-Points* (minutes or more on 20,000 atoms) open in about a
  second; so do *Bicrystal*, *Stacking Fault*, *Roll / Bend*, *Fill a Region*, *vdW Stack*,
  *Clusters* and *Surface Mesh*. Tools that start from a crystal's symmetry (*Symmetry*,
  *Cleave Slab*, *Point Defects*, *Grain Boundary*, *Brillouin Zone* and others) are greyed
  out above 2,000 atoms, *XRD Pattern* above 1,500 and *Bond Valence* above 1,000, and say
  so. Every tool was opened on a polycrystal of 77,000 atoms to check.
- **Unsaved tabs kept after a crash are not lost with their list** (R31). When the list of
  tabs in the recovery folder was damaged, or another program held it at that moment, the
  whole folder was deleted at the next start. The tabs are now offered without the list, or
  left for the start after.

### Known limitations

- **Segregation** and **Hydrogen Diffusion** are checked on made-up data and closed forms,
  not yet against published DFT energies or the measured barrier of nickel.
- **Boundary Search** takes one element and does not find structures that spread over
  several cells of the boundary (split kites).
- **Thermal Expansion** leaves out part of the anharmonicity: for copper the expansion comes
  out about a seventh smaller than from molecular dynamics with the same potential.

## [0.1.2] — 2026-12-30

### Added

- **Spin spirals** (L05): **Electronic → Spin Spiral** builds a cycloid, a helix or a
  spiral in any plane from its propagation vector, circular or elliptical. An
  incommensurate k is replaced by the nearest fractions, in the supercell that repeats
  them, and the dialog says how far they are from the k asked for. The moments are
  drawn as arrows, seen face-on, with the other atoms hidden; the spiral stays a step
  of the pipeline. VASP inputs of a spiral are non-collinear (`LNONCOLLINEAR`, three
  numbers per atom in `MAGMOM`, `vasp_ncl`). The example **CeSiI spin cycloid** is the
  cycloid refined from neutron data by Okuma et al. (2021).
- **Multi-walled nanotubes of several materials** (R52, Build → Nanotube, *Wall
  materials*): a carbon tube inside a boron nitride tube inside an MoS₂ tube, or any
  hexagonal sheet that is open (WS₂, a relaxed sheet). Thick sheets are rolled with each
  layer at its own radius; gaps are measured between the atoms of neighbouring walls;
  **Longest repeat** sets how long the common repeat along the axis may be (short for
  DFT, long for MD), and the axial strain of every wall is shown. Example: **Carbon in
  boron nitride in MoS₂**. Tubes of one element are built as before, atom for atom.
- **CeSiI** (O10), the van der Waals heavy-fermion metal, among the examples
  (Home → Examples, Crystals) and the **From Space Group** examples: P-3m1, with the
  positions refined from neutron powder data at 19.4 K by Okuma et al.,
  Phys. Rev. Materials 5, L121401 (2021).
- **Go on drawing an open molecule** (B06): the sketcher's **From Canvas** button
  brings in the molecule that is open. A sketch that has not been changed since comes
  back exactly as drawn. Any other molecule is redrawn from its atoms and bonds, with
  bond orders from the usual valences (RDKit's where it is installed), and with the
  hydrogens that filling in would put back left out. **Replace the open molecule**
  builds into the same tab, and Undo brings the old molecule back. Crystals, slabs
  and chains are refused.
- **Structures on a network drive open without holding up the window** (A05, A09). A
  trajectory is read once, on a worker, and a copy is kept on this computer as it goes
  by: frames then come from the copy, and opening the same file again reads next to
  nothing over the network. Copies go after 14 days unused, or past 10 GB together.
  The list of recent files, the crash-recovery copy and the look for unnamed atom types
  no longer make the window wait for the drive either.
- **Crisper solids** (G13): crystals, grain boundaries and polycrystals drawn as
  touching spheres are matte and lit from beside the camera, so every atom is one even
  colour with a clean rim instead of carrying its own bright spot. No slower to draw.
  The new preset **Matte solid** (Render → Presets and Recipes, G07) gives the same look
  to a small cell in one click and adds ambient occlusion in the gaps.
- **Potentiostat run folders** (R44): a Set-up line on the Run page, run in `job.sh`
  after the modules (the controller needs Python 3.8+ with NumPy, which the modules for
  VASP may not give); an `NCORE` in `INCAR.template` that suits the job's size; and the
  VASP command and batch-job fields kept for the next session.
- **Installing MACE on a cluster** in the guide (Dynamics → Training Files): build the
  environment on a GPU node with the job's modules, use PyTorch before 2.16 with
  MACE 0.3 (2.16 removed the TorchScript that MACE uses), and how to spot a file
  system that charges each small file a large minimum. `train.sh` notes the PyTorch
  limit too.
- **`lumacryst collect FOLDER`** (R01): Collect Runs from the command line, writing
  `collected.extxyz` for Training Files → Choose a Set. Run it on the cluster where the
  runs are: reading every `vasprun.xml` over a mounted network share is slow, and
  copying back one small file is not.
- **Set-up line on the Training Files page** (R02): commands run in `job.sh` after the
  modules are loaded, such as `source ~/envs/mace/bin/activate` for a Python
  environment. Both set-up fields (here and in Write DFT Inputs) take several commands
  separated by `;`. The page's batch-job fields are now kept for the next session.
- **Parallelisation for training-set DFT runs** (R01, Write DFT Inputs). Each job's
  size grows with its structure (about one MPI task per four atoms, a power of two, 4 to
  the job's nodes × tasks per node), so the isolated atom no longer holds a whole node.
  The INCAR gets a matching NCORE (automatic, fixed or left out) and KPAR where there
  is more than one k-point. Speed only: the results are the same.
- **Stacking Fault** (R54, Build → Defects). A stacking fault put into a crystal by
  changing its stacking, with no dislocation needed: an intrinsic or extrinsic fault,
  a twin boundary or planes of hcp stacking in fcc, and I1, I2 or E in hcp. In a
  periodic cell (c tilted so that the image carries on the stacking, as Surface →
  Stacking Faults does) or a slab. Checked by the fcc planar-fault classifier naming
  each fault, by counting fcc-like planes in hcp, and by the intrinsic fault's
  energy against the stable fault of the γ-line.
- **Dislocation loops** (R53, Build → Dislocation, *Loop*). A disc of planes taken out
  (a vacancy loop) or put in (an interstitial loop), with the loop's Volterra field
  round it: Frank loops (b = ⅓<111>, a stacking fault inside) in fcc, and perfect
  ½<111> and <100> prismatic loops in bcc. Relax them with a potential before
  analysing them.
- **Multi-walled nanotubes** (R52, Build → Nanotube, *Walls*). Concentric walls of the
  inner tube's family at a spacing (3.4 Å for carbon), periodic with no strain, or
  walls you type, fitted to a common length with the strain shown.
- **Two-phase polycrystals** (R55, Build → Polycrystal, *Two phases*). The grains
  shared between the open crystal and a second one by volume, at random orientations
  or with each bcc grain at the Kurdjumov–Sachs or Nishiyama–Wassermann relationship
  to its fcc neighbour. Each atom's phase is kept as the property `phase`.
- **Subsurface and bottom-face adsorption sites** (R46, Adsorption panel, *Face* and
  *Where*). The octahedral and tetrahedral voids between a slab's first and second
  layers, named by the surface site above them, on either face; an atom placed there
  sits in the void. Surface sites on the bottom face too.
- **GPUMD runs** (R57, Dynamics → LAMMPS Inputs, *Program: GPUMD*). The same tasks
  (minimisation, NVT, NPT, NVE, tensile and shear tests) for a trained NEP model in
  GPUMD: `model.xyz`, `run.in`, `make_curve.py` for the stress-strain curve, and a job
  script for one GPU. Checked against GPUMD's manual and the LAMMPS inputs; not yet
  run with GPUMD.
- **Per-atom properties in expressions.** A structure's numeric per-atom properties
  (`grain`, `phase`, …) can be used by name in selections and colour rules.

### Fixed

- **Labels no longer freeze the window on a large structure** (E10): they are for up to
  1,000 atoms, and the button says so.
- The text on the start-up picture is white, so it can be read.
- **The potentiostat's gain no longer climbs past the point where the voltage swings**
  (R44). The gain follows how one error follows the last, and it still counted the
  climb from open circuit to the target, when every error has one sign, after the
  voltage had reached the target: in a real Mg/water run it rose 20 % a segment
  while the voltage swung round +0.86 V, to 1.55 of each error corrected per segment
  (unstable at 2). Errors before the voltage first crosses a target no longer count
  once it has, and the gain is capped at one whole error per segment by the measured
  dU/dq. The LOCPOT check compares voltages, not their ratio, which read near 0 V as a
  wild factor. To stop a run that is swinging: `"gain"` in potentiostat.json fixes the
  gain (about 0.5 / dU/dq).
- **The potentiostat put charge on the metal the wrong way** (R44). Its charge q was
  set as the Ne layer's, ZVAL = 8 + q/n, on the belief that the extra electrons sit
  on the Ne. They do not: Ne's shell is full, so the electrons that a higher ZVAL adds
  go to the metal, which then turns negative and its voltage falls. The first real
  run (Mg(0001) in 64 H₂O) showed it: the first 0.034 e lowered U by 0.11 V, so the
  controller kept adding charge away from its target. q is now the charge on the
  metal, with ZVAL = 8 − q/n. A run folder from an earlier version carries on with
  the same valences: its state and .csv files have the sign of q turned round, and
  the originals are kept. The automatic check now turns the charge's direction round
  (rather than U's, which the LOCPOT fixes) if the voltage still answers the wrong
  way. The test stand-in had the same mistake built in, which is why the validation
  passed; it now has the physics right, with a check that a reversed cell is caught.
- **Going back to a snapshot** (O09) can be undone again. It used to start a new
  document, which lost the Undo history and the record of how the structure was made.
- **Undo frames the structure again** when its size changes, as the edit itself does.
  Undoing a supercell, or another change of shape, left the structure a speck in a view
  framed for the bigger one until Reset View. Redo, the pipeline editor and the
  History list do the same.
- **Potentiostat runs no longer go on after the electrons stop converging** (R44). The
  first real run (Mg(0001) in 64 H₂O, 140 tasks) blew up in its 83rd MD step: RMM-DIIS
  (`ALGO = Fast`) stopped converging, VASP moved the atoms on unconverged forces, and
  the temperature went from 450 K to 34,096 K and then infinity. Run folders now use
  `ALGO = Normal` (Davidson). After each segment the controller counts the electronic
  steps that reached NELM and looks for a runaway temperature: it logs which steps, and
  refuses a segment whose atoms ran away, instead of building the run on it.
- **MACE training files use the final model** (R02). Trained from scratch, MACE writes
  `model.model` (the best checkpoint from before its energy-weighted second stage) and
  `model_stagetwo.model` (the end of training). `train.sh` evaluated the test set, and
  pointed the LAMMPS export, at the first, so Model Errors showed energies before their
  refinement: in a copper test, 279 meV/atom on a volume cell against 98.7 for the
  final model. Both now use `model_stagetwo.model`, as does Write Run Files' default.
- **Write DFT Inputs and Collect Runs no longer freeze the ML Potentials window** (R01).
  On network storage, such as an HPC file system mounted on your computer, writing a
  training set's folders took long enough that the window stopped responding, with the
  folder dialog still painted on it. Both now run in the background, with a progress
  bar and a Stop button under the pages. Each set also does far fewer file operations:
  the POTCAR library's folder listing and headers are read once, not for every
  structure, and the job scripts are chosen without reading the inputs back.
- **Training-set DFT inputs** (R01) now write `LREAL = .FALSE.` in every structure.
  Before, the supercells got `LREAL = Auto` and the isolated atom `.FALSE.`, so one
  training set mixed two settings, and real-space projection added noise to the
  forces a model learns from.
- **Training-set k-point meshes** (R01): every strained copy of the bulk supercell
  (volume, shear, rattle, vacancy, alloy and MD structures) now gets the unstrained
  supercell's mesh. Before, each mesh came from its own cell, so at some spacings one
  volume cell crossed a rounding threshold (copper at 0.20 Å⁻¹: 4×4×4 at −4 %, 3×3×3
  for the rest), a step in the energies. Slabs keep their own mesh.
- **Training Files' GPUMD run** (R02) used `dump_exyz`, which GPUMD no longer has; it
  is now the NVT task of the GPUMD writer, with `dump_xyz`.
- **Analyze → Dislocations missed interstitial Frank loops** (N08) wider than a few
  atoms: the plane in the middle of their extrinsic fault was taken for a grain of its
  own, so the loop read as a grain boundary. That plane now takes the orientation of
  the crystal round it.

- **A slab from Cleave Slab made rectangular** (B27, Rectangular Cell or Orient
  Crystal) had atoms on top of each other and others missing, for any surface whose
  first cell vector was not already along x, such as FCC (111), (311) and (210). The
  atoms now turn with the cell, and the new cell is filled from whole lattice
  translations, so it always holds every atom (Cu(111) gave 11 of 12, Fe(311) 85 of
  88). Wires along a direction (B20) are filled the same way. The Python script that
  a pipeline exports does the same as the app.

## [0.1.1] — 2026-12-25

### Added

- **LAMMPS Inputs** (R56, Dynamics → LAMMPS Inputs). A folder LAMMPS runs as it
  stands: the structure, an input script and, if wanted, a SLURM or PBS job script.
  Tasks: energy minimisation with or without the cell, NVT, NPT or NVE dynamics, and
  tensile and shear tests at a constant strain rate that write the stress-strain
  curve in GPa. Potentials: EAM, MEAM, Tersoff, Stillinger–Weber, a trained MACE or
  NEP model, or your own lines. Held atoms stay still, slabs keep their vacuum.
  Checked by running every task in LAMMPS against ASE's calculators and the
  potential's elastic constants.
- **Welcome page** (O13). With no structure open, the window shows recent files with
  a picture of how each was left (the last four; files deleted or moved since drop
  out of the list), four examples to open with one click and what is new,
  each line with a link to its tool. Help → Welcome Page shows it at any time; a tick
  box turns it off.
- **Smooth camera moves** (G21). Along a/b/c, [uvw], (hkl) and Reset View turn the view
  in a third of a second instead of jumping. Double-click an atom, or View → Centre on
  Selection, to turn the view about it. View → Smooth Camera Moves turns gliding off.
- **Copy Picture** (G22, Ctrl+Shift+C): the view on the clipboard, to paste into
  slides, a document or a message.
- **Atom under the pointer** (H15): rest the pointer on an atom and the status bar
  names it, with its position, bonds, the kind from Identify and properties such as
  charge, moment or force.
- **A note when a long job ends** (O14): relaxations, phonons, vibrations, SQS
  searches, MD runs and path traces put up a note in the corner with a button to the
  result; when LumaCryst is behind another program the taskbar is flagged and the
  system shows the message.

- **Showcase** (G20). After 20 s without input the structure in the current tab turns
  slowly while captions name what is in it (cell and density, space group if known,
  the local structure after Identify, minority elements), lighting up the atoms each
  is about and dimming the rest. The mouse or a key stops it and puts the view back
  exactly; nothing in the document changes. Only while LumaCryst is in front and
  idle (no dialog, playback or live path trace). Render → Showcase When Idle (on by
  default, remembered) and Render → Showcase Now.
- **fcc planar faults** (N02). Analyze → Identify, method *fcc planar faults*: template
  matching, then every hcp-like atom of an fcc crystal named by its fault from the
  number of adjacent hcp-like {111} layers: twin boundary (one), intrinsic stacking
  fault (two), extrinsic stacking fault (two with an fcc layer between), multi-layer
  fault (three or more); isolated hcp atoms at dislocation cores are kept apart. The
  area of each kind is reported, and expressions can select by fault
  (`structure == 'twin boundary'`). Validated on stackings built plane by plane, a
  dissociated dislocation and a Σ3 twin (`validation/planar_faults.py`).
- **A path through a middle point** (B16). Electronic → Interpolate a Path takes an
  optional structure the path must pass through, such as a known or guessed saddle
  point: the path is interpolated to it and on from it, it becomes one of the images
  (the one to climb in a climbing-image NEB, named in the report), and the number of
  images before it can be chosen.
- **Double-click a tab to duplicate it** (A08): the same structure, steps, history,
  look and view in a new tab beside it, which then goes its own way.
- **Colour rules** (E09, E11). A selection expression, a colour and a legend name,
  drawn over the element, property or structure colours, as OVITO's select-then-assign-
  colour but kept with the project, on every frame and from one structure to the next.
  Make one from Home → By Expression → *Colour These…* or edit the list under
  View → Colour. Expressions gain the name `structure`, the label from the latest
  Analyze → Identify (`structure == 'other'` is the grain-boundary atoms after PTM), and
  the legend counts each atom once, so "Bulk Fe", "GB Fe", "Mn" and "P" add up.
- **Radiation damage** (Dynamics → Radiation). *Recoil Atom* gives a primary
  knock-on atom its energy and direction to start a displacement cascade. *Cascade
  Damage* counts Frenkel pairs through a run against a reference crystal, sizes the
  vacancy and interstitial clusters, and estimates displacements per atom by NRT
  and arc-dpa.

- **Analyze → Set Distance / Angle**: type the distance, angle or dihedral of the
  atoms picked; the last atom moves, alone or with what is bonded to it.
- **Nanowire** and **Nanoribbon** can be cut from the structure that is open, a
  compound as well as an element.
- **Surface → Rectangular Cell** for hexagonal and oblique surface cells.
- Vibrations run in the background, with progress and Stop.
- The program starts about a third faster: libraries that are only needed once a
  structure is open are loaded then, not at the start.
- The user guide is online at <https://lumacryst.github.io/lumacryst/>.
- The two GPL plugins (TEM / STEM images with abTEM, Boltzmann transport with
  BoltzTraP2) are on PyPI and can be installed from **Help → Add-ons**.
- **Machine-learned potentials** (Dynamics → ML Potentials): a training set built
  from the open crystal by a stated recipe, DFT inputs for every structure and the
  finished runs collected; training files and batch scripts for MACE and NEP
  (GPUMD); run files for LAMMPS and GPUMD; energy, force and stress parity and
  learning curves of a trained model. For concentrated and high-entropy alloys, a
  *random alloy* family draws compositions inside ranges per element (for example
  Nb, Mo, Ta, W each 5-35 at%) with Vegard volumes, alloy vacancies and alloy
  surfaces. Frames of your own MD runs are collected every Nth step and kept
  together when the set is split. MACE can be fine-tuned from a foundation model
  (MACE-MP-0, MPA, OMAT, MATPES, or a file), multihead or plain. A MACE model you
  trained can be chosen in every calculator list (Quick Relax, Vibrations, Phonons,
  Run MD and the rest) and on the command line.
- **Electrochemistry**: Surface → Constant Potential sets up slabs in an implicit
  electrolyte (VASPsol or Environ) and reads the electrode potential, surface charge,
  potential of zero charge and capacitance from the runs; Surface → Double Layer
  gives water density and orientation, the charge and the potential drop at an
  electrode–water interface over a run.
- **QE Inputs** (Electronic → Setup, and `lumacryst qe-inputs`): Quantum ESPRESSO
  inputs with the same choices as VASP Inputs. pw.x relaxations and scf runs; band
  structures (scf, bands on the standard path, bands.x); densities of states (scf,
  nscf with tetrahedra, dos.x, projwfc.x). Magnetic orders as species, +U as a
  HUBBARD card, D3, the slab dipole correction and charged cells. Pseudopotentials
  come from your own folder (SSSP, PseudoDojo, pslibrary or others), with their
  suggested cutoffs, and are copied into the run with a `run.sh`. Every task was run
  with Quantum ESPRESSO 7.6.
- **Learn from Data** (Dynamics → Machine Learning): random forests, gradient
  boosting, Gaussian processes, neural networks and other models on a table of your
  own data (CSV, Excel, text). Compositions become element fractions and alloy
  descriptors (ΔS_mix, δ, Δχ, VEC). Models are compared by cross-validation,
  explained by permutation importance and partial dependence, and used to predict
  new rows with an uncertainty and a flag for rows unlike the training data.
  Comes with an example table of 300 alloys. The *ML Potentials* group is now
  *Machine Learning*.
- **Computational potentiostat** (Surface → Potentiostat), after Surendralal,
  Todorova, Finnis and Neugebauer (Phys. Rev. Lett. 120, 246801, 2018): a metal slab
  in water or a molten salt with a charged Ne counter electrode; a VASP run folder
  whose controller holds a constant voltage, a sweep or a table of voltages during
  ab initio MD and resumes after the wall time; and the voltage, charge, current and
  interface species (OH, O, H, H₂, H₃O⁺, dissolved metal) read back.
- **Surfaces and defects**: near-surface alloys; cleavage, work of separation and
  Griffith toughness; generalised stacking-fault energies (γ-lines and surfaces);
  adatom paths over a step edge and the Ehrlich–Schwoebel barrier.
- **Bicrystals**: the box fitted to a coincidence angle (no seam), a second grain
  from another crystal, and Grain-Boundary Energy reading finished runs.
- **Electronic → Superconducting Tc** (McMillan and Allen–Dynes, from typed numbers
  or an α²F table) and **Electronic → Soft Modes** (follow an imaginary phonon into
  the distorted structure, with its energy curve and space group).
- **LAMMPS cascade inputs** from a recoil set-up; a LAMMPS dump with atom types only
  asks which element each type is.
- **Crash recovery**: unsaved tabs are kept a few seconds after each change and offered back if
  LumaCryst did not close properly.
- The window is built about 0.3 s faster (icons are drawn when first shown).

### Fixed

- **Double-clicking an atom** now centres the view on it. Centring only
  worked from the right-click menu: pygfx makes a double-click only when both clicks
  hit the same object, and the first click redraws the selected atom as a new one.
- The user guide's View → Colour section said the window simulates how colours look
  to colour-blind readers; it checks them and names the pairs that clash.

- **Lattice planes** showed nothing after Preview or Add. The window opened on
  (1 1 1) at 1 d, which the default view sees almost edge-on, and (1 0 0) at 1 d
  lies on a face of the cell. A new (h k l) now goes through the middle of the cell,
  the window opens on (1 1 0), says when a plane is edge-on or misses the cell, and
  *Face It* turns the view to look straight at the plane.

- **Path tracing with Mitsuba 3.10**, released this month: it failed on every
  structure with bonds or isosurfaces (Mitsuba changed how a triangle mesh is made),
  and a transparent background came out opaque (the lights showed). Both Mitsuba
  3.9 and 3.10 now give the same picture.

- **Quick Relax** uses LBFGS in place of BFGS past 500 atoms, and the window picks it
  for such structures. BFGS keeps a matrix that grows with the square of the atoms:
  the guide's split dislocation (3,750 atoms) ran for many minutes and now relaxes in
  under a minute. The guide's worked example says so and gives the numbers it
  reaches.

- **Slices → Export Figure** saves the file type chosen even when the name typed ends
  in another (``slice.png`` with PDF chosen now writes ``slice.pdf``), offers PDF
  first, and has a *Resolution* choice, 1×, 2× or 4× the plot on screen, with the
  size in pixels.
- **Tight layout** in a plot's *Configure subplots* button failed with a traceback on
  plots with a colour bar (slices, STM, diffraction maps). Those plots set their own
  margins, and the button now says so. The toolbar's own **Save** button in every
  plot keeps the file type chosen too.
- In **space-filling**, noble gases are drawn at their van der Waals size. A
  potentiostat's Ne layer was drawn from neon's covalent radius (0.58 Å) and looked
  full of holes; the neon atoms now nearly touch, as they do in solid neon.

- A cluster or nanoparticle that sticks out of its non-periodic box (for example one
  centred on the box's corner) no longer hangs LumaCryst for minutes and uses
  gigabytes of memory when it is opened or a trajectory of it is played. Bonds and
  every other neighbour search now stretch a non-periodic box to enclose the atoms
  before searching; the neighbours found are the same.

- The NEP lines in the LAMMPS run files of Training Files (R02) follow NEP_CPU's
  current interface: `pair_style nep` and the model file on the `pair_coeff` line
  with the element of each type.

- **From the owner's test, 21 Dec (evening).**
  - The window opens a little larger (1290 × 890, within the screen).
  - The welcome page shows one row of the last four files and one row of four
    examples, with smaller pictures, in the middle of the window.
  - View → Along a/b/c, [uvw] and (hkl) keep the zoom and the point looked at; only
    Reset View frames the whole structure again. They no longer build the scene again
    first, which took about two seconds with bonded neighbours drawn.
  - Turning the view while a relaxation runs is smooth: the relaxation's picture
    waits while the mouse is held or the wheel turns, and the window takes the
    interpreter back from the job in 1 ms turns instead of 5.
  - A note that a job has ended comes only when its tab, or its window, is not the
    one you are looking at.
  - A closed Identify Structure panel stays closed when you come back to its tab.
  - Adsorbate and interstitial previews are drawn at ball-and-stick size in the
    space-filling style (a CO was one lump on its site).
  - Nanoribbon names the open structure and says why it cannot be used when it is a
    bulk crystal: a ribbon is cut from a sheet, so cleave a slab first (a slab of a
    compound such as rutile works).
  - **Dynamics → Training Set → Write DFT Inputs** first asks for the VASP settings
    (functional, spin, U, dispersion, cut-off, k-spacing) and a job script, remembers
    them, and writes a `job.sh` in every folder and `submit_all.sh`, which skips runs
    that have finished. Surface structures get the dipole correction; isolated atoms
    are spin polarised, as a reference energy needs.
  - Export Image at 4× saved nothing on some graphics cards: pictures above 4
    million pixels are no longer drawn at twice their size first (42 million pixels
    did not fit in the card's memory), and a failed export now says why.
  - Export Image offers PDF first (structure.pdf), and the type chosen in the file
    dialog decides the file's ending even where the desktop's dialog gives back only
    the type's name.
  - The log notes when the window stops answering for more than a quarter of a
    second, with what it was doing (Home → About LumaCryst → Open Log Folder), to
    find stutters that happen on one machine only.
  - **Training Set, random alloys:** every element of the ranges is now also put
    alone on the alloy's lattice (pure Mo, Ta and W beside the open Nb: as made, ±2
    and ±4 % volume, two rattles and a vacancy; *Each element alone too*), and each
    surface is made at six compositions instead of two, set beside it (*Alloy surfaces
    per face*). A 300-composition NbMoTaW set had 96 % of its atoms in alloy bulk and
    0.4 % in alloy surfaces; 80 compositions now give 79 %, 6 % pure ends and 4 %.
  - The user guide has a worked example for *fcc planar faults*: a copper edge
    dislocation relaxed with EMT splits into two partials with about 60 atoms of
    intrinsic stacking fault between them.
- **Faster building and first openings** (owner's report, 21 Dec).
  - Polycrystals are built about seven times faster: a k-d tree for the grains, the
    merging and the closest pair (41,600 atoms: 0.65 s, was 4.7 s). The window used to
    build each one twice.
  - Bonds in large box-shaped cells come from a k-d tree too, with the same bonds,
    about eight times sooner.
  - The Wulff window builds the nanocrystal or polycrystal in the background with a
    progress bar, disables both buttons until it is done, and closes when the result
    is on the canvas.
  - pymatgen, ASE's builders and the input writers load in the background a few
    seconds after start, so VASP Inputs, QE Inputs and Bulk Crystal open at once the
    first time (VASP Inputs 0.13 s, was 1.4 s here).
- **Large structures open solid from 500 atoms** (E01), not 10,000: a 5,000-atom
  bicrystal and a 973-atom dislocation drawn as balls and sticks could be seen
  through. From the same size, starting magnetic moments are no longer drawn as an
  arrow on every atom (View → Vectors still draws them, and a run's moments show).
- **Fixed atoms keep the colour chosen for them** (E09): they are muted grey only in
  element colours, not when atoms are coloured by the identified structure, a
  property or a colour rule (the fixed outer shell of a built dislocation showed grey
  where "other" was set to white).
- **Bulk chromium is antiferromagnetic** (B01): the conventional bcc cell gets ±0.6 μB
  starting moments, drawn as up and down arrows (ASE gives moments to Fe, Co and Ni
  only); for the primitive cell the Bulk Crystal dialog says to build the cubic one.

- **Build → Grain Boundary is about ten times quicker** (B18). Each click spent about
  2 s listing planes that had been listed before; the lists are kept, a choice is built
  once it has settled (not for every row passed with the arrow keys or every digit of an
  axis), and a boundary already built comes back at once. Measured here: a new choice
  0.2 s (was 2 s), going back to one instant (was 2 s), a new axis 0.4 s (was 4.5 s).
  A Σ now opens on its symmetric tilt plane, and the dialog shows the report's notes.
- **Build → Grain Boundary listed the wrong planes for an angle** (B18). pymatgen lists
  the planes of a rotation in the opposite sense to the one it builds, so the plane
  offered as the symmetric tilt was not one: Σ5 (2 1 0) chosen at 36.87° gave a Σ20
  cell. The list now shows what is built (every listed symmetric tilt up to Σ11 about
  [001], [1 -1 0] and [111] is checked by building it). A plane taken from a paper is
  built at the angle of its Σ that makes it the symmetric tilt (Σ11 (1 1 3) about
  [1 -1 0] at 129.52°, papers' 50.48°), and the report says so; a cell larger than its
  Σ needs is pointed out. Found by the owner rebuilding Σ5(210), Σ9(221) and Σ11(113)
  boundaries in fcc Fe.

- MACE loads again from Help → Add-ons: PyTorch 2.16 removed what e3nn, which MACE
  uses, needs. MACE, CHGNet and ILMlip are now held below PyTorch 2.16 and share one
  copy; packages an earlier add-on brought are no longer pinned when the next one is
  installed.
- The Transport plugin is marked *Needs a pip install* in Help → Add-ons of an
  installed app, which cannot compile it, instead of failing after Install.
- The log records how long each stage of start-up took.
- Adsorption sites at the foot of a step were missed on terraces wider than about
  five rows.
- The PotEng and KinEng columns of a LAMMPS log were not recognised.
- On Windows, files written for a cluster (training files, cascade inputs) used the
  system code page and CRLF line ends; they are UTF-8 with LF now.
- Buttons in the Cleavage, Stacking Faults, Step-Edge Paths and Soft Modes windows
  had their labels cut short.
- Installing the transport plugin failed after minutes of compiling when Python's
  header files were missing; Help → Add-ons now checks for them and for a compiler
  first, and names the package to install.
- A random-alloy cell in the training set got one vacancy per atom; disordered
  cells now get two per element.
- Evaluating a MACE model file on a test set loaded the model once per structure.
- Version 0.1.0 is archived on Zenodo, doi:10.5281/zenodo.25225680; the DOI is in
  `CITATION.cff` and the README.

## [0.1.0] — 2026-12-15

The first release. Every one of the 233 features in the project's inventory is
built: 231 in LumaCryst itself and two, which rest on GPL software, as separate
plugins. It installs without a Python toolchain on Windows, macOS (Apple silicon)
and Linux.

Treat it as a first release. It is tested (more than 1,600 automated tests, and
45 validation scripts that check physics results against reference codes,
published values and closed forms, on Windows and Linux at every change), but it
has had very few users, the installers are unsigned, and several readers have so
far only seen files written in the documented layout rather than real output
(listed under *Known limitations*).

### Structures and files
- Opens about 77 formats and saves 59 (whatever the installed ASE supports), VASP
  outputs (`vasprun.xml`, `OUTCAR`, `PROCAR`, `CHGCAR` and relatives, `WAVECAR`),
  cube and XSF grids, LOBSTER COHP files, and CIFs with partial occupancy.
- Trajectories of any size: the first frame is drawn at once and the rest are
  indexed in the background; compressed files too. Reading from a slow remote
  mount never fetches the same bytes twice; `lumacryst benchmark-read` measures
  your storage.
- Projects (`.lumacryst`) keep the steps, the look, the camera and the data files.
- Every opened file and built structure has its own tab, with its own history.

### Building and editing
- Crystals from prototypes or from a space group and Wyckoff positions; any
  setting of a space group; molecules from a library, from SMILES or from a
  sketch.
- Slabs with terminations, stepped and kinked surfaces, reconstructions;
  nanoparticles, carved nanocrystals, wires, tubes, ribbons; moiré bilayers,
  interfaces by lattice matching, van der Waals stacks.
- Point defects, interstitials with a live preview, grain boundaries,
  dislocations, cracks, polycrystals, bicrystals at any angle (axis by [u v w],
  rigid shifts, grain-boundary energy); special quasirandom structures (any composition, in the
  background, several ranked candidates, by icet or ATAT's mcsqs) and
  enumerated orderings; core–shell models.
- Editing by numbers or with the mouse, constraints, strain and stress, filling a
  region with molecules or a molten salt, passivation, tidy-up tools.
- A non-destructive pipeline: every change is a step that can be undone, switched
  off, edited, reordered, or written out as a Python script.

### Surfaces and catalysis
- Adsorption sites on any slab or particle; adsorbates placed with a live
  preview; random, enumerated and searched adlayers; coverage read back from a
  relaxed structure.
- Surface energy, adsorption energy against coverage, ab initio thermodynamics
  phase diagrams, free-energy corrections, reaction diagrams, d-band centres,
  Wulff shapes; the computational hydrogen electrode, surface Pourbaix diagrams
  and volcano plots.

### Analysis
- Measurements, symmetry and Wyckoff positions, symmetry elements drawn in the
  cell, coordination, polyhedron metrics, bond valence, structure comparison.
- Simulated powder X-ray and neutron diffraction, electron diffraction, LEED
  patterns, STM images, pair distribution functions, EXAFS shells, infrared
  intensities.
- For large simulations: polyhedral template matching and other structure
  identification, grain segmentation, dislocation analysis in fcc, bcc, hcp and
  diamond crystals with partials, ring statistics, Voronoi analysis, short-range
  order, pores and channels, surface meshes.

### Electronic structure and properties
- VASP input wizard with your own POTCARs, k-points, magnetic orders, hybrid band
  structures, job scripts; inputs for fifteen other codes; quick relaxation,
  vibrations and short molecular dynamics with EMT or a machine-learned potential.
- Bands, projected DOS, gaps, effective masses, Brillouin zones, Fermi surfaces,
  band unfolding, 3D bands, COHP, Berry curvature and spin texture.
- Isosurfaces, slices, direct volume rendering, density differences, Bader
  charges, wavefunctions, work functions, potential alignment.
- Equations of state, elastic constants and anisotropy, phonons, optical
  constants, piezoelectric tensors, magnetic moments, anisotropy and exchange
  constants, defect formation energies, phase and Pourbaix diagrams.
- Phonons computed in the app run in the background with a progress bar and
  Stop; every mode at Γ can be exported as a table and as animations.
- Path tracing no longer slows down with the number of atoms: a structure of
  tens of thousands of atoms starts rendering in seconds.

### Trajectories and dynamics
- Playback with a timeline; RDF, MSD and diffusion, displacements, bond
  distributions, clusters, vibrational DOS, structure factors, atomic strain, run
  logs, trails, movies; corrections such as unwrapping and drift removal.

### Rendering
- Real-time rendering of millions of atoms, with ambient occlusion, soft shadows
  and line art; five drawing styles; materials and lighting presets.
- A physically based path tracer (Mitsuba 3) with denoising, depth of field, a
  shadow-catching floor, environment lighting, and a live mode in the view.
- Multi-panel figures at journal column widths, vector drawings (SVG, PDF, EPS),
  3D models (glTF, OBJ, STL, POV-Ray), a self-contained web page, recipes that
  reproduce a look exactly, colour-blind checks.

### Workflow
- A ribbon of 243 tools that greys out what does not apply and says why; a tool
  search (Ctrl+K); a Python console on the open structure; snapshots.
- **A user guide** inside the app (Home → User Guide, F1) and as a website built
  from the same pages.
- **Add-ons** (Help → Add-ons): optional packages installed into the app on request.
- The window in eight languages: English, French, Spanish, German, Korean,
  Swedish, Chinese and Russian (names, labels, tooltips and notes).
- A command line for everything that needs no window, a chainable form
  (`lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp`), a notebook
  view (`lumacryst.jupyter.view`), and a plugin interface.
- Database search (Materials Project, OPTIMADE, local ASE databases) and "cite
  what I used", which writes the BibTeX for what a session touched.

### Separate plugins (GPL-3.0-or-later)
- `lumacryst-abtem`: TEM and STEM image simulation with abTEM.
- `lumacryst-boltztrap`: Boltzmann transport coefficients with BoltzTraP2.
  Both live in `plugins/` and are installed on their own; neither is part of
  LumaCryst, `lumacryst[all]` or the installers.

### Privacy and support
- No network call is made without a button press. Crash reporting is off unless
  turned on. Bug reports open pre-filled in your browser for you to review.
- VASP POTCARs, the `bader` program and ffmpeg are never bundled.

### Known limitations
- **The installers are unsigned**, so Windows and macOS warn on first run.
- **The Linux packages are for Ubuntu 24.04 and 26.04 only**, one `.deb` each; a
  `.deb` does not install on a release older than the one it was built on. On
  other distributions, install the wheel with pip.
- **No Intel-Mac installer**: Mitsuba and Open Image Denoise publish no wheels
  for it. `pip install lumacryst[gui]` works there, without path tracing.
- **Not yet tried on real files:** the readers for a Wannier90 `_hr.dat`, for the
  PROCAR of a spin-orbit run and for the modes of a VASP DFPT run, the exchange
  fit on real runs, and the Materials Project Pourbaix query. All are tested on
  files written in the documented layouts or on model data.
- Dislocation analysis in hcp and diamond is validated on built dislocations
  only, not on relaxed ones.
- The translations were written by Claude and have not been checked by native
  speakers. Text composed at run time (summaries, reports) is in English, as is
  the user guide.
- `pymatgen-core` is pinned below 2026.12: its 2026.12.3 release cannot build a
  coherent interface in any workable time.
- MP4 export appears only where the machine already has ffmpeg.
- MACE, CHGNet, ILMlip and RDKit are not in the installers (the potentials bring
  gigabytes of PyTorch). **Help → Add-ons** installs them into the app. Add-ons has
  been tried on a pip install and through the packaged start-up route, not yet
  inside a real installer. ILMlip is free for noncommercial use only; it was run
  here on a CPU, not on a GPU.
- The first start of an installed app is slow (several seconds) while it compiles
  its Python modules into a cache; later starts are quicker.

[Unreleased]: https://github.com/Lumacryst/lumacryst/compare/v0.1.3...HEAD
[0.1.3]: https://github.com/Lumacryst/lumacryst/releases/tag/v0.1.3
[0.1.2]: https://github.com/Lumacryst/lumacryst/releases/tag/v0.1.2
[0.1.1]: https://github.com/Lumacryst/lumacryst/releases/tag/v0.1.1
[0.1.0]: https://github.com/Lumacryst/lumacryst/releases/tag/v0.1.0
