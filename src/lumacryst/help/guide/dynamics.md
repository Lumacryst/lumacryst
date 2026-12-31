# Trajectories and dynamics

Open a multi-frame file (XDATCAR, extended XYZ, a LAMMPS dump, an ASE `.traj`) and a
**timeline** appears under the view: a slider, play and pause, speed, every n-th
frame, loop, and back-and-forth. Anything you do to the structure (hide atoms,
delete a layer, colour by a property) applies to every frame.

## Playing and cleaning

| Tool | Does |
|---|---|
| **Dynamics → Play** | Plays the run |
| **Dynamics → Clean Up** | Unwraps periodic jumps, holds the centre of mass still, smooths, time-averages |
| **Dynamics → Trails** | Draws the path each atom took |
| **Dynamics → Movie** | Saves the run, or a rotation, as GIF, a PNG sequence, or MP4 if you have ffmpeg |

## Analysis over a run

| Tool | Gives |
|---|---|
| **Dynamics → RDF** | Total and partial g(r), coordination numbers |
| **Dynamics → MSD** | Mean squared displacement and diffusion coefficients |
| **Dynamics → Displacements** | What moved since a reference frame, as arrows |
| **Dynamics → Bond Distributions** | Bond-length and bond-angle distributions |
| **Dynamics → Clusters** | Connected groups of atoms and their sizes |
| **Dynamics → Vibrational DOS** | The vibrational spectrum from the velocities |
| **Dynamics → Structure Factor** | S(q) and its partials |
| **Dynamics → Atomic Strain** | Local shear and volumetric strain against a reference |
| **Dynamics → Salt Interface** | For a molten salt on an alloy: charges, profiles, dissolved atoms |
| **Dynamics → Run Log** | Energy, temperature and pressure against time; click the plot to go to that frame |
| **Dynamics → Distributions** | Histogram, scatter, spatial profile and time series of any property |

If the file does not say how much time separates two frames, the window asks: it is
your MD time step times the output interval.

## Running molecular dynamics in the app

**Dynamics → Velocities** draws starting velocities at a temperature.
**Dynamics → Run MD** runs NVE, NVT or NPT with EMT or a machine-learned potential,
writes frames as it goes (Stop keeps what was written) and opens the run as a new
tab. From a terminal: `lumacryst md`.

This is for short runs that prepare or check a structure. Production runs belong in
LAMMPS or a similar code.

## LAMMPS inputs

*From version 0.1.1.* **Dynamics → LAMMPS Inputs** writes a folder LAMMPS runs as it
stands: `structure.data`, `in.lammps` and, if you tick it, a SLURM or PBS `job.sh`.
Choose a task:

- **Energy minimisation**, of the atoms or also of the cell (`fix box/relax`) to a
  pressure you set, the cell free as one scale, axis by axis, or with its angles. The
  energy and volume per atom are printed at the end of the log.
- **NVT, NPT or NVE** dynamics with a Nosé–Hoover thermostat and barostat, damped
  over 100 and 1000 steps as the LAMMPS manual recommends.
- **Tensile test**: equilibrated at the temperature and pressure first, then
  stretched along x, y or z at a constant strain rate (`fix deform erate`). The
  sides are free (zero lateral stress, the usual test) or held (uniaxial strain).
- **Shear test**: the box sheared in xy, xz or yz at a constant rate.

The tests write `stress_strain.txt`, with the engineering strain and the stress
along the load in GPa, ready to plot; the slope at small strain is the modulus.
Every task ends with `final.data` and `final.dump`, and MD runs write frames to
`dump.lammpstrj` with element names, so **File → Open** reads them without asking
which type is which, and **Dynamics → Run Log** reads `log.lammps`.

For the potential, choose EAM (setfl, Finnis–Sinclair, or one funcfl file per
element), MEAM (the library file, then the parameter file), Tersoff,
Stillinger–Weber, a trained MACE, NEP or DeePMD model, or *Type the lines myself* for
anything else (a hybrid, a Buckingham potential with charges and `kspace_style`).
Give file names as LAMMPS will find them from the folder. *Type order* sets which
element is type 1, 2, …; any order works as long as every element is named.

- LAMMPS boxes are x along the first cell vector, y in the plane of the first two.
  A tensile test along x pulls along *a*.
- Directions the structure is not periodic in are shrink-wrapped, so a slab keeps
  its vacuum. Barostats act on the periodic directions only.
- Atoms held with **Edit → Fix Atoms** get no force and no velocity and are left
  out of the thermostat. Runs that change the box refuse held atoms.
- If the structure has velocities (from **Dynamics → Velocities**), they are kept;
  otherwise they are drawn at the temperature.
- Strain rates are per second. 10⁸ to 10¹⁰ /s is what MD can reach; slower rates
  mean more steps, and the step count is shown before writing.

Checked by running the scripts in LAMMPS: energies and stresses of Cu, Cu-Ni and Si
cells match ASE's EAM and Tersoff calculators. Copper relaxes to the potential's
lattice constant, and the tensile and shear tests give its C11, C44 and Young's
modulus to within 3 %.

### GPUMD

*From version 0.1.2.* Set **Program** to *GPUMD* to run the same tasks with a trained
NEP model in GPUMD, which needs an NVIDIA GPU. The potential becomes the NEP model
file (`nep.txt` unless you name another). The folder holds `model.xyz` (the
structure, which LumaCryst also opens), `run.in`, and, if ticked, a `job.sh` asking
for one GPU. The tasks use GPUMD's own commands:

- minimisation with FIRE, and the box with it (hydrostatically for *Iso*), to zero
  stress: GPUMD does not relax the box to another pressure;
- NVT with a Nosé–Hoover chain (`nvt_nhc`) and NPT with stochastic cell rescaling
  (`npt_scr`), coupled over 100 and 1000 steps; the barostat's elastic constants are
  a rough 100 GPa, as GPUMD needs only their order of magnitude. *Iso* needs an
  orthogonal box periodic in every direction, *Aniso* an orthogonal box, *Triclinic*
  every direction periodic;
- the tensile and shear tests with `deform`, growing the box by the strain rate
  times the time step times its length every step. A tensile test needs an
  orthogonal box: make one with **Surface → Rectangular Cell** or
  **Build → Orient Crystal**.

Held atoms are group 1 in `model.xyz` and are kept still with `fix` in every run;
they count in GPUMD's temperature, which therefore reads a little low. Frames go
to `movie.xyz` and the last structure to `final.xyz`. GPUMD writes pressures, not
the curve, so a test also gets `make_curve.py`: run `python3 make_curve.py` in the
folder after GPUMD finishes, and it writes `stress_strain.txt` from `thermo.out`,
with the stress as minus the pressure, as in LAMMPS.

Not run here, for want of a GPU. The inputs are checked against GPUMD's manual,
against the LAMMPS inputs for the same task (steps, temperatures, couplings, rates)
and for the files they write. Run one test in both programs with the same NEP model
before relying on the GPUMD numbers; the sign of a shear curve especially.

## Hydrogen diffusion

*From version 0.1.3.* **Dynamics → Hydrogen Diffusion** measures how fast hydrogen moves
through a metal or an alloy, and the energy barrier it has to cross. Open the crystal
without hydrogen; a random alloy or an SQS is built first and opened the same way.

*Write Runs…* repeats the cell to at least 10 Å, puts hydrogen on interstitial sites
drawn at random (octahedral, tetrahedral or either, no two closer than 2.1 Å), and
writes one LAMMPS or GPUMD run for each temperature and copy. It asks for the potential,
the run length and the job script once; every run gets its own temperature, sites and
velocities, and the potential is kept once in the top folder. Start with one hydrogen, a
time step of 0.5 fs and frames every 0.1 ps. Choose temperatures at which it hops many
times in a run: for nickel, 700 K and up with a few hundred picoseconds.

*Read Runs…* follows each hydrogen through its frames, takes off the drift of the crystal,
drops the equilibration, and gives:

- **D at each temperature**, from the slope of the mean squared displacement. The error
  is the scatter over hydrogens, copies and four blocks of each run. How straight one
  curve looks says little, because its points are made of the same few hops;
- the **activation energy** and D₀, from ln D against 1/T with each point weighted by its
  error, and D at 300 K with the uncertainty of extrapolating there.

A temperature where the hydrogens moved less than 3 Å, or whose D is not twice its error,
is left out of the line and shown hollow. More copies or longer runs bring it in. Runs of
your own can be read too: folders with a temperature in their names (`800K`), a trajectory
in each, and the time between frames typed in the window.

The MD is classical. Below about room temperature hydrogen tunnels, so the extrapolated
value there is what a classical particle would do.

## Radiation damage

*From version 0.1.1.* Three tools prepare and read displacement cascades. The cascade itself is run
in LAMMPS or a similar code, with a potential that has a proper short-range part.

| Tool | Does |
|---|---|
| **Dynamics → Recoil Atom** | Gives one atom (the primary knock-on atom) a recoil energy and a direction, over the thermal velocities |
| **Dynamics → Cascade Inputs** | Writes the LAMMPS data file and input script for the run |
| **Dynamics → Cascade Damage** | Counts Frenkel pairs through a run, sizes the defect clusters, and estimates displacements per atom |

**Setting up a cascade.** Build a supercell large enough to hold the cascade, draw
thermal velocities (**Dynamics → Velocities**), then use **Recoil Atom**. It starts
on the selected atom, or on the atom nearest the middle of the cell. Give the energy
in eV or keV and a direction, as a crystal direction [u v w] or in Cartesian
components; *Random* draws one evenly over the sphere. A direction off the
close-packed rows, such as [1 3 5], avoids channelling. The dialog shows the atom's
speed and the longest first time step that keeps it under 0.02 Å a step.

**Writing the LAMMPS inputs.** **Cascade Inputs** writes `cascade.data`, which keeps
every atom's velocity, and `in.lammps` into a folder. Choose the potential (EAM,
MEAM, Tersoff, Stillinger-Weber, or type the `pair_style` and `pair_coeff` lines
yourself) and check the type order against the potential file. The script uses
a variable time step (`fix dt/reset`), so the recoil moves at most 0.02 Å a step at
the start and the step grows to the longest you allow as the cascade cools; a
Langevin thermostat on a shell of the box only (*Border thickness*), so the heat
leaves through the edges while the centre evolves freely; and electronic stopping
(`fix electron/stopping`, which needs LAMMPS's ELECTRON-STOPPING package) if you give
a table of stopping power against energy, for example from SRIM. LumaCryst does not
make that table. *Add ZBL* overlays the ZBL repulsion below a set distance, for a
potential without a stiffened core; most potentials made for cascades already have
one. The run stops after the simulated time you set, and the frames go to
`cascade.dump` at fixed intervals of time, with element names, ready for **Cascade
Damage**. A job script for a cluster comes from **Electronic → Job Script**.

**Reading a cascade.** Open the trajectory and choose **Cascade Damage**. A LAMMPS
dump written with `id type x y z` says nothing about which element each type is:
LumaCryst then asks, once per file, filling in what it finds in the `pair_coeff`
line of an input script or the commented `Masses` of a data file in the same
folder. Each atom
is assigned to the nearest site of a reference crystal (the first frame of the run,
or a file of the perfect crystal): a site with no atom is a vacancy, and every atom
beyond the first on a site is an interstitial. The window plots Frenkel pairs
against time or frame, reports the peak and the number that survive, and shows the
size distribution of the vacancy and interstitial clusters in the last frame
analysed. *Select Interstitial Atoms* selects, in the frame shown, the atoms that
share a site. *Export Data* writes both tables as CSV.

**Displacements per atom.** The second tab gives the number of displacements a
recoil produces by the NRT standard and by the arc-dpa model. The recoil energy is
first reduced to the damage energy (the part not lost to electrons), unless you tick
that the energy is already the damage energy. The threshold energy E_d and the
arc-dpa constants b and c are filled in for Fe, Ni, Cu, Pd, W and Pt and can be
typed for anything else. E_d differs between sources, so check the value for your
material.

## Machine-learned potentials

*From version 0.1.1.* The Machine Learning group of the Dynamics tab helps with three steps
of making a potential such as MACE, NEP or a Deep Potential (DeePMD-kit), and with finding
what to add to its data. Its four tools open one window, a page each. Nothing is trained inside LumaCryst: training needs a GPU node, so the window
writes the files and scripts to run there.

**1. Dynamics → Training Set** builds the structures from the open bulk crystal. Its supercell
is the smallest repeat at least 8 Å across. The default recipe:

| Family | What is made |
|---|---|
| equilibrium | The supercell as it is |
| volume | Isotropic strains from −4 % to +4 % (linear), 8 cells |
| shear | 6 cells, each with a random symmetric strain within ±2 % |
| rattle | Random displacements of 2 %, 5 % and 10 % of the nearest-neighbour distance, 4 cells each |
| strain+rattle | 6 cells, a random ±2 % strain and 5 % displacements |
| vacancy | One vacancy on each symmetry-distinct site, as made and rattled twice. A disordered cell (more than 12 distinct sites, such as a random alloy) gets 2 vacancies per element instead of one per atom |
| surface | (100), (110), (111) for a cubic crystal, otherwise (001), (100), (110): at least 8 Å thick with 12 Å of vacuum, as cut and rattled |
| isolated atoms | Each element alone in a 15 Å box: MACE takes its reference energies E0 from these |

Four more families can be ticked:

- *substitution*: type `host guest share`, for example `Ni Cr 0.1`;
- *random alloy*: for high-entropy and other concentrated alloys. Type a range in
  atomic per cent for each element under **Random alloy**, for example
  `Nb 5-35 Mo 5-35 Ta 5-35 W 5-35`, and how many compositions to make (30 by
  default). Typing a range ticks the family. Each composition is drawn inside the
  ranges and adds up to 100 %; a third of them sit at the edges, every element in
  turn at its largest share and another at its smallest. The atoms go at random on
  the open lattice (open bcc W for a refractory alloy; for a compound, only the
  sites of the elements you name), and the cell's volume follows Vegard's law.
  Each composition gives four structures: as made, rattled, strained and rattled,
  and with one vacancy. With *surface* ticked, each surface is also made at six of
  the compositions (`alloy surface`; the number is set beside it). With *Each
  element alone too* (on by default), every element of the ranges that the open
  crystal does not hold is also put on every site of the lattice (`unary`: as made,
  ±2 and ±4 % volume, two rattles and a vacancy), so pure Mo, Ta and W are known as
  well as the open Nb. A potential does not need every composition of your
  screening range: it learns local environments, and these cells cover the
  environments the range holds. 60 to 100 compositions are enough for four
  elements; more cost DFT time without adding new environments;
- *grain boundary*: the Σ5 (310) boundary, cubic crystals only;
- *stacking fault* (from version 0.1.3): for a potential meant for dislocations or twinning, in an fcc or hcp
  crystal of one element. The energy of one close-packed plane shifted over the next sets
  how far a dislocation splits and whether it cross-slips, and no other family contains
  it. The set gets the intrinsic and extrinsic faults and a twin (I1, I2 and E in hcp),
  and seven frames of one half of the crystal sliding over the other, with the unstable
  fault near the middle; each as made (12 atoms) and rattled (48 atoms), 23 structures in
  all. With *random alloy* ticked, the faults are also made at some of the compositions
  (`alloy stacking fault`), as many as set for alloy surfaces;
- *md*: snapshots of a short run at the temperatures you type, with a built-in
  calculator.

Structures above *Largest structure* (200 atoms) are left out, and the summary
names them. The same seed always gives the same set. *Open as Frames* shows the set
as one multi-frame tab, so you can look through it.

*Write DFT Inputs…* writes one single-point VASP folder per structure
(`0000_equilibrium`, `0001_volume`, …), all with the same settings so the energies
can be compared. The POTCARs come from your library, set in
**Electronic → VASP Inputs**. The folder also gets `structures.extxyz` and `recipe.json`.

The dialog's **Parallelisation** settings only change how fast the runs go, not their
results, so every structure still has the same settings:

- **Cores per structure.** *Grow with the structure* gives each job about one MPI task
  per four atoms, as a power of two, at least 4 and at most the job's nodes × tasks per
  node. A 108-atom cell gets 32 tasks and the isolated atom 4, and each `job.sh` asks
  for its own size. A job larger than one node fills whole nodes. *The same for every
  structure* gives every job the full size.
- **NCORE.** *Automatic* writes the largest divisor of a job's tasks that is not above
  its square root (32 tasks: 4), and 1 for four tasks or fewer. *Fixed* writes your
  number, lowered to a divisor of the tasks where needed. *Leave out* writes none,
  which is VASP's default.
- **KPAR.** Groups of k-points worked on at once. It is written only for structures
  with more than one k-point, and only where it divides the tasks. It costs memory, so
  keep it at most the number of irreducible k-points.

The window lists how the cores were shared out, one line per job size.

Writing the folders, and reading the runs back with **Collect Runs**, happen in the
background, so the window stays usable. A bar under the pages shows which folder is
being written or read, and **Stop** ends the work after that folder. Folders already
written stay on disk. A stopped write leaves out `structures.extxyz`, `recipe.json` and
`submit_all.sh`, so write again to finish: folders already there are overwritten. On
network storage (an HPC file system mounted on your computer) each file is a round
trip, so the POTCAR library is read once for the whole set rather than once per folder,
and nothing written is read back. Each strained
copy of the bulk supercell (volume, shear, rattle, vacancy, alloy and MD structures)
uses the unstrained supercell's k-point mesh, so no mesh jump steps the energies.
Slabs use their own mesh, and every structure uses `LREAL = .FALSE.`.

When the runs
have finished, *Collect Runs…* reads each folder's `vasprun.xml`, `OUTCAR` or
extended-XYZ result into `collected.extxyz`. Each structure keeps its family as
`config_type`, with `REF_energy`, `REF_forces` and `REF_stress`.

If the runs are on a cluster file system mounted on your computer, collecting them
over the network reads every `vasprun.xml` (several megabytes each) across it. It is
much quicker to collect on the cluster, where the files are, and copy back the one
small file. With LumaCryst installed in a Python environment there
(`pip install lumacryst`), run this in the folder you wrote:

```bash
lumacryst collect .        # writes ./collected.extxyz
```

Then open `collected.extxyz` with **Training Files → Choose a Set…**.
`lumacryst collect --every N --skip M` takes frames from MD runs, like the window.

Runs of your own can be collected the same way, for example ab initio MD of a molten
salt or of a salt against a metal slab: put each run in its own folder (its name
becomes the `config_type`, e.g. `flinak_900K`) and set **Collect every** to take
every Nth frame of each run, after leaving out the first frames (equilibration).
With *last frame only* each folder gives one structure, as for the single points.

**2. Dynamics → Training Files** splits the collected set into training and test structures.
*Test share* is taken from each config type separately, and isolated atoms always
go to training. Frames of one MD run are nearly copies of each other, so they are
kept together: with several runs of a kind, whole runs go to the test set; with a
single run, its last frames do. It then writes:

- for **MACE**: `train.xyz`, `test.xyz` and `train.sh`. The script runs
  `mace_run_train` with the reference keys, `--E0s=isolated` and the model size
  chosen (small, medium or large), then `mace_eval_configs` on the test set. Trained
  from scratch, MACE ends with an energy-weighted second stage (the last 20 % of the
  epochs) and writes two models: `model.model`, the best checkpoint from *before* that
  stage, and `model_stagetwo.model`, the end of training. The test set, the LAMMPS
  export and *Write Run Files…* use `model_stagetwo.model`, whose energies are the
  refined ones.
- **Start from**: *Train from scratch*, or fine-tune a foundation model that already
  knows the periodic table: MACE-MP-0 (small, medium, large), MACE-MPA-0,
  MACE-OMAT-0, MACE-MATPES (PBE or r2SCAN), or a model file of your own. Fine-tuning
  needs far less data and fewer epochs (100 is offered), and is the usual choice
  for systems with many elements, such as an alloy in a molten salt. The model
  size and cutoff are then the foundation model's. With *multihead* ticked (MACE's
  default) your data trains a head of its own while replayed foundation data keeps
  the model from forgetting the rest; it is used for the models whose replay data
  MACE knows (MACE-MP-0, OMAT, MATPES) and plain fine-tuning otherwise. MACE
  downloads the model, and the replay data (several GB), the first time:
  `train.sh` says how to fetch the model on a login node when the GPU nodes have
  no internet. Check the licence of the foundation model you choose.
- for **NEP**: `train.xyz` and `test.xyz` in GPUMD's format, with the virial in eV
  (positive when compressed), `nep.in` and `train.sh` running `nep`.
- for **DeePMD-kit** (from version 0.1.3): the set as DeePMD systems, one folder for each
  composition, in `data/train` and `data/test`, and `model_1` … `model_4`, each with an
  `input.json` and a `train.sh` that trains, freezes and tests it. The models differ only in
  their random seed, which is what finds new structures below; set *models* to 1 if you
  want one. *Standard* is a common se_e2_a network with a 6 Å cutoff; *Ito et al. 2025* has
  the settings of Commun. Mater. 6, 195 (2025), made for hydrogen in fcc alloys. Isolated
  atoms are left out, since DeePMD-kit finds its energy shifts from the rest.
  `train_all.sh` trains the models one after the other, and with a scheduler
  `submit_all.sh` submits a job for each.

With a scheduler chosen, `job.sh` is a SLURM or PBS script that runs `train.sh`
once (see [Job Script](electronic.md)). It loads the **Modules** and then runs the
**Set-up line**, for example `source ~/envs/mace/bin/activate` to activate the Python
environment MACE is installed in. Separate several set-up commands with `;`; each goes
on its own line in the script. The batch-job fields (scheduler, partition, GPUs, wall
time, modules and set-up line) are kept for the next session. *Write Run Files…*
writes the files for an
NVT run of the open structure with a trained model:

**Installing MACE on a cluster.** Nothing is trained in the app, so MACE has to be
installed on the cluster. Four things to get right, each of which can otherwise stop
the job:

- **Build it on a GPU node, with the modules the job loads.** Start an interactive
  GPU session, load the same **Modules**, make a virtual environment
  (`python3 -m venv …`) and install into it. An environment made from another
  Python, or on a node with a different processor, fails in the job with errors
  such as `cannot open shared object file` or `Illegal instruction`.
- **Use PyTorch before 2.16 with MACE 0.3:** `pip install "torch<2.16" mace-torch`.
  PyTorch 2.16 removed TorchScript (`torch.jit.script`), which MACE 0.3 (through
  e3nn) and its LAMMPS model export still use: training then stops at once with
  `module 'torch.jit' has no attribute 'script'`.
- **Mind the disk.** The environment is about 6 GB in some 40,000 files; install
  with `pip install --no-cache-dir` so pip keeps no second copy. If the install
  fills your quota far beyond that, your file system charges each small file a large
  minimum (`du -h` on a three-byte file shows it): put the environment where small
  files are charged normally, such as project space.
- **Check it before training**, on the GPU node:
  `python -c "import torch, mace.cli.run_train; print(torch.__version__, torch.cuda.is_available())"`
  should print the version and `True`. Submit the jobs from a fresh login shell, so
  no other environment you had active comes along into the job.

- LAMMPS with `pair_style mace` (the model converted with MACE's
  `create_lammps_model.py`);
- LAMMPS with `pair_style nep` (NEP_CPU's interface);
- LAMMPS with `pair_style deepmd`: one model, or several with a space between them, and
  LAMMPS then also writes how far they disagree to `model_devi.out`. DeePMD is a LAMMPS
  plugin, found through `LAMMPS_PLUGIN_PATH`;
- GPUMD (`run.in` and `model.xyz`).

Atom types follow the element order of the training set.

**3. Dynamics → Model Errors** compares the potential's energies per atom, force components
and stresses with the reference values. It gives RMSE, MAE, the largest error and
R², overall and for each config type, so a potential that is good on the bulk and
poor on surfaces says so. The predictions can come from:

- *Read Predictions…*: the extended-XYZ file `mace_eval_configs` writes;
- *Read NEP Output…*: GPUMD's `energy_test.out`, `force_test.out` and
  `virial_test.out`;
- *Read DeePMD Test…*: the folder where `dp test` wrote its results, such as `model_1`;
- *Evaluate on a Test Set…*: a built-in calculator, or a MACE or DeePMD model file run
  here.

A model you trained can also be used in the app: every calculator list (Quick Relax,
Vibrations, Phonons, Run MD, the genetic searches, Soft Modes and the surface
tools) has **A model file (MACE, DeePMD, EAM)…** (DeePMD and EAM from version 0.1.3) and the model files used lately. A model is
refused for elements it was not trained on, and every report names it and repeats
that it is only as good as its training data. From a terminal:
`lumacryst md POSCAR --calculator my.model`.

*Learning Curve…* plots the errors against epoch or generation, from MACE's
`results/*_train.txt`, GPUMD's `loss.out` or DeePMD-kit's `lcurve.out`.

**DeePMD models in the app.** DeePMD-kit is built for one exact PyTorch, not the one MACE
uses, so it stays in an environment of its own. The first time you choose a `.pth` or
`.pb` model, LumaCryst asks for that environment's Python (`bin/python`, or `python.exe` on
Windows) and remembers it. To make one: `python -m venv deepmd`, then
`deepmd/bin/pip install "deepmd-kit[torch]"`.

**4. Dynamics → New Structures** *(from version 0.1.3)* finds what the training set lacks.
Models trained on the same data from different seeds agree where the data taught them and
part where it did not. Run MD with several DeePMD models (*Write Run Files…*, LAMMPS Inputs
or Hydrogen Diffusion), then *Read Runs…* on the folder that holds the runs. Each frame's
largest force disagreement puts it in one of three groups:

- below the window it is *known*: nothing to learn;
- inside it is a *candidate*: new, and still physical;
- above it is *failed*: the models may have driven the atoms somewhere absurd.

Start with a window from about the force error on your test set to three or four times
that. *Choose* takes as many candidates as you ask, spread over the runs and over the
window and never two frames close together in time. *Use as the Training Set* puts them on
the first page, where *Write DFT Inputs…* makes the runs; collect them, add them to the
set, and train again. When more than 99 % is known the models are done for these
conditions.

## Learning from a table of data

*From version 0.1.1.* **Dynamics → Learn from Data** fits machine-learning models to
a table of your own: measurements or computed results, one row per sample. It then
checks them honestly, shows what they rely on and predicts new rows. Typical uses
are predicting a corrosion rate, hardness, phase or a computed energy from
composition and conditions. The models are scikit-learn's. Nothing leaves your
computer and no graphics card is needed.

**Data.** Open a CSV, TSV, text, Excel or JSON table, or *Open the Example*. The
example holds 300 random fcc alloys of Al, Ni, Cu, Pd, Ag, Pt and Au with their
mixing energy and lattice constant, computed with EMT; it can also be
[downloaded](https://github.com/Lumacryst/lumacryst/blob/main/src/lumacryst/help/data/fcc_alloys_emt.csv). Choose the column to predict; the task
(regression for a number, classification for a class) is guessed and can be
changed. Each other column is read as a number, a category or a **composition**
(`Nb0.25Mo0.25Ta0.25W0.25`, `NbMoTaW`, `Fe2O3`), or left out; sample names are
left out by themselves. A composition becomes:

- the element fractions;
- the descriptors used for concentrated alloys: mixing entropy ΔS_mix, atomic size
  mismatch δ (from metallic radii), electronegativity difference Δχ (Pauling),
  valence electron concentration VEC, and the number of elements;
- if asked, the mean, spread, smallest and largest of seven element properties.

Missing values are filled with the column's median (or commonest category). This
is done inside each fold, so nothing about the test rows leaks into training.
*Keep together* names a column, such as the alloy, whose rows must stay in the
same fold. Without it, repeats of one alloy can sit in training and test at once,
and the scores then promise more than the model can do on a new alloy.
*Learn the logarithm* suits targets that span decades, such as rates.

**Models.** Tick the models and press *Compare*:

- linear (Bayesian ridge, or logistic for classes);
- random forest;
- gradient boosting;
- Gaussian process (a length scale per feature);
- neural network (five small networks from different starting weights);
- nearest neighbours;
- support vectors.

Each model is scored by cross-validation, on rows it did not see. The scores are
R², MAE and RMSE, or accuracy, balanced accuracy and F1 for classes. Each comes
with its spread over folds and beside the score of a model that knows nothing. The
plot shows the held-out predictions against the measured values, or a confusion
matrix for classes. With fewer than about 30 rows, prefer the linear model and the
Gaussian process, and read the spread as well as the score.

**Explain.** *Explain* shuffles each feature in turn on the held-out rows and
reports how far the score falls: that is the feature's permutation importance.
Features that move together (|r| > 0.9) share their importance, and the window
lists them. *Partial Dependence* plots the mean prediction against one feature,
over the range of the data. Importance describes the model, not a cause in the
material. On the example's mixing energy, the size mismatch δ comes first, as
Hume-Rothery's rules would lead one to expect.

**Predict.** Type rows under the header (the column names, separated by commas) or
read a table. Each prediction comes with:

- an uncertainty, where the model has one: the spread of the forest's trees or of
  the networks, the Gaussian process's own, the Bayesian ridge's, the spread of
  the neighbours;
- the distance to the nearest training row, in units of the typical spacing
  between training rows;
- a flag for a row unlike the training data: a distance above 3, a feature outside
  the training range, or an element no training row had. A model trained on
  Cu–Ni alloys says so when asked about NbMoTaW.

*Save Model…* writes a `.lcmodel` file to use again with *Open Model…*. Open only
models you made or trust: like every Python pickle, a model file can carry code.

The models were checked against cases whose answer is known
(`validation/learning.py`):

- a straight line is found and its uncertainty covers about 95 % of new points at
  two standard deviations;
- on Friedman's ten-feature function, the five features that matter are found and
  the nonlinear models beat the line;
- two overlapping classes are separated about as well as is possible;
- repeats of one alloy split across folds inflate the score, and keeping them
  together exposes it.
