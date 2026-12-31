# Electronic structure

LumaCryst does not run density-functional calculations. It writes the inputs, and
reads and analyses what comes back. The one exception is quick, approximate
relaxation with a built-in or machine-learned potential.

## Writing inputs

**Electronic → VASP Inputs** is a wizard for the open structure:

- the task: relaxation, static run, band structure (as two folders, SCF then
  bands), DOS, hybrid-functional bands, partial charges;
- functional and dispersion correction; spin, starting moments and +U, with
  antiferromagnetic orders listed for you;
- k-points from a spacing, one k-point along vacuum;
- POTCARs assembled from **your own** POTCAR folder (chosen once, remembered). With
  no folder set, a `POTCAR.spec` lists the symbols in order;
- an INCAR in which every line carries a comment, which you can edit before writing.

| Tool | Writes |
|---|---|
| **Electronic → k-Points** | Meshes and band paths |
| **Electronic → MAGMOM / +U** | Moments and DFT+U settings |
| **Electronic → Spin Spiral** | A spin cycloid or helix in the supercell that carries it, with non-collinear moments (see [Spin spirals](#spin-spirals)) |
| **Electronic → Other Codes** | Quantum ESPRESSO, LAMMPS, CASTEP, ABINIT, FHI-aims and more, saying what each file does *not* contain |
| **Electronic → Job Script** | A SLURM or PBS script |
| **Electronic → Interpolate a Path** | NEB images between two structures, linear or IDPP, optionally through a middle point such as a known saddle point |

The same from a terminal: `lumacryst vasp-inputs POSCAR -o relax --task relax`.

### Quantum ESPRESSO

*From version 0.1.1.* **Electronic → QE Inputs** does for Quantum ESPRESSO what
VASP Inputs does for VASP, with the same choices of task, functional, spin,
antiferromagnetic order, +U, dispersion, dipole correction, k-point spacing and
charge, so the two codes get the same mesh and the same starting moments. It writes
one folder per run, with the inputs in the order they run and a `run.sh` that runs
them:

| Task | Inputs |
|---|---|
| Relaxation (atoms and cell) | `relax.in` (`vc-relax`; `relax` for slabs and molecules) |
| Relaxation (atoms only) | `relax.in` (`relax`) |
| Static run | `scf.in` |
| Band structure | `scf.in`, `bands.in` on the Setyawan–Curtarolo path (`K_POINTS crystal_b`), `bands_pp.in` for bands.x |
| Density of states | `scf.in`, `nscf.in` with optimised tetrahedra on a denser mesh, `dos.in` for dos.x, `projwfc.in` for projwfc.x (projected DOS) |

Some things are written the way pw.x needs them:

- **Pseudopotentials** come from **your own** folder of UPF files (SSSP,
  PseudoDojo, pslibrary or your own), chosen once and remembered. The chosen files
  are copied into the run's `pseudo/` folder. ecutwfc and ecutrho come from the
  cutoffs the files suggest:
  - from SSSP's JSON table when it is in the folder;
  - otherwise from a PseudoDojo `.djrepo` file beside the pseudopotential;
  - otherwise from the UPF header;
  - with ecutrho at least 4× ecutwfc for norm-conserving files and 8× for
    ultrasoft and PAW ones.
- **Magnetic orders**: atoms of one element with opposite moments become two
  species (Fe1, Fe2), as pw.x needs. `starting_magnetization` is the moment
  divided by the valence charge.
- **DFT+U** is written as a `HUBBARD` card, which needs QE 7.1 or later. It uses
  the Materials Project U values, which were fitted for VASP: take them as a
  starting point, or compute your own with hp.x.
- **A slab** gets the dipole correction (`tefield`, `dipfield`), with the sawtooth
  placed in the vacuum. Fixed atoms are written with `0 0 0`.
- **HSE06** is offered for static runs and relaxations only. Hybrid band
  structures in pw.x need Wannier interpolation.

Run it with `./run.sh`, or set how each program starts:
`PW="mpirun -np 32 pw.x" ./run.sh`. From a terminal:
`lumacryst qe-inputs POSCAR -o bands --task bands --pseudo-dir ~/pseudo/SSSP`.

The inputs were run with Quantum ESPRESSO 7.6 and pslibrary's PAW
pseudopotentials (`validation/qe_inputs.py`). All of these matched what they
should:

- vc-relax of silicon ends within 0.004 Å of the minimum of an equation of state
  from separate scf runs;
- the silicon band gap is indirect and 0.61 eV;
- the integrated DOS at the Fermi level is 8 electrons;
- iron is ferromagnetic with 2.2 μB per atom, and an antiferromagnetic chromium
  order has a total moment of 0;
- NiO with U on Ni 3d has 1.67 μB on Ni;
- a slab keeps its fixed layer, with the dipole correction on;
- a charged cell has one electron fewer;
- D3 adds its energy.

Reading Quantum ESPRESSO's results into the band and DOS windows is planned for
1.0.0; until then plot `bands.dat.gnu` and `dos.dat`, or open `scf.out` as a
structure.

## Spin spirals

**Electronic → Spin Spiral** builds a non-collinear magnetic order from its
propagation vector, the way a neutron refinement describes it. The moment of an atom at
position **r** (in fractions of the open cell) is

  **m** = A₁ **e**₁ cos(2π **k**·**r** + φ) + A₂ **e**₂ sin(2π **k**·**r** + φ),

so it turns once every 1/k cells. The plane of **e**₁ and **e**₂ is set by the kind of
spiral:

| Plane of the moments | The moments turn in |
|---|---|
| Cycloid | the plane of **k** and the axis [u v w]; **e**₁ is the axis, **e**₂ the part of **k** across it |
| Helix | the plane perpendicular to **k** |
| Plane perpendicular to the axis | the plane perpendicular to [u v w], whatever **k** is |

Give **Moment along the axis** and **Moment across it** different sizes for an elliptical
spiral. **Magnetic elements** says which atoms carry a moment (the usual 3d, 4f and 5f
elements by default).

A measured **k** is usually incommensurate: no cell repeats it. Each component is
replaced by the nearest fraction p/q with q up to **Largest repeat of the cell**, and the
cell is repeated q times along that axis, so the spiral is exactly periodic in the
supercell. The dialog shows the fractions used, the size of the supercell and how far
the **k** used is from the one you typed.

After **OK** the moments are drawn as arrows long enough to read, the view turns to face
the plane they turn in, and, with **Show only the atoms with a moment** ticked, the
other atoms are hidden (**Home → Show All** brings them back). The spiral is a step of
the pipeline: change **k** or the moments there, and Undo removes it.

**Electronic → VASP Inputs** then writes a non-collinear run: `LNONCOLLINEAR`, three
numbers per atom in `MAGMOM`, `SAXIS = 0 0 1` so they are Cartesian, and a job script
for `vasp_ncl`. For 4f and 5f elements `LSORBIT` is offered as a comment: without
spin–orbit coupling the energy does not depend on how the spiral's plane is oriented,
only on the angles between moments.

In **Home → Examples**, **CeSiI spin cycloid** opens the co-rotating cycloid of the van der
Waals heavy-fermion metal CeSiI refined from neutron diffraction (Okuma et al., *Phys.
Rev. Materials* **5**, L121401, 2021): 1.02 μB along c and 0.71 μB along a*, turning in
the a*c plane, with **k** = (0.278, 0, 0.194) drawn as (2/7, 0, 1/5) in a 7×1×5 cell.

## Relaxing and vibrating in the app

**Electronic → Quick Relax** pushes a structure downhill with EMT or, if you have
installed one, a machine-learned potential, including a MACE model you trained
yourself (*A model file (MACE, DeePMD, EAM)…* in the list; see Dynamics → Model Errors),
or, from version 0.1.3, an EAM potential file as LAMMPS reads it. It is for settling a hand-built
structure before writing inputs, not for energies you would quote.
Past 500 atoms it uses LBFGS in place of BFGS, which keeps a matrix that grows with
the square of the atoms and slows to minutes a step.
It runs in the background: the window stays usable, the status bar shows the step
and the largest force for that tab, and the view follows the atoms. **Stop** keeps
the structure it has reached. The result is applied as one step that
**Edit → Undo** takes back; until then that tab cannot be edited, but other tabs
can. On a computer whose graphics card PyTorch cannot use, a machine-learned
potential runs on the CPU and the report says so.
The first run of a session loads the potential, which can take from a few seconds to a
minute; the window stays smooth meanwhile, because the potential runs in a process of
its own. It stays loaded for the next run, and is let go after 15 minutes without one.
**Electronic → Vibrations** computes frequencies by finite differences and the
thermochemistry from them. From version 0.1.1 it runs in the background: the window shows the progress and a Stop button, the status bar shows it too, and you can go on working.

## Bands and densities of states

Open a `vasprun.xml`. Then:

| Tool | Shows |
|---|---|
| **Electronic → Band Structure**, **Electronic → DOS**, **Electronic → Band Gap** | Bands with projections (fat bands), total and projected DOS, the gap and its edges |
| **Electronic → Effective Mass** | Parabolic fits at the band edges |
| **Electronic → Brillouin Zone** | The zone with the k-path, to turn |
| **Electronic → 3D Bands** | Bands of a 2D material as surfaces |
| **Electronic → Fermi Surface** | Fermi-surface sheets from a uniform-mesh run |
| **Electronic → Unfold Bands** | The primitive-cell bands of a supercell, from its WAVECAR |
| **Electronic → COHP** | Bonding analysis from LOBSTER files |
| **Electronic → Berry Curvature**, **Electronic → Spin Texture** | From a Wannier90 `_hr.dat` or a spin-orbit PROCAR |

## Charge densities and potentials

Open a CHGCAR, LOCPOT, ELFCAR, PARCHG or cube file.

| Tool | Does |
|---|---|
| **Electronic → Isosurfaces** | Levels, colours, positive and negative lobes; or the whole field as a cloud |
| **Electronic → Slices** | A 2D map through any (hkl) plane, with contours; exported as PDF, PNG (1×, 2× or 4× the plot on screen) or SVG, or as a table of values |
| **Electronic → Density Difference** | AB − A − B, and the charge displaced across each plane |
| **Electronic → Bader Charges** | Charges from your own `bader` program |
| **Electronic → Wavefunction Grid**, **Electronic → Wavefunctions** | One state of a WAVECAR in real space; character and localisation of states |
| **Electronic → Convert Grid** | CHGCAR, cube and XSF into one another |
| **Electronic → Work Function** | Planar and macroscopic averages; the vacuum level and work function of a slab |
| **Electronic → Potential Alignment** | Defect alignment and band offsets |

## Properties

| Tool | From | Gives |
|---|---|---|
| **Electronic → Equation of State** | Energies at several volumes | V₀, B₀, B₀′; also writes the strained inputs |
| **Electronic → Elastic Constants** | Strained runs | Cᵢⱼ, moduli, Born stability; also writes the strained inputs |
| **Electronic → Elastic Anisotropy** | Cᵢⱼ | Young's modulus and others in every direction, as 3D surfaces |
| **Electronic → Phonons** | Forces from the app or DFT (needs the `phonons` extra) | Bands, DOS, thermal properties, animated modes, modes exported to a folder |
| **Electronic → Thermal Expansion** | A crystal's unit cell: a potential in the app, or your DFT runs | From version 0.1.3. Volume, thermal expansion, bulk modulus and heat capacity against temperature |
| **Electronic → Soft Modes** | The phonons computed in Electronic → Phonons | From version 0.1.1. The structure an imaginary mode leads to, with its energy curve and space group |
| **Electronic → Superconducting Tc** | λ, μ* and ω_log, or an α²F(ω) table | From version 0.1.1. McMillan and Allen–Dynes estimates of Tc |
| **Electronic → Optical** | A run with the dielectric function | Absorption, refractive index, reflectivity |
| **Electronic → Piezoelectric** | A LEPSILON run | e and d tensors |
| **Electronic → Magnetism** | A spin-polarised OUTCAR | Site moments and the magnetic order |
| **Electronic → Anisotropy** | Spin-orbit runs along several directions | Magnetic anisotropy energy |
| **Electronic → Exchange Constants** | Runs of several magnetic arrangements | Heisenberg exchange constants |
| **Electronic → Defect Energies** | Charged-defect energies | Formation energies and transition levels |
| **Electronic → Phase Diagram** | Typed energies, or the Materials Project | Convex-hull and Pourbaix diagrams |

Boltzmann transport (Seebeck coefficient, conductivity) is a separate plugin; see
[Scripting → Plugins](scripting.md#plugins).

**Phonons in the background.** *Compute in the App* runs in the background: the
progress bar counts the displaced supercells, *Stop* ends the run after the cell
being computed, and the same progress is in the status bar of the main window, so
you can go on working in the tab. *Reset* clears the results and plots for another
calculation. *Export Modes…* writes every mode at Γ into a folder: `modes.csv`
(frequency of each mode and the displacement of each atom) and one
`mode-NNN.extxyz` animation per mode. When no standard band path exists for a cell,
the bands are drawn along the cell's own reciprocal axes (Γ–X–M–Γ–Z–R–Γ–Y) rather
than the calculation stopping.

## Properties against temperature

*From version 0.1.3.* **Electronic → Thermal Expansion** gives the volume, the linear
expansion coefficient, the bulk modulus and the heat capacity at constant pressure of a
crystal from 0 K upwards. It computes the phonons at several volumes, adds their free energy
to the static energy, and finds the volume of lowest free energy at each temperature: the
quasi-harmonic approximation, fitted by phonopy (**Help → Add-ons** where it is missing).

Open the relaxed unit cell. The supercell should be about 10 Å a side, as for **Phonons**.
*From, to* is the range of volumes over the open crystal's; it reaches further up than down,
because heat expands. Then either

- *Compute in the App*, with a built-in calculator, an EAM file or a machine-learned
  potential: it runs in the background, and in a crystal whose shape or atoms are free to
  move they are relaxed at each volume; or
- *Write Inputs…*, for VASP: at each volume the unit cell and its displaced supercells, all
  static, with EDIFF = 1E-8 and one k-point mesh throughout. *Read Runs…* takes the folder
  back; a volume with a run missing is left out and named. Here the volumes are scaled
  evenly, so in a crystal with free atoms or a free shape relax carefully first.

How far to trust it:

- It is good to about half the melting point. The change of each vibration with temperature
  is left out. With one and the same copper potential, molecular dynamics gives the same
  volumes to 0.3 % up to 700 K and an expansion about a seventh larger.
- A crystal with imaginary modes at the volumes it needs is left out there and the window
  says so: a phase held up by its own motion (bcc titanium, cubic zirconia) needs molecular
  dynamics.
- *Without the outermost two volumes…* in the summary says how much the expansion depends on
  the range. If that is more than a few per cent, use more volumes. The part of the plots
  past the largest volume computed is shaded: it is an extrapolation.
- Electrons, magnetism and vacancies are not included.

## Soft modes

*From version 0.1.1.* An imaginary phonon frequency means the energy goes down
when the atoms move along that mode, so the structure is not at a minimum.
**Electronic → Soft Modes** lists the imaginary modes of the phonons computed in
**Electronic → Phonons**. It lists those at q-points that a supercell of up to four
cells a side can hold (Γ, the zone boundary, quarter points), softest first. A
softer point that no such supercell holds is named, because the distortion there
is incommensurate.

1. Choose a mode. A mode with partners at the same frequency (the three polar modes
   of a cubic perovskite, say) can move the atoms in any mixture of them. *Direction*
   picks the mixture whose displacements lie along x, y, z, [1 1 0] or [1 1 1].
2. *Energy Curve* freezes the mode in at amplitudes Q and fits E = aQ² + bQ⁴, with
   Q the largest displacement of any atom in Å. It uses the built-in calculator
   chosen, in the background. The summary compares a with the value from the
   phonon frequency. If they differ, the amplitudes are too large for the fit or
   the calculator is not the one the phonons used. A double well gives its minimum
   and depth, per supercell and per primitive cell.
3. *Follow* puts the structure at the bottom of the well and relaxes it, unless you
   untick *Relax after freezing in*. It then opens the result in a new tab, with
   the space group before and after (for example Pm-3m → P4mm).

For DFT, *Write Inputs* writes one folder per amplitude (`Q-0.400` … `Q+0.400`,
each with a POSCAR) and `amplitudes.csv`. Run a single point in each folder, then
*Read Runs* fits the curve from the energies.

## Superconducting Tc

*From version 0.1.1.* **Electronic → Superconducting Tc** estimates the transition
temperature of a phonon-mediated superconductor from the electron–phonon coupling
λ, the Coulomb pseudopotential μ* and the phonon frequencies:

- **McMillan's formula** with the Debye temperature Θ_D;
- **Allen and Dynes' formula** with ω_log. It is given both without corrections
  (the "modified McMillan" form most papers quote) and with the strong-coupling
  factors f1 and f2. f2 needs ω₂ as well.

μ* is not computed: 0.10–0.15 is usual for ordinary metals, and the plot shows Tc
against λ at 0.10, 0.13 and the μ* you typed. *Read α²F…* takes a table of two
columns, the frequency in the chosen unit and α²F(ω), and works out λ, ω_log and
ω₂ from it. *λ for a Tc of* gives the coupling a target Tc would need. For λ
above 1.5 only the corrected form holds, and a number to publish should come from
the Eliashberg equations themselves.
