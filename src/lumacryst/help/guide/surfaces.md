# Surfaces and catalysis

The **Surface** tab works on a slab or a particle. Most of its tools are greyed out
for a bulk crystal: cut a slab first. Cleavage and Adhesion and Stacking Faults work
on any crystal; Step-Edge Paths needs a stepped slab.

## Making a slab

| Tool | Does |
|---|---|
| **Surface → Cleave Slab** | Cuts any (hkl) surface from the open crystal, with a choice of termination, thickness and vacuum |
| **Surface → Standard Surface** | Builds common metal surfaces directly: fcc(111), fcc(100), fcc(211), bcc(110), hcp(0001)… |
| **Surface → Stepped Surface** | A vicinal surface by terraces and steps, such as 4(111)×(100) |
| **Surface → Kinked Surface** | A kinked, chiral surface from its microfacets |
| **Surface → Reconstruction** | Missing-row or dimer-row reconstruction of the top layer |
| **Surface → Vacuum** | Sets the vacuum thickness |
| **Surface → Fix Layers** | Fixes the bottom layers, as before a relaxation |
| **Surface → Rectangular Cell** | From version 0.1.1. Changes a hexagonal or oblique surface cell into the smallest rectangular one, keeping the slab: a (111) or (0001) slab becomes a 1 × √3 cell with twice the atoms |
| **Surface → Polarity Check** | Says whether the slab is polar and what to do about it |

## Adsorbates

1. **Surface → Adsorption Sites** finds the sites of the surface (on-top, bridge,
   fcc and hcp hollows, four-fold, step and terrace) and shows them as coloured
   markers, with a panel beside the view.
2. Choose a molecule in the panel. A faded preview shows where it would go.
3. Step through the sites with the arrow buttons or the Left and Right keys, or
   click a marker. **Place** (or Enter, or a second click) adds it as one step.

The same panel can fill every free site of a kind, keeping the adsorbates a chosen
distance apart, for a full or partial layer.

**Either face, and below the surface.** *From version 0.1.2.* At the top of the panel,
**Face** chooses the top or the bottom face of the slab, and **Where** chooses the sites
at the surface or in the **first subsurface** layer. Subsurface sites are the voids
between the first and second layers. Where the second layer's own plane has voids,
as on the open faces, those count too. Each is named by the surface site above it:

- on fcc(111) and hcp(0001): an octahedral void under each fcc hollow, and
  tetrahedral voids under each hcp hollow and each top atom;
- on fcc(100): an octahedral void under each top atom, and two tetrahedral voids per
  surface atom between the layers;
- on bcc faces: tetrahedral voids and distorted octahedral ones (two atoms near, four
  farther).

An atom placed in a subsurface site sits at the centre of its void (height 0); its
neighbours are those of the same void in the bulk crystal, as the Interstitials tool
finds them. A site with an atom already in its void counts as occupied. Hydrogen,
carbon, nitrogen and oxygen are the usual subsurface species. The bottom face's sites
point out of that face, so an adsorbate placed there hangs below the slab.

| Tool | Does |
|---|---|
| **Surface → Coverage Patterns** | Random layers at a coverage |
| **Surface → Unique Configurations** | Every arrangement the surface's symmetry keeps distinct |
| **Surface → Adlayer Search** | Searches for the lowest-energy arrangement with a built-in calculator |
| **Surface → Identify Coverage** | Reads a relaxed structure: which adsorbates sit on which sites |

## Energies you bring

These windows do the arithmetic on energies from your own calculations. You type or
paste the numbers; the window shows the formula it uses.

| Tool | Gives |
|---|---|
| **Surface → Surface Energy** | Surface energy from slab and bulk energies, converged against thickness |
| **Surface → Grain-Boundary Energy** | Grain-boundary energy from the energies of bicrystal cells and the bulk energy per atom; one line per cell, so a scan of shifts shows which is lowest. From version 0.1.1, *Read Runs…* fills the lines from a folder of finished runs, one subfolder per cell (VASP, LAMMPS log or any file ASE reads), and takes the area from their cell |
| **Surface → Adsorption Energy** | Adsorption energy against coverage, average and differential |
| **Surface → Surface Phase Diagram** | Which coverage is stable against temperature and gas pressure |
| **Surface → Free-Energy Corrections** | ZPE, heat capacity and entropy terms from vibrational frequencies |
| **Surface → Reaction Diagram** | A free-energy diagram with barriers and the limiting step |
| **Surface → d-Band Centre** | Centre, width and filling of a projected band |
| **Surface → Wulff Shape** | The equilibrium crystal shape from surface energies |

## Near-surface alloys

*From version 0.1.1.* **Surface → Near-Surface Alloy** puts a solute in chosen
layers below the surface and leaves the surface layer as it is: Cu in the second
layer of Pt(111), for example. Layers are counted from the surface, 1 being the
surface layer itself; type `2`, `2 3` or `2-4`. A fraction below 1 replaces that
share of each layer at random (the seed makes it repeatable), on the top face, the
bottom face or both. The atoms replaced are the commonest element of those layers
unless you name another. Adsorbates are not counted as layers.

## Cleavage and adhesion

*From version 0.1.1.* **Surface → Cleavage and Adhesion** opens a stack along a
plane parallel to the a-b face of the cell. The plane is chosen from the heights
half way between layers. Every atom above it moves away by the opening, and the cell
grows by the same amount, so exactly one gap opens.

The **work of separation** is W_sep = (E_open − E_joined) / A, the energy to make the
two new faces: twice the surface energy for a cut through one crystal, the work of
adhesion for a cut along an interface. It is also the Griffith energy release rate
of a perfectly brittle crack; with Young's modulus and Poisson's ratio the window
gives the fracture toughness K_Ic = √(E' W_sep), E' = E / (1 − ν²) (plane strain).
With four or more openings it fits the universal binding-energy relation of Rose,
Smith and Ferrante, E(d) = E_∞ − W A (1 + d/l) e^(−d/l), which also gives the length
scale l.

The energies can be typed, read from runs (*Write Inputs* makes one folder per
opening, `gap_0.000` and so on; *Read Runs* reads the final energy of each from
`vasprun.xml`, `OUTCAR`, `OSZICAR` or `log.lammps`), or computed at once with a
built-in calculator (*Compute Now*, with the atoms held where they are). *Open in the
View* applies the opening to the structure as an undoable step.

## Finding the best grain boundary

*From version 0.1.3.* Joining two crystals at a plane does not give *the* boundary, only one
of many. **Surface → Boundary Search** looks for the structure of lowest energy. Open a
boundary of one element (**Build → Grain Boundary**; fcc, bcc or simple cubic, grains at
least 10 Å thick), choose a calculator and press *Search*.

It shifts one grain over the other on a grid (*Step of the shifts*), and for each shift
merges the atoms that come too close at several distances, which leaves different numbers of
atoms in the boundary. All candidates are relaxed for a few steps, and the best, with the
best of each atomic density, to the end. The search runs in the background with *Stop*,
which keeps what was found so far.

The list has each distinct structure with its energy, its **atomic density [n]** (the atoms
beyond whole lattice planes, as a fraction of a plane) and how many candidates ended there;
the plot compares them with the boundary joined without a shift. *Open Structure* puts one in
a new tab, ready for **Surface → Segregation** or VASP inputs; *Write All…* saves them all.

- The structures have two copies of the *same* boundary in a periodic cell, with no surface,
  so the energy is absolute.
- The ranking is as good as the calculator. EMT is a rough guide for a few fcc metals; an
  **EAM potential** (*A model file…*: `.eam.alloy`, `.eam.fs` or `.eam`, as LAMMPS reads
  them) or a machine-learned one is better. Relax the first few with DFT.
- With Mishin's copper potential the search gives 0.905 J/m² for Σ5 (310) and 0.951 J/m² for
  the plain Σ5 (210), as published (Frolov et al., Nat. Commun. 4, 1899, 2013), and 0.022
  J/m² for the coherent twin.
- Structures that repeat only over several boundary cells, such as the split kites of that
  paper, are not found: every try has the cell that is open.

## Segregation to a grain boundary

*From version 0.1.3.* **Surface → Segregation** asks where a solute goes at a grain
boundary and what it does there. Open a grain-boundary cell (**Build → Grain Boundary**,
or a file), find its best structure with **Surface → Boundary Search** or relax it first, and type the solute: `Te`, or `Te Cr` to put pairs on
neighbouring sites too. *Find the Sites* locates the boundary, lists the sites near it
that symmetry does not make equal and selects them in the view. *Between the atoms* puts
the solute in the gaps instead, for hydrogen, boron or carbon.

*Write Inputs…* makes one VASP folder per run, all with the same settings and the cell
fixed, with job scripts and `submit_all.sh`: the clean boundary, the solute inside the
grain, on every site of the boundary, and on every site of the surface the boundary
leaves when it is pulled apart. The surface is the same cell opened by 12 Å on the plane
that cuts the fewest bonds. *Read Runs…* takes that folder back; runs that have not
finished are left out and named. *Compute Now* does the whole scan with a built-in
calculator or a machine-learned potential, for a first look.

What you get for each site:

- the **segregation energy**, E_seg = [E(site) − E(clean)] − [E(bulk site) − E(clean)].
  Negative: the solute leaves the grain for that site;
- the **embrittling potency** of Rice and Wang, E_seg(boundary) − E_seg(surface).
  Positive: the solute gains more on the surface, so the boundary comes apart more
  easily. The work of separation is given clean and with the solute;
- for pairs, their **interaction**: what is left when each solute's own segregation
  energy is taken off. Negative: they attract each other there;
- the **coverage**, McLean's isotherm summed over the sites, against temperature for the
  concentration you type. It is for a dilute solute that does not interact with itself.

Two things to watch. The bulk site is the atom farthest from every boundary, and in a
short cell that is not far; the window says how far, and a separate bulk crystal can be
the reference instead. And a symmetric boundary can sit on a saddle point that only a
solute's presence lets it leave, which would count the boundary's own gain as
segregation. All runs therefore start with the same small random displacement (0.02 Å),
and *Read Runs* says when a boundary has changed away from the solute.

## Stacking faults

*From version 0.1.1.* **Surface → Stacking Faults** gives the generalised
stacking-fault energy of a slip plane of the open crystal. *Build the Cell* makes a
cell with a and b in the plane and c normal to it, a whole number of stacking
periods high (3 layers for fcc {111}, 2 for bcc {110}), and opens it in a new tab.
The Miller indices refer to the cell as it is open, so a conventional cubic cell
gives the usual indices.

A fault is made by shifting the cell vector c by u a + v b: the crystal above the
top of the cell then meets the periodic image of the bottom displaced by that much.
There is one fault per cell, no surface and no vacuum. γ(u, v) = (E(u, v) − E(0, 0)) /
A. Choose a line (along a + b, a, b or a − b) or the whole cell as a grid. Along a
line, the **stable fault** is the minimum reached over the lowest barrier, and that
barrier is the **unstable fault energy**; the reading is the same whichever way the
line runs. On fcc {111} along a + b these are the intrinsic and unstable stacking
fault energies.

*Write Inputs* writes one folder per displacement with its POSCAR, and a list of the
displacements; relax the atoms only normal to the plane, or every point relaxes back
to the perfect crystal. *Read Runs* reads them back. *Compute Now* gives a quick,
unrelaxed estimate with a built-in calculator.

## Step-edge paths

*From version 0.1.1.* **Surface → Step-Edge Paths** sets up the three paths an
adatom can take at a step of the open stepped slab (make one with **Surface →
Stepped Surface**, terraces of four rows or more, and repeat it to three atoms or
more along the step so the adatom does not meet its own image):

| Path | From → to |
|---|---|
| Hop on the terrace | A hollow in the middle of the terrace → its nearest neighbouring hollow |
| Descent over the edge | The hollow at the top of the step edge → the hollow at its foot, one layer down |
| Descent by exchange | The same start; the adatom takes the place of an edge atom, which goes to the foot of the step |

The **Ehrlich–Schwoebel barrier** is the easier descent's barrier minus the terrace
hop's. A positive one keeps atoms on the terrace they land on, and a film grown on
such a surface roughens into mounds.

Sites come from the slab's own hollows, told apart by the coordination of their
atoms, and each adatom is placed a nearest-neighbour distance from the slab. Leave
*Adatom* empty for the slab's own element, or type another. *Set Up the Paths*
interpolates the images (IDPP). *Write Inputs* writes a folder per path with
image folders 00, 01, … as VASP's band runs expect, the lower part of the slab
fixed; relax the first and last image, copy their OUTCARs into 00 and the last
folder, run the band, and *Read Runs* reads the energies back. *Estimate Now*
relaxes the ends and runs a climbing-image band with a built-in calculator, for a
first look in seconds with EMT; report the barriers from the real runs.

## Electrochemistry

| Tool | Gives |
|---|---|
| **Surface → Hydrogen Electrode** | Adsorbate free energies against potential; the oxygen steps and overpotentials |
| **Surface → Surface Pourbaix** | The stable surface against potential and pH |
| **Surface → Volcano Plot** | Activity against a descriptor, with your catalysts placed on it |
| **Surface → Constant Potential** | From version 0.1.1. Inputs for slabs in an implicit electrolyte at several electron counts, and the electrode potential, surface charge and capacitance from the runs |
| **Surface → Double Layer** | From version 0.1.1. Water density and orientation, charge and potential drop at an electrode–water interface over a run; capacitance from a σ(U) table |
| **Surface → Potentiostat** | From version 0.1.1. A metal in water or a molten salt held at a set voltage during ab initio MD (a charged Ne counter electrode), the VASP run folder with its control loop, and the voltage, charge, current and species read back |

The example numbers in the first three windows are placeholders. Solvation, field and
coverage effects are whatever corrections you enter.

### Constant-potential calculations

An electrode in an electrolyte is held at a potential, not at a number of
electrons. **Surface → Constant Potential** sets up the usual way to compute one:
the open slab in an implicit electrolyte, run once for each electron count
N₀ + ΔN. Each run's Fermi level, measured against the potential deep in the
electrolyte, is the electrode potential.

- **VASP with VASPsol** (a VASP built with it): a `vacuum` folder, neutral and
  without solvent, and one `dN_…` folder per electron count. Each folder has the
  solvent tags:
  - `LSOL`;
  - `EB_K`, the permittivity;
  - `TAU`, the cavity surface tension, 0 by default, which converges more readily;
  - `NC_K` and `SIGMA_K`;
  - `LAMBDA_D_K`, the Debye length of the electrolyte, from its ionic strength:
    3.04 Å at 1 M;
  - `NELECT`, from your POTCARs;
  - `LVHAR`, so that the LOCPOT holds the electrostatic potential.

  Copy the vacuum run's WAVECAR into each folder first.
- **Quantum ESPRESSO with Environ**: `pw.in` with `tot_charge = −ΔN` and
  `environ.in` with the solvent, a 1:1 electrolyte and the parabolic correction for
  a slab.

*Read Runs…* takes a folder of finished VASP runs. From each run it reads the energy
and E_F (OUTCAR), and the electrolyte's plateau V_sol in the planar-averaged
LOCPOT. It then gives:

- the electrode potential U = (V_sol − E_F)/e − 4.44 V against the standard hydrogen
  electrode (*SHE, absolute* can be set to 4.6 V, as some VASPsol work uses);
- the surface charge per face σ = −ΔN e / 2A;
- the potential of zero charge;
- the capacitance, both from dσ/dU and from the curvature of the grand free energy
  Ω = E + ΔN Φ.

### The double layer from a run

**Surface → Double Layer** reads a trajectory of an electrode with water on it. It
works along the normal to the axis you choose, with both faces of the electrode
folded onto one height above the surface:

- **water density and orientation**: <cos θ> of each water's dipole against the
  outward normal (+1 means its hydrogens point away from the electrode), and the
  distribution of cos θ in the first layer;
- **charge and potential**: the charge density from charges per element (SPC/E
  water by default) or from the run's own charges. Poisson's equation is integrated
  from the middle of the electrode, treating the charges as sheets, which gives the
  potential drop from the electrode to the bulk water.

The electrode is the commonest element that is not H or O, unless you name it.
Type surface charge against potential from runs at several charges, and
*Capacitance from the Table* gives the differential capacitance dσ/dU.

### The computational potentiostat

*From version 0.1.1.* **Surface → Potentiostat** sets up the method of Surendralal,
Todorova, Finnis and Neugebauer (Phys. Rev. Lett. 120, 246801, 2018). A periodic DFT
cell cannot hold two metal electrodes at different Fermi levels, so the counter
electrode is a layer of Ne. Ne is an insulator with a band gap wider than water's,
binds only by van der Waals forces and does not react. The charge q on the metal is
set through the valence of the Ne pseudopotential: each of the n Ne atoms gets
ZVAL = 8 − q/n, and VASP's electron count changes by −q with it, so the cell stays
neutral. Ne's shell is full, so the electrons taken or added are the metal's: the
metal holds q and the Ne layer −q. The window has three pages.

**Cell.** Open a metal slab first. The cell is built along the slab's normal as
vacuum / metal / electrolyte / Ne layer / vacuum, with the defaults the paper's
Supplemental Material gives:

- 16.65 Å from the metal surface to the Ne plane;
- 12 Å of vacuum;
- water at 1 g/cm³.

The electrolyte can also be a molten salt (FLiNaK, FLiBe and the others the fill
tool knows) with solutes. The Ne layer is laid out close to solid Ne's 3.16 Å. The
electrolyte is put on a lattice and turned at random, so equilibrate it before the
voltage is switched on. *Open as Tab* shows the cell. After equilibrating it (with
Run MD, say), *Use the Open Structure* takes it back as the cell: the Ne layer, the
metal and the dipole position are found again.

**Run.** *Write Run Folder…* writes:

- the cell as `POSCAR.initial`;
- `POTCAR.base` from your POTCAR library, set in Electronic → VASP Inputs;
- `INCAR.template` with the paper's settings: PBE, 500 eV, Fermi smearing 0.1 eV,
  1 fs, 450 K, Γ point, the dipole correction (`IDIPOL = 3` with its sheet in the
  middle of the vacuum) and `LVHAR`, with `ALGO = Normal` (Davidson), which is
  sturdier than `Fast` over the thousands of MD steps of a metal in water;
- `potentiostat.py`, the controller;
- `job.sh`, a batch script, if you choose a scheduler.

With a scheduler chosen, `job.sh` loads the **Modules**, runs the **Set-up line** and
then starts the controller. The controller needs Python 3.8 or later with NumPy, which
the modules for VASP may not give (AlmaLinux 8's own `python3` is 3.6), so use the
Set-up line to provide it, e.g. `source ~/envs/py/bin/activate`; separate several
commands with `;`. `INCAR.template` also gets an `NCORE` that suits the job's size
(the largest divisor of its tasks not above their square root: 140 tasks give 10). It
changes only the speed. Set your own in the INCAR lines added by hand to override it.
The VASP command and the batch-job fields are kept for the next session.

The controller needs Python 3.8 or later and NumPy on the cluster, not LumaCryst. It
runs VASP in segments (250 steps by default). After each segment it averages the
voltage U and changes the Ne charge by dq = C (U_target − ⟨U⟩), the control loop
the authors show:

- U is read from the dipole correction at every step.
- At each segment's end, its sign and scale are checked against the potential in
  `LOCPOT`, because the sign VASP prints has changed between versions.
- C starts from a guess and tunes itself as the run goes: errors that keep their
  sign raise it, errors that alternate lower it.
- Run the script again after the wall time and it carries on from the last finished
  segment.
- After each segment it reads OSZICAR. VASP does not stop an MD step whose electrons
  have not converged in NELM iterations; it moves the atoms on with those forces. One
  such step is logged as a warning. If the temperature then runs away (above three
  times the thermostat's, or not finite), the segment is not used: the script stops and
  says at which steps, whether or not VASP finished the segment. Use a sturdier
  `ALGO` or a smaller `POTIM`, delete `work/` and run it again.

The voltage can be:

- **constant**, reached in steps (0.17 V every 5 ps by default; the authors advise
  0.15–0.20 V steps);
- a **linear sweep** (the paper's: 0.86 V, then +0.17 V every 5 ps);
- a **table** of times and voltages.

Each run starts with a stretch at q = 0, which gives the open-circuit voltage. A
positive U is anodic: the metal positive, the Ne layer negative.

**Results.** *Read Run…* plots the instantaneous and averaged voltage, the target
and the charge against time (the paper's Fig. 3), and the current the potentiostat
supplies (mA/cm²). *Species* follows what forms at the interface by height above the
metal (the paper's Fig. 2):

- OH, O and adsorbed or absorbed H;
- H₂ leaving;
- H₃O⁺ (an excess proton) crossing to the counter electrode;
- metal atoms that left the surface.

*Open Trajectory* opens the run as a tab.

The controller has been checked against a model cell with a known answer
(`validation/potentiostat.py`): it holds each voltage step within 0.2 V for cells whose
capacitance spans twelvefold (a 2 ps average of the model's noise is itself uncertain by
about 0.1 V), answers a proton reaching the counter electrode with
the right charge, and gives the same run whichever sign convention VASP uses. It has
not been run with a real VASP here.

