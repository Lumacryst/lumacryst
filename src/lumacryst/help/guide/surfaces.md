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
