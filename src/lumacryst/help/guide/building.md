# Building and editing

Every builder opens a dialog with a preview; OK adds the structure as a new tab (or,
for tools that change the open structure, as a step you can undo).

## Crystals

| Tool | Makes |
|---|---|
| **Build → Bulk Crystal** | A crystal from a prototype: fcc, bcc, hcp, diamond, rock salt, perovskite and others |
| **Build → From Space Group** | A crystal from its space group, lattice parameters and one row per Wyckoff position |
| **Build → Supercell** | Repeats of the cell, or any integer transformation matrix |
| **Build → Primitive / Conventional** | The primitive or the conventional cell |
| **Build → Orient Crystal** | A new cell along lattice directions you choose; finds an orthogonal one |

**Analyze → Setting** describes the same crystal in another setting of its space
group (for example Pnma as Pbnm, or origin choice 2).

## Molecules

**Build → Molecule** has a searchable library (type *water*, *CH3OH*, *benzene*) and
takes a SMILES string when RDKit is installed. **Build → Sketch** lets you draw a
molecule in 2D and builds it in 3D.

To go on drawing a molecule that is already open, press **From Canvas** in the
sketcher. A molecule you drew there, and have not changed since, comes back exactly
as you left it. Any other molecule is redrawn from its atoms. The bonds are the ones
shown, and bond orders are worked out from the usual valences. Hydrogens that
**Fill in hydrogens** would put back are left out. With **Replace the open molecule**
ticked, **Build** puts the new molecule in the same tab, and **Undo** brings back the
old one. Only molecules can be drawn: a crystal, slab or chain is refused.

## Nanostructures

| Tool | Makes |
|---|---|
| **Build → Nanoparticle** | Icosahedra, decahedra, octahedra, Wulff shapes, spheres |
| **Build → Nanocrystal** | A faceted crystal carved out of *any* crystal by Wulff's construction |
| **Build → Nanowire** | A wire along [uvw], round, hexagonal or square. With an fcc, bcc, hcp, diamond or simple cubic element open, the wire starts from that crystal and its lattice constant. *Periodic Table…* beside the element picks it and fills in its crystal and lattice constant; elements that cannot be built are greyed out (the same button is on Nanotube and Nanoribbon). From version 0.1.1, with any crystal open, *From: The open structure* cuts the wire from that crystal itself, a compound as well as an element. |
| **Build → Nanotube** | An (n, m) tube. From version 0.1.2, with *Walls* above 1, a multi-walled tube (below) |
| **Build → Nanoribbon** | A ribbon of graphene or, from version 0.1.1, of the 2D sheet you have open (*From: The open sheet*), whatever it is made of |

### Multi-walled nanotubes

On the Nanotube page, set **Walls** above 1 for concentric walls round one axis. They can be:

- **Chosen for you, at a spacing.** Each wall is of the inner tube's family, as close to the spacing outside the last as whole numbers allow: 3.4 Å for carbon (graphite's layer spacing), about 3.3 Å for the rest. For example (5,5) @ (10,10) @ (15,15), 3.39 Å apart, or (9,0) @ (18,0), 3.52 Å apart. Walls of one family share one period along the axis, so the cell is periodic with no strain. The inner tube must then be armchair (n = m) or zigzag (m = 0).
- **Typed**: each wall as n m, inside out, separated by commas, such as `10 0, 10 10`. Walls of different families have different periods. Each is stretched or squeezed along the axis to the common length that needs the least strain, and the dialog shows that strain (0.14 % for this example). Walls that need more than 3 % are refused.

The walls are the same as the single-walled tubes of the same (n, m), atom for atom.

#### Walls of several materials

Each wall can be of its own material: a carbon tube inside a boron nitride tube inside
an MoS₂ tube, for example. In **Wall materials** name one material per wall, inside out:

| Material | The sheet rolled |
|---|---|
| `C`, `Si`, `Ge` | a honeycomb of the element |
| `BN` | hexagonal boron nitride, a = 2.504 Å, B and N alternating |
| `MoS2` | a three-layer MoS₂ sheet as ASE builds it, a = 3.18 Å, 3.19 Å from sulfur to sulfur |
| `sheet` | the hexagonal sheet open in the window: WS₂, a sheet you relaxed, anything with a = b and 120° in the plane |

With the walls *chosen for you*, the first is the (n, m) above and each next one is the
armchair or zigzag tube whose gap to the wall inside is nearest the **Wall spacing**.
The gap is measured between atoms, from the outermost atoms of one wall to the innermost
of the next, so for MoS₂ it is carbon to sulfur. *Typed*, put the material before each
wall's n m: `C 5 5, BN 10 10, MoS2 13 13`.

A thick sheet is rolled with each of its layers at its own radius, keeping each atom's
angle round the tube: the outer sulfur layer is stretched and the inner one squeezed, as
a real sheet is when it bends. Relax the tube before you rely on its bonds.

Different sheets repeat at different lengths along the tube (2.46 Å for armchair carbon,
2.50 Å for BN, 3.18 Å for MoS₂). Each wall is stretched or squeezed along the axis to a
common repeat, and **Longest repeat** says how long that repeat may be. Keep it short for
DFT, where atoms are costly, and accept a percent or two of strain; make it long for
molecular dynamics, where the strain can be made small. The dialog shows the strain of
every wall. For C (5,5) @ BN (10,10) @ MoS₂ (13,13): at most 15 Å, 612 atoms and up to
1.75 % strain; at most 30 Å, 1,086 atoms and up to 1.0 %.

In **Home → Examples**, **Carbon in boron nitride in MoS₂** opens that tube.

## Layers and interfaces

- **Build → Moiré Bilayer** lists the twist angles at which two layers fit exactly,
  with the size of each cell.
- **Build → Interface** finds lattice matches between two surfaces and ranks them by
  the strain they cost.
- **Build → vdW Stack** stacks 2D layers AA, AB, AC or by a shift of your own.
- **Build → Bicrystal** makes two grains with flat boundaries at any angle you type,
  about x, y or z: a tilt boundary when the axis lies in the boundary, a twist
  boundary when it is the normal. Type a lattice direction such as `1 1 0` to have
  it lie along the rotation axis (and a second one across it); left empty, the
  crystal is used as it is oriented. The second grain can be shifted rigidly, and
  *Save a Grid of Shifts* writes the bicrystal at a grid of such shifts to run and
  compare in **Surface → Grain-Boundary Energy**. Such a boundary does not in
  general repeat along itself; **Build → Grain Boundary** makes the ones that do.
  *From version 0.1.1:* tick *Fit the box to a coincidence of the two grains* and the box along
  the boundary is made a whole number of repeats of both grains, so the cell closes
  on itself with no seam; an angle that is not a coincidence angle is said to be
  one, and a repeat longer than 400 Å is refused with a note. *Second grain* can be
  another crystal read from a file, for an interface between two phases; each grain
  keeps its own lattice, and the box is fitted to both where they share a repeat.
- **Build → Roll / Bend** and **Build → Twist** deform a sheet or a wire.

## Defects

| Tool | Makes |
|---|---|
| **Build → Point Defects** | Vacancies, substitutions and interstitials in a supercell, by symmetry-distinct site |
| **Build → Interstitials** | Interstitials placed by hand with a live preview of every site |
| **Build → Grain Boundary** | Coincidence-site-lattice tilt and twist boundaries, chosen by Σ. For two grains at any angle you type, see **Build → Bicrystal** below |
| **Build → Dislocation** | An edge, screw or mixed dislocation with its elastic field, or a prismatic loop (below) |
| **Build → Polycrystal** | A box of randomly oriented grains, of one phase or, from version 0.1.2, two (below) |
| **Build → Crack** | The displacement field of a crack tip at a stress intensity |
| **Build → Stacking Fault** | A stacking fault put into the crystal by changing its stacking (below) |

### Polycrystals of two phases

In the polycrystal part of **Build → Polycrystal** (the Wulff Shape window), tick **Two phases** to share the grains between the open crystal and a second one. Give the second crystal as a formula (or element), its crystal structure and its lattice constant, and say what share of the volume it fills; the open crystal fills the rest. Austenite and ferrite, or a matrix and a precipitate phase, are typical. Grains are given whole, largest first, to whichever phase is furthest short of its share. The report gives each phase's share asked for and got, which differ by at most about one grain.

**Orientations.** By default every grain is turned at random. With one phase fcc and the other bcc, **Kurdjumov–Sachs** ({111}fcc ∥ {110}bcc, <110>fcc ∥ <111>bcc) or **Nishiyama–Wassermann** ({111}fcc ∥ {110}bcc, <112>fcc ∥ <110>bcc) turns each bcc grain to that relationship with its nearest fcc grain. Each bcc grain takes one of the relationship's variants at random.

Atoms too close at the boundaries are merged, as in a one-phase polycrystal. Each atom keeps its phase as the property `phase` (and its grain as `grain`), so `phase == 1` selects the second phase, and a colour rule colours it.

### Dislocation loops

**Build → Dislocation**, with *Build* set to *Loop*, puts a prismatic loop into the open crystal. Open a perfect supercell several loop radii across, e.g. 12 × 12 × 12 cubic cells. You choose whether planes are taken out (a vacancy loop) or put in (an interstitial loop), the loop's plane, its radius and its centre.

- **fcc: Frank loops**, on a {111} plane. One disc of a {111} plane is taken out or put in, so the loop is a Frank partial, b = ⅓<111>, around a stacking fault: intrinsic for a vacancy loop, extrinsic for an interstitial loop. The extra plane goes into the third site, the only one that keeps the stacking close-packed.
- **bcc: perfect prismatic loops**, ½<111> on (1 1 1) and <100> on (1 0 0). Here b is a lattice vector, so three {111} planes or two {100} planes are taken out or put in. The crystal either side meets in register, with no fault left.

The planes round the disc move by the loop's Volterra field: the solid angle the loop subtends at each atom times b / 4π. That closes the gap, or opens it, by exactly one Burgers vector inside the disc and lets it fade away outside. **Relax the loop with a potential before analysing it**: atoms at the rim start near their places, not at them.

**Checking it.** Analyze → Dislocations finds a relaxed interstitial Frank loop as one closed ⅓<111> loop, and a bcc loop as one closed ½<111> or <100> loop, about 2πr long. It describes a vacancy Frank loop's rim as Frank, Shockley and stair-rod segments side by side, because a Frank vector is the sum of the other two. Analyze → Identify Structure with *fcc planar faults* shows the fault inside a Frank loop.

### Stacking faults

**Build → Stacking Fault** cuts the open crystal with its close-packed planes normal to z and changes their stacking. No dislocation is needed.

- **In fcc**, on {111}: an intrinsic fault (…ABCA|BCA…, one plane missing), an extrinsic fault (…ABCACBCA…, one plane extra), a twin boundary, or a run of planes in hcp stacking.
- **In hcp**, on the basal plane: I1 (…ABABCBCB…), I2 (…ABABCACA…) or E (…ABABCABAB…), with one, two and three fcc-like planes.

The dialog shows the stacking it will build, bottom to top. The crystal must be of one element: for an alloy, build the fault in the pure crystal, then set the elements with SQS or Point Defects.

**Periodic cell or slab.** In a periodic cell the top plane must be followed by the image of the bottom one, in the site the stacking calls for. So the cell's c vector is tilted sideways, as the tilted-cell method of Surface → Stacking Faults does. Every cell then holds exactly the fault you asked for, with no surface and nothing at the cell's edge. A hcp I1 or E cell may need one plane fewer than you asked for, and the dialog says so. A twin boundary, or an odd number of hcp planes in fcc, turns the stacking round; a periodic cell then holds a second boundary at its bottom, half a cell away. Tick **A slab with vacuum** for a single boundary between two surfaces.

**The energy.** The fault energy per area is (E − N e<sub>bulk</sub>) / (n A): N atoms, e<sub>bulk</sub> the bulk energy per atom, n faults in the cell, A its cross-section. Before relaxing, the intrinsic fault's energy is the stable-fault minimum of the γ-line from Surface → Stacking Faults. Relax the atoms along z only, or the fault can slide away.

**Checking it.** Analyze → Identify Structure with *fcc planar faults* names each fault in fcc. In hcp, count the fcc-like planes: one for I1, two for I2, three for E.

## Alloys

**Build → SQS** searches for special quasirandom structures on the lattice of the
open crystal. Type the composition (`Co Cr Fe Ni` for equal parts, `Co 1 Cr 1 Fe 2`
or `Ni0.75Al0.25` otherwise), choose all sites or those of one element, and the
supercell as repeats of the open cell; the dialog shows how many atoms of each
element that makes. The search runs in the background of its tab, with its progress
and a Stop button in the status bar, and you can go on working. When it ends, the
candidates are listed best first with a picture of each; open the ones you want as
new tabs. Two methods: the built-in one (icet, several annealing runs from
different seeds) and ATAT's `mcsqs` through pymatgen, for which ATAT must be
installed separately and its folder given in the dialog. Candidates of either are
ranked the same way: by how far out the pair correlations are exactly those of the
random alloy, then by how near the rest are.

**Build → Orderings** lists every symmetry-distinct ordering. Both need icet, which
is inside the installers (the `alloys` extra for a pip install).
**Surface → Chemical Ordering** and **Surface → Genetic Algorithm** arrange the
elements of a slab or a particle.

## Editing by hand

Select atoms first where a tool acts on a selection.

| Tool | Does |
|---|---|
| **Home → Delete** (Del) | Deletes the selected atoms |
| **Build → Add Atom** | Adds an atom at coordinates, or above the selection |
| **Build → Replace Element** | Changes the element of the selection, from a periodic table |
| **Build → Move / Rotate / Mirror** | Moves, turns or mirrors the selection by numbers |
| **G** and **R** in the view | Move and turn the selection with the mouse (Enter accepts, Esc cancels) |
| **Build → Fix Selected**, **Build → Constraints** | Fixes atoms, or holds them to a line, a plane or a spring |
| **Build → Edit Cell** | Sets a, b, c and the three angles directly, carrying the atoms along or leaving them where they are |
| **Build → Strain**, **Build → Apply Stress** | Deforms the cell by a strain, or by what a stress causes |
| **Build → Merge** | Stacks another structure on this one, or merges it in |
| **Build → Fill a Region** | Fills the cell, or the vacuum above a slab, with atoms or molecules to a density |
| **Build → Rattle** | Random displacements; pushes apart atoms that are too close |
| **Build → Passivate** | Caps dangling bonds with hydrogen |
| **Build → Tidy Up** | Sorts atoms, removes duplicates, renames an element, rounds coordinates, swaps axes |
| **Build → Tidy Cell** | Reduces or unskews the cell without changing the crystal |
| **Build → Wrap Atoms**, **Build → Centre** | Puts atoms back in the cell; centres the structure |
| **Build → Core–Shell** | Adds, removes or binds the shells of a shell-model potential |

## A note on what builders promise

Builders give you starting structures. A grain boundary, a dislocation, a rolled
sheet or a filled box of molecules is geometrically right and physically unrelaxed:
relax it (see **Electronic → Quick Relax**, or your own code) before you trust
energies or fine distances.
