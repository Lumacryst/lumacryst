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
LAMMPS or a similar code, for which **Electronic → Other Codes** writes the input.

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
