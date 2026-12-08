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
