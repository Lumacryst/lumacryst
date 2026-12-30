# Files and projects

## Opening

**Home → Open** (Ctrl+O), a file dropped on the window, or `lumacryst FILE` on the
command line. The format is worked out from the file's name and its first lines.

| Kind of file | Examples | What you get |
|---|---|---|
| Structure | CIF, POSCAR, CONTCAR, XYZ, extended XYZ, PDB, XSF, LAMMPS data, Quantum ESPRESSO, CASTEP, FHI-aims, Gaussian… | The structure, with its cell if the format has one |
| Trajectory | XDATCAR, extended XYZ, LAMMPS dump, ASE `.traj` (also `.gz`, `.bz2`, `.xz`) | The first frame at once, a timeline under the view, the **Dynamics** tools |
| Volumetric | CHGCAR, CHG, PARCHG, AECCAR, LOCPOT, ELFCAR, cube, XSF grids | The structure and an isosurface panel |
| Calculation results | `vasprun.xml`, `OUTCAR` | The structure, plus bands, DOS and moments for the **Electronic** tools |
| LOBSTER | COHPCAR, COOPCAR, COBICAR | The COHP window |
| WAVECAR | | The structure beside it, and the wavefunction dialog |
| Project | `.lumacryst` | Everything as you saved it |

The full list your installation reads and writes is in the Open and Save dialogs and
in [File formats](../reference/formats.md).

**Large files.** A big trajectory shows its first frame immediately and is indexed
in the background; the timeline grows as frames are found. Bonds are not drawn
automatically above 50,000 atoms (**View → Bond Rules** can still make them).

**Partial occupancy.** A CIF with mixed or partly empty sites keeps one atom per
site and remembers the mixture; such sites are drawn as pie spheres.
**Build → Resolve Disorder** turns them into ordinary atoms, by majority or at
random.

## Saving

| Tool | Saves |
|---|---|
| **Home → Save** (Ctrl+S), **Home → Save As** | A project |
| **Home → Export Structure** | The structure in another format (POSCAR, CIF, XYZ…) |
| **Home → Export Image** (Ctrl+E) | A picture of the view |
| **Home → 3D Model** | glTF, OBJ, STL or a POV-Ray scene |
| **Home → Web Page** | One HTML file with the structure to turn in a browser |
| **Home → Python Script** | The steps as a script |

### Projects

A project (`.lumacryst`) holds the steps, the look, the camera and the files the
steps read, so it opens on another computer. Data files are embedded by default;
above 300 MB LumaCryst asks whether to embed or link them.

### After a crash

*From version 0.1.1.* A few seconds after each change (and every two minutes), each
tab with unsaved changes is written to a recovery folder of its own as a project. Data files up to 100 MB are copied into
the copy; larger ones are linked where they are. A tab you save or close drops its
copy, and closing LumaCryst normally removes the folder.

If LumaCryst stopped without closing (a crash, a power cut, the computer
restarting), the next start lists the tabs it kept and offers to open them again:

- **Yes** opens each one as "… (recovered)", marked unsaved. A tab that had been
  saved as a project saves back to that project.
- **No** discards them.
- **Cancel** asks again at the next start.

The folders live in your user data folder, under `LumaCryst/recovery`.

### What a format cannot hold

Constraints, charges, velocities and magnetic moments survive only in formats that
have a place for them. After saving, LumaCryst tells you in words what was left out
(for example, that a POSCAR keeps fixed atoms as selective dynamics but not a
spring).

## Many files at once

- **Home → Batch Convert**: many structure files to one format. Every file is
  tried; a failure is reported and the rest carry on.
- **Render → Batch Render**: one picture per file, all in the current style.
- On the command line: `lumacryst convert`, `lumacryst batch-render`,
  `lumacryst gather` (snapshots into one trajectory) and `lumacryst split`.

## Databases

**Home → From Database** searches the Materials Project (with your own API key),
OPTIMADE providers, or a local ASE database. Nothing is sent anywhere until you
press Search. The result that is highlighted is drawn beside the list, with its
formula, cell and space group, so you can see what it is before **Open** puts it in
a tab. A search takes a formula (`SiC`), a chemical system (`Si-C`) or a polytype
name (`3C-SiC`, searched by its formula). The Materials Project page needs the
*Materials Project client* from **Home → Add-ons**; OPTIMADE needs nothing.

## Files on a cluster

Mount the remote folder as you normally do and open files from it. If reading is
slow, `lumacryst benchmark-read FILE` measures your storage and says which settings
read fastest, or whether the link itself is the limit.

Windows that write or read a folder per run (equations of state, elastic constants,
phonons, gamma surfaces, VASP inputs for several structures and the like) do it in the
background. If it takes more than a moment, a box says which folder it is at, and
**Stop** ends the work after that folder; the folders already written are kept. The other
windows stay usable meanwhile. The POTCAR library is read once for the whole set.

A trajectory (extended XYZ, LAMMPS dump, XDATCAR) opened from a network drive is copied
to this computer while it is being read. Turning the view and stepping through frames
then no longer depend on the drive, and the same file opens quickly the next time,
unless it has changed. The copies are in LumaCryst's cache folder, readable by you only;
one goes after 14 days without use, and together they take at most 10 GB.
