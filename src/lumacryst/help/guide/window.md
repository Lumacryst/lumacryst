# The window

![The parts of the window](../images/window.png)

From top to bottom: the **ribbon** with its tabs of tools, the **tabs**
of open structures, the **view**, and the status bar. Panels dock at the sides when
you open them.

## The ribbon

The ribbon has eight tabs. Each holds groups of tools for one kind of work.

| Tab | For |
|---|---|
| **Home** | Files, undo, selecting, exporting, help |
| **View** | How the structure is drawn; the camera; panels |
| **Build** | Making and editing structures |
| **Surface** | Slabs, adsorbates, surface thermodynamics, electrochemistry |
| **Analyze** | Geometry, symmetry, structure identification, simulated experiments |
| **Electronic** | Calculation inputs and results: bands, densities, properties |
| **Dynamics** | Trajectories and molecular dynamics |
| **Render** | Publication pictures |

Tools are shown as icons. Rest the pointer on one to read its name, what it does and
its shortcut; the same text appears in the status bar. If you prefer names beside
the icons, choose **View → Tool Labels**. Double-click a tab to fold the ribbon away
and give the view more room.

### Greyed-out tools

A tool that cannot work on what is open is greyed out rather than hidden, and its
tooltip says why: *Needs a slab or cluster; the current structure looks like a
bulk.* LumaCryst works out for itself whether a structure is a bulk crystal, a slab,
a wire, a cluster or a molecule, from the vacuum around it, and whether it carries a
trajectory, volumetric data or calculation results.

Some tools also have a largest structure, and give it as the reason. Those that begin
with a crystal's symmetry (**Analyze → Symmetry**, **Surface → Cleave Slab**,
**Build → Point Defects**, **Electronic → Brillouin Zone** and others) take up to 2,000
atoms: the search takes four times as long for twice the atoms, and a polycrystal has no
symmetry to find. In a large structure, select atoms and use **Home → Delete** for
vacancies.

### Find Tool

**Home → Find Tool** (Ctrl+K) searches every tool by its name, its tab or what it
does, in English or in the language you chose. Press Enter to run the highlighted
one. Unavailable tools are listed too, with the reason.

## The welcome page

With no structure open, the window shows the welcome page instead of an empty view:

- **Recent Files**: the last four, each with a picture of how it looked when you last
  saved or closed it. Click one to open it; right-click it to remove it from the
  list. A file that was deleted or moved drops out of the list by itself.
- **Examples** to open with one click, and *More Examples and Tutorials* for the rest.
- **What's New**: the main changes in this version, each with a link to the tool.

It goes when a structure opens and comes back when the last tab is closed.
**Home → Welcome Page** shows it at any time, also with structures open (*Back to the
Structure* returns). Untick *Show this page when no structure is open* for a plain
view instead.

## Tabs of structures

Every file you open and every structure you build gets a tab of its own, with its
own undo history, selection, look and camera. A star on a tab marks unsaved changes.
Ctrl+Tab and Ctrl+Shift+Tab move between tabs and Ctrl+W closes one. Double-click a tab to open a copy of it beside it: the same structure, steps, history, look and view, to try two ways on from the same point. The copy is unsaved when the original is.
**Home → Recent Files** lists the files opened lately.

There is one LumaCryst window. Starting the program again, or opening a file with
it from the file manager, brings that window forward and opens the file in a new
tab. The menu bar (File, Edit, View, Tools, Help) is hidden, because everything in
it is in the ribbon; tick *Show the menu bar* in **Home → Restore Defaults** to
have it back. Windows that ask for settings can be dragged aside to see the
structure behind them while they are open.

A new file opens on the ribbon tab that fits it: a trajectory on **Dynamics**, a
charge density or a `vasprun.xml` on **Electronic**, a slab on **Surface**.

### When a long calculation ends

A relaxation, a phonon or vibration calculation, an SQS search, an MD run or a path
trace runs in the background while you go on working. When one ends, a note comes
up in the bottom-right corner of the window with what it found and a button that
opens the result, such as *Show Candidates* or the window of the calculation. The
note stays until you have been back at LumaCryst for a few seconds (resting the
pointer on it keeps it), and the × closes it.

If LumaCryst is behind another program, its taskbar or dock entry is flagged and the
system shows the message too, where it has a notification area. A job that ends
within a few seconds while you are looking gets no note: the status bar says it.

## Panels

| Panel | Opens with | Shows |
|---|---|---|
| Pipeline | **View → Pipeline** | The steps behind the structure, and the undo history |
| Scene | **View → Scene** | The cell, the bonds and each element, with a tick box to hide each |
| Python Console | **View → Python Console** | A live Python prompt on the open structure |
| Measure | **Analyze → Measure** | Distances, angles and dihedrals you clicked |
| Adsorption | **Surface → Adsorption Sites** | The surface's sites and the adsorbate to place |
| Identify Structure | **Analyze → Identify** | Structure types per atom, with colours |

## Steps, undo and the pipeline

Nothing you do to a structure is final. Each change (a supercell, a deleted atom, a
strain) is a **step**, and the structure you see is the file or builder you started
from with the steps applied in order.

- **Home → Undo** (Ctrl+Z) and **Home → Redo** (Ctrl+Shift+Z) walk the history.
- **View → Pipeline** lists the steps. Untick one to see the structure without it,
  select one to change its numbers, move it up or down, or remove it. Order matters:
  deleting an atom before a supercell leaves one hole, after it leaves a hole in
  every copy.
- **View → Snapshots** names a state so you can come back to it and see what changed
  since.
- **Home → Python Script** writes the steps as a script.

Display choices (style, colours, what is hidden, the camera) are not steps: they
change the picture, never the structure.

## Making the window yours

- **View → Dark Theme** follows your desktop by default; you can force light or dark.
- **View → Dark Canvas** and **View → Background** set the colour behind the
  structure, independently of the theme.
- **View → Language** offers English, French, Spanish, German, Korean, Swedish,
  Chinese and Russian. Names, labels, tooltips and notes are translated; summaries
  and reports written at run time stay in English. The translations have not yet
  been checked by native speakers: corrections are welcome.
- **View → One View**, **View → Two Views** and **View → Four Views** split the view.
  Each pane is its own camera on the same structure and turns on its own. Click a
  pane to make it the active one (blue outline): Reset View, the **Along a / b / c**
  buttons and **Orthographic** then change that pane only, a saved picture shows
  its view, and **One View** keeps it. Each tab remembers its own panes.
- **Home → Restore Defaults** puts remembered settings back, either only the look or
  everything.
