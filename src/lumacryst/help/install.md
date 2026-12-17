# Installing

## Installers

Each release comes with an installer for the three systems. Download the one for
your computer from the project's Releases page on GitHub.

| System | File | Notes |
|---|---|---|
| Windows 10 or 11 (64-bit) | `.msi` | Double-click and follow the steps |
| macOS 12 or newer, Apple silicon | `.dmg` | Open it and drag LumaCryst to Applications |
| Ubuntu 24.04 or 26.04 | the `.deb` named for your release (`noble` is 24.04, `resolute` is 26.04) | `sudo apt install ./lumacryst_*.deb` |
| Other Linux, or an older Ubuntu | none: use pip, below | |

The installers are not yet signed, so the system may warn you the first time:

- **Windows:** choose *More info*, then *Run anyway*.
- **macOS:** right-click the app and choose *Open*, then *Open* again.

The installers hold the program, the viewer and the publication renderer. They do not
hold the optional extras listed below; for those, install with pip.

There is no installer for Macs with Intel processors: use pip there (the publication
renderer is not available on Intel Macs).

## With pip

LumaCryst needs Python 3.12 or newer.

```bash
pip install "lumacryst[gui]"              # the app
pip install "lumacryst[gui,pathtrace]"    # with the publication renderer
pip install "lumacryst[all]"              # everything optional as well
lumacryst                                 # start it
```

Without `[gui]` you get the command line and the Python package only, which is what
you want on a cluster.

### Optional extras

| Extra | Adds | Needed for |
|---|---|---|
| `gui` | PySide6, pygfx | The window |
| `pathtrace` | Mitsuba 3, Open Image Denoise | **Render → Path Trace**, cover art, live path tracing |
| `alloys` | icet | **Build → SQS**, **Build → Orderings** |
| `phonons` | phonopy | **Electronic → Phonons** |
| `catalysis` | ACAT | Only as a reference to compare site finding against |

A tool whose extra is missing says so, with the command to install it.

### Add-ons in the installed app

An app installed from an `.msi`, `.dmg` or `.deb` has a Python of its own, so a
package you install in your own Python or conda environment is invisible to it.
**Help → Add-ons** installs optional packages into the app itself:

| Add-on | For | To know |
|---|---|---|
| MACE-MP, CHGNet | Machine-learned potentials in Quick Relax, Vibrations and Run MD | Each brings PyTorch: 2 GB or more |
| ILMlip | Fast machine-learned potentials (ILMlip-S, ILMlip-L) in the same tools | **Noncommercial use only** (PolyForm Noncommercial). Brings PyTorch; the install also downloads its two models (about 5 MB) |
| RDKit | Molecules from SMILES, 3D geometry for sketches | About 40 MB |
| Materials Project client | Database search, Pourbaix data | Needs your API key |

phonopy and icet (**Build → SQS**, **Build → Orderings**) are already inside the
installers. Nothing is downloaded until you press
Install and confirm; the window shows the command it runs and what the installer
reports. Add-ons go into a folder in your settings directory, after the app's own
packages, so one can never replace something the app shipped with. *Remove* takes
out the selected add-on and what only it needed (a package another add-on also
uses stays); *Remove All Add-ons* deletes the folder.

Only what the app lacks is fetched. If an add-on asks for another version of a
package the app already has, the app's is kept and the report says so. A package
that has to be compiled from source code cannot be installed this way; the report
shows pip's message, and that add-on needs LumaCryst installed with pip.

With a pip install the same window installs into the environment LumaCryst runs in.

### From the source

```bash
git clone https://github.com/Lumacryst/lumacryst
cd lumacryst
pip install -e ".[gui,dev]"
pytest
```

## Things LumaCryst does not ship

- **VASP POTCARs.** They are licensed to each VASP group. Point LumaCryst at your own
  folder once (in **Electronic → VASP Inputs**); it is remembered.
- **The `bader` program** and **ffmpeg**. **Electronic → Bader Charges** and MP4
  movies use your own copy if it is installed.
- **GPL software.** Two features rest on GPL tools and are separate plugins, each
  under its own licence: TEM/STEM image simulation (abTEM) and Boltzmann transport
  (BoltzTraP2). See [Scripting → Plugins](guide/scripting.md#plugins). BoltzTraP2 is
  compiled on your computer when it is installed, so it needs a C++ compiler and
  Python's header files: on Ubuntu or Debian `sudo apt install python3-dev g++`, on
  macOS `xcode-select --install`. The Add-ons window checks for both first.

## If the window does not start

Start in **safe mode**, which draws without relying on the graphics driver:

- hold **Shift** while LumaCryst starts, or
- set the environment variable `LUMACRYST_SAFE_MODE=1`, or
- from a terminal: `lumacryst gui --safe-mode`.

More in [Troubleshooting](troubleshooting.md).
