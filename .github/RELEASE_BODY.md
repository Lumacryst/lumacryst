LumaCryst 0.1.3: a free program for building, viewing and analysing crystal structures, with publication rendering built in.

New in this version:

- **Boundary Search**: the lowest-energy structure of a grain boundary of one element.
- **Segregation**: a solute on every site of a grain boundary and its surface, with DFT inputs, segregation energies and the embrittling potency.
- **Thermal Expansion**: volume, expansion, bulk modulus and heat capacity against temperature.
- **Hydrogen Diffusion**: run files at several temperatures, then D(T) and the activation energy with error bars.
- **DeePMD-kit** models and **EAM** files as calculators, stacking faults in training sets, and **New Structures** where the models disagree.
- **Fade** the host to see the solutes inside.
- **Large structures**: tools and their buttons no longer freeze the window or run out of memory on a polycrystal of tens of thousands of atoms. Long work runs in the background, with a Stop button.

**If you still use 0.1.1, please update**: there, Rectangular Cell and Orient Crystal could put atoms on top of each other. Everything is in the [changelog](https://github.com/Lumacryst/lumacryst/blob/v0.1.3/CHANGELOG.md); how to use it is in the user guide, inside the app under **Home → User Guide** (F1).

## Installing

| Your machine | Download | First run |
|---|---|---|
| Windows 10/11 (x64) | `.msi` | Windows SmartScreen will warn. See below. |
| macOS 12 or newer (Apple silicon) | `.dmg` | macOS will warn. See below. |
| Ubuntu 24.04 (x86-64) | the `.deb` with `noble` in its name | `sudo apt install ./lumacryst_*noble*.deb` |
| Ubuntu 26.04 (x86-64) | the `.deb` with `resolute` in its name | `sudo apt install ./lumacryst_*resolute*.deb` |
| Other Linux, or an older Ubuntu | the `.whl`, as in the last row | `lumacryst` |
| Any, with Python ≥ 3.12 | the `.whl` below: `pip install "lumacryst-0.1.3-py3-none-any.whl[gui,pathtrace]"` | `lumacryst` |

LumaCryst is also on PyPI: `pip install "lumacryst[gui,pathtrace]"`.

**Intel Macs:** there is no `.dmg` for them. Mitsuba and Open Image Denoise publish no Intel-Mac wheels, so the path tracer cannot run there; installing the wheel with `[gui]` gives everything except path tracing.

## The security warning is expected

These installers are **not code-signed**. Signing needs an Apple Developer membership and a Windows certificate, which this project does not have yet, so:

- **Windows** shows "Windows protected your PC". Choose *More info* → *Run anyway*.
- **macOS** says the app "cannot be opened because the developer cannot be verified". Right-click the app → *Open*, then confirm; or *System Settings* → *Privacy & Security* → *Open Anyway*.

The warning means the installer is unsigned, not that it is damaged. Every build is produced by the GitHub Actions workflow in this repository, from the tagged source, and you can read the log of the run that made it.

## What is not in the installers

- **VASP POTCARs.** Never bundled: they are licensed to you, not to us. Point LumaCryst at your own library once, in the VASP Inputs window.
- **ffmpeg**, so MP4 export appears only if your machine already has one. GIF and PNG-sequence export need nothing extra.
- **MACE**, **CHGNet**, **ILMlip** and **RDKit**. **Help → Add-ons** installs them into the app when you ask; the three potentials bring PyTorch (2 GB or more), and ILMlip is free for noncommercial use only. The installed app has its own Python, so a package in your own Python or conda environment is not seen by it.
- **The two GPL plugins** (TEM/STEM simulation with abTEM, Boltzmann transport with BoltzTraP2). They are separate packages in the `plugins/` folder of the source.

## If it will not start

The first start takes several seconds longer than later ones, while the app prepares its files; a small LumaCryst picture shows that it is working.

Start it once in **safe mode**, which draws without relying on the graphics driver. Any of these does it:

- Hold **Shift** while launching it: the one to try first from an installer.
- Set `LUMACRYST_SAFE_MODE=1` in the environment.
- From a pip install: `lumacryst gui --safe-mode`.

If it starts that way, the problem is the graphics driver rather than your structure. *Help → Copy System Information* has the adapter and driver details, and **Home → Report a Bug** fills in an issue with them; nothing is sent anywhere until you press Submit.

## Please read before relying on a number

This is an early release. Results are checked against reference codes and closed forms in the repository's `validation/` folder, but a few readers have only seen files written in the documented layout, not real output, and the translations have not been checked by native speakers. The changelog lists these under *Known limitations*.
