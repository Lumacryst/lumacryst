## Installing

| Your machine | Download | First run |
|---|---|---|
| Windows 10/11 (x64) | `.msi` | Windows SmartScreen will warn. See below. |
| macOS (Apple silicon) | `.dmg` | macOS will warn. See below. |
| Linux (x86-64) | `.AppImage` | `chmod +x` it, then run it. |
| Any, with Python ≥ 3.12 | `pip install lumacryst[all]` | `lumacryst` |

**Intel Macs:** there is no `.dmg` for them. Mitsuba and Open Image Denoise publish no Intel-Mac wheels, so the path tracer cannot run there; `pip install lumacryst[gui]` works and gives everything except path tracing.

## The security warning is expected

These installers are **not code-signed**. Signing needs an Apple Developer membership and a Windows certificate, which this project does not have yet, so:

- **Windows** shows "Windows protected your PC". Choose *More info* → *Run anyway*.
- **macOS** says the app "cannot be opened because the developer cannot be verified". Right-click the app → *Open*, then confirm; or *System Settings* → *Privacy & Security* → *Open Anyway*.

The warning means the installer is unsigned, not that it is damaged or that anything is wrong with the download. Every build is produced by the GitHub Actions workflow in this repository, from the tagged source, and you can read the log of the run that made it. If you would rather not click through a warning, install from PyPI instead.

## What is not in the installers

- **VASP POTCARs.** Never bundled — they are licensed to you, not to us. Point LumaCryst at your own library once, in the VASP Inputs window.
- **ffmpeg**, so MP4 export appears only if your machine already has one. ffmpeg is GPL in most builds and LumaCryst is BSD-3; GIF and PNG-sequence export need nothing extra.
- **ACAT** (catalysis reference) and **icet** (SQS and ordering enumeration). Both work on a pip install — `pip install lumacryst[catalysis,alloys]` — but are left out of the standalone builds.

## If it will not start

Start it once in **safe mode**, which uses software rendering instead of the GPU. Any of these does it:

- Hold **Shift** while launching it, which is the one to try first from an installer — there is no command line to pass a flag to.
- Set `LUMACRYST_SAFE_MODE=1` in the environment.
- From a pip install: `lumacryst gui --safe-mode`.

If it starts that way, the problem is the graphics driver rather than your structure. *Help → Diagnostics* then has the adapter and driver details, and *Help → Report a Bug* fills in an issue with them; nothing is sent anywhere until you press the button.
