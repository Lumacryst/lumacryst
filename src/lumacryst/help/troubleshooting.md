# Troubleshooting, bug reports and privacy

## The window is black, or the app will not start

This is almost always the graphics driver. Start in **safe mode**, which draws
without the features some drivers lack:

- hold **Shift** while starting LumaCryst;
- or set the environment variable `LUMACRYST_SAFE_MODE=1`;
- or run `lumacryst gui --safe-mode`.

The status bar says *Safe mode* while it is on. Safe mode is slower with very large
structures, and ambient occlusion and shadows in the view are not available in it;
the path tracer is unaffected.

`lumacryst info` prints what LumaCryst found: versions, the graphics adapter, and
the result of a drawing self-test.

## Something else went wrong

| What you see | What to do |
|---|---|
| A tool is greyed out | Rest the pointer on it: the tooltip says what it needs |
| No bonds in a large structure | Bonds are not drawn automatically above 50,000 atoms: use **View → Bond Rules** |
| No bonds in a metal oxide between metal atoms | That is the default; **View → Bond Rules** has a metal–metal switch |
| "No isosurfaces" after opening a CHGCAR | scikit-image does not match your NumPy; the message gives the command that fixes it |
| MP4 is missing from the movie formats | No ffmpeg was found on this computer; use GIF or a PNG sequence |
| A feature says an extra is missing | Install it: `pip install "lumacryst[phonons]"`, for example |
| The wrong language, or odd settings | **Home → Restore Defaults** |
| A large file from a cluster is slow | `lumacryst benchmark-read FILE` tells you whether the link is the limit |

## Reporting a bug

**Home → Report a Bug** opens a report in your browser, already filled in with the
version, your system, the graphics adapter and the last lines of the log. You see
all of it and can edit it before anything is sent; your home folder's name is
replaced by `~`. Nothing is sent unless you press Submit on GitHub.

**Home → About LumaCryst** also has *Copy System Information* and *Open Log Folder*.
**Home → Feedback** opens a feature request the same way, with nothing about your
computer attached.

## Privacy

LumaCryst does not use the network unless you ask it to.

| When | What is contacted |
|---|---|
| You press Search in **Home → From Database** | The Materials Project (with your key) or the OPTIMADE providers you chose |
| You press the button in **Home → Check for Updates** | GitHub, to ask for the latest version number. Nothing is installed. *Propose a Feature* there opens the same request as **Home → Feedback** |
| You submit a bug report or a feature request | GitHub, in your own browser |
| You turn on **Home → Crash Reporting** | Crash reports, with paths and file names removed. Off unless you turn it on |

There is no usage tracking.

## Where LumaCryst keeps things

Settings, recent files and plugins are in your user configuration folder, and logs
in the log folder (**Home → About LumaCryst**, *Open Log Folder*). **Home → Restore Defaults** keeps a
backup of the settings it replaces.
