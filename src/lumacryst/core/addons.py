"""Optional packages added to LumaCryst after it is installed (Help -> Add-ons).

Some features rest on packages that are not part of the install: MACE and CHGNet
bring PyTorch (gigabytes), icet has no ready-built packages, RDKit is large and few
need it. With pip that is ``pip install lumacryst[...]``.

**A packaged app cannot be reached by the user's pip.** The installers carry a
private Python, so a package installed in the user's own environment is invisible to
the app; the first users installed MACE and icet and were still told "not installed"
(9 Dec 2026). The installers therefore carry pip, and an add-on is installed by the
app's own Python into a folder in the user's settings directory, which is put at the
*end* of the import path at start-up: an add-on can never shadow a package the app
shipped with, and a constraints file holds pip to the versions already there.

Installing downloads from the Python package index, so it only ever happens from the
Add-ons window, on a button press, after the command has been shown.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import sys
import tempfile
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from lumacryst.core import child
from lumacryst.core.settings import settings_path


@dataclass(frozen=True)
class Addon:
    key: str
    title: str
    packages: tuple[str, ...]  # what pip is asked for
    module: str  # importable when it is there
    gives: str  # what it adds to LumaCryst
    note: str = ""  # size, licence, anything to know before installing
    #: Modules of the add-on to run once it is installed, each with its arguments:
    #: (module, arg, ...). Used to fetch what the package would otherwise download by
    #: itself at first use, so that the download is part of what the user confirmed.
    then: tuple[tuple[str, ...], ...] = ()
    then_says: str = ""  # what those runs do, for the confirmation


ADDONS: tuple[Addon, ...] = (
    Addon("phonopy", "phonopy", ("phonopy>=2.20",), "phonopy",
          "Phonons: bands, density of states, thermal properties, mode animation",
          "BSD-3. Small. Already inside the installers."),
    Addon("mace", "MACE-MP", ("mace-torch",), "mace",
          "A machine-learned potential for Quick Relax, Vibrations and Run MD",
          "MIT. Brings PyTorch: about 2 GB or more to download."),
    Addon("chgnet", "CHGNet", ("chgnet",), "chgnet",
          "A machine-learned potential with magnetic moments, for the same tools",
          "BSD-3. Brings PyTorch: about 2 GB or more to download."),
    Addon("ilmlip", "ILMlip", ("ilmlip",), "ilmlip",
          "Fast machine-learned potentials (ILMlip-S and ILMlip-L) for Quick Relax, "
          "Vibrations and Run MD",
          "Free for NONCOMMERCIAL use only (PolyForm Noncommercial 1.0.0). Brings PyTorch: "
          "about 2 GB or more. Fastest on a CPU with a C++ compiler (g++) present, which it "
          "uses once, for about a minute, the first time it runs.",
          then=(("ilmlip.pretrained", "OAM-S-omat", "OAM-L-omat"),),
          then_says="then downloads the two models (about 5 MB) from "
                    "github.com/jhaens/ilmlip-models"),
    Addon("icet", "icet", ("icet",), "icet",
          "Special quasirandom structures (SQS) and enumeration of orderings",
          "MPL-2.0. Already inside the installers. With pip it is built from source on "
          "your machine and needs a C++ compiler (conda install -c conda-forge icet "
          "does not)."),
    Addon("rdkit", "RDKit", ("rdkit",), "rdkit",
          "Molecules from SMILES and 3D geometries for sketched molecules",
          "BSD-3. About 40 MB."),
    Addon("mp-api", "Materials Project client", ("mp-api",), "mp_api",
          "Searching the Materials Project, and its Pourbaix data (needs your API key)",
          "BSD-3-style licence. Small."),
)  # fmt: skip


def by_key(key: str) -> Addon:
    for addon in ADDONS:
        if addon.key == key:
            return addon
    raise KeyError(key)


def folder() -> Path:
    """Where add-ons live: one folder per Python version, since compiled packages
    for one version do not load in another."""
    version = f"py{sys.version_info.major}{sys.version_info.minor}"
    return settings_path().parent / "addons" / version


def activate() -> bool:
    """Put the add-ons folder at the end of the import path, if there is one.

    Called by the application's entry points, not on ``import lumacryst``: a script
    that imports the library gets exactly the environment it was run in."""
    path = folder()
    if not path.is_dir():
        return False
    if str(path) not in sys.path:
        sys.path.append(str(path))
        importlib.invalidate_caches()
    return True


def installed(addon: Addon | str) -> bool:
    addon = by_key(addon) if isinstance(addon, str) else addon
    importlib.invalidate_caches()
    try:
        return importlib.util.find_spec(addon.module) is not None
    except (ImportError, ValueError):
        return False


def can_install() -> bool:
    """Whether this LumaCryst has a pip to install with."""
    return importlib.util.find_spec("pip") is not None


def into_app() -> bool:
    """Whether add-ons go into the app's own folder (a packaged app) or into the
    Python environment LumaCryst was pip-installed in."""
    return child.launcher() is not None


def constraints() -> str:
    """One ``name==version`` line per package already installed, so pip resolves an
    add-on's requirements to what the app has and never downgrades it in the copy."""
    seen: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if name and dist.version and name.lower() not in seen:
            seen[name.lower()] = f"{name}=={dist.version}"
    return "\n".join(sorted(seen.values())) + "\n"


def install_command(addon: Addon | str, log: Path | None = None) -> list[str]:
    """The command that installs an add-on. Running it is the caller's decision."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    args = ["install", "--disable-pip-version-check", "--no-input"]
    if log is not None:
        args += ["--log", str(log)]
    if into_app():
        target = folder()
        target.mkdir(parents=True, exist_ok=True)
        limits = Path(tempfile.gettempdir()) / "lumacryst-addon-constraints.txt"
        limits.write_text(constraints(), encoding="utf-8")
        args += ["--target", str(target), "--upgrade", "--constraint", str(limits)]
    return child.command("pip", *args, *addon.packages)


def after_commands(addon: Addon | str) -> list[list[str]]:
    """The commands to run once the package is in: see ``Addon.then``."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    return [child.command(module, *args) for module, *args in addon.then]


def shown_command(addon: Addon | str) -> str:
    """The command as a user would type it, for the confirmation."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    where = f' --target "{folder()}"' if into_app() else ""
    text = f"pip install{where} {' '.join(addon.packages)}"
    return f"{text}\n{addon.then_says}" if addon.then_says else text


def remove_all() -> bool:
    """Delete everything the Add-ons window installed into the app's folder."""
    path = folder().parent
    if not path.is_dir():
        return False
    shutil.rmtree(path, ignore_errors=True)
    return True


def hint(addon: Addon | str) -> str:
    """What to tell someone who needs an add-on that is not there."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    if into_app():
        return f"{addon.title} is not part of this install. Help → Add-ons installs it."
    return (
        f"{addon.title} is not installed: pip install {' '.join(addon.packages)} "
        "(or Help → Add-ons)."
    )
