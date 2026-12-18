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

import contextlib
import importlib
import importlib.util
import shutil
import sys
import sysconfig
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
    #: Packages installed without their own requirements, after ``packages``. A
    #: LumaCryst plugin requires ``lumacryst``, which a packaged app *is* and has no
    #: need to download a second copy of: its library goes in ``packages`` and the
    #: plugin itself here.
    no_deps: tuple[str, ...] = ()
    plugin: bool = False  # a LumaCryst plugin (adds tools), not a library
    #: Built from source on the user's machine: needs a C/C++ compiler and Python's
    #: header files, which :func:`build_tools_missing` checks before anything runs.
    compiles: bool = False
    #: Version limits handed to pip with the packages, on packages the add-on does
    #: not own (PyTorch, shared by three add-ons): see :data:`TORCH`.
    limits: tuple[str, ...] = ()


#: Whether the two GPL plugins are on the Python package index. They are published
#: when the repository is made public (``docs/publishing.md``); until then pip
#: could not find them, so the Add-ons window does not offer them. Set this to True
#: in the release that follows their publication.
PLUGINS_ON_PYPI = True

#: The PyTorch every add-on that uses it is held to. The three share one copy in the
#: add-ons folder. PyTorch 2.16 removed ``torch.jit.script``, which e3nn 0.4.4 (the
#: version MACE pins) needs, so MACE stopped loading; ILMlip needs 2.11 or later.
#: MACE-MP gives the same energy with 2.11 and 2.15 (checked 17 Dec 2026).
TORCH = "torch<2.16"

# Version floors matter here: in a packaged app only ready-made packages are taken,
# and without a floor pip quietly falls back to a years-old release that has one
# (chgnet 0.1.4, from 2023, where the current release publishes only source for some
# Pythons). With a floor the install fails and says so.
ADDONS: tuple[Addon, ...] = (
    Addon("phonopy", "phonopy", ("phonopy>=2.20",), "phonopy",
          "Phonons: bands, density of states, thermal properties, mode animation",
          "BSD-3. Small. Already inside the installers."),
    Addon("mace", "MACE-MP", ("mace-torch>=0.3.10",), "mace",
          "A machine-learned potential for Quick Relax, Vibrations and Run MD",
          "MIT. Brings PyTorch: about 2 GB or more to download.", limits=(TORCH,)),
    Addon("chgnet", "CHGNet", ("chgnet>=0.3.0",), "chgnet",
          "A machine-learned potential with magnetic moments, for the same tools",
          "BSD-3. Brings PyTorch: about 2 GB or more to download.", limits=(TORCH,)),
    Addon("ilmlip", "ILMlip", ("ilmlip",), "ilmlip",
          "Fast machine-learned potentials (ILMlip-S and ILMlip-L) for Quick Relax, "
          "Vibrations and Run MD",
          "Free for NONCOMMERCIAL use only (PolyForm Noncommercial 1.0.0). Brings PyTorch: "
          "about 2 GB or more. Fastest on a CPU with a C++ compiler (g++) present, which it "
          "uses once, for about a minute, the first time it runs.",
          then=(("ilmlip.pretrained", "OAM-S-omat", "OAM-L-omat"),),
          then_says="then downloads the two models (about 5 MB) from "
                    "github.com/jhaens/ilmlip-models", limits=(TORCH,)),
    Addon("icet", "icet", ("icet",), "icet",
          "Special quasirandom structures (SQS) and enumeration of orderings",
          "MPL-2.0. Inside the installers already. With pip it is built from source on "
          "your machine and needs a C++ compiler (conda install -c conda-forge icet "
          "does not)."),
    Addon("rdkit", "RDKit", ("rdkit",), "rdkit",
          "Molecules from SMILES and 3D geometries for sketched molecules",
          "BSD-3. About 40 MB."),
    Addon("plugin-abtem", "TEM / STEM plugin", ("abtem>=1.0.8",), "lumacryst_abtem",
          "A plugin: Analyze → TEM / STEM Image, multislice image simulation with abTEM",
          "GPL-3.0-or-later (the plugin and abTEM). Restart LumaCryst after installing.",
          no_deps=("lumacryst-abtem",), plugin=True),
    Addon("plugin-boltztrap", "Transport plugin", ("BoltzTraP2>=24.1",),
          "lumacryst_boltztrap",
          "A plugin: Electronic → Transport, Boltzmann transport coefficients (Seebeck, "
          "conductivity, electronic thermal conductivity) with BoltzTraP2",
          "GPL-3.0-or-later (the plugin and BoltzTraP2). BoltzTraP2 is built from source "
          "on your machine and needs a C++ compiler and Python's header files. Restart "
          "LumaCryst after installing.",
          no_deps=("lumacryst-boltztrap",), plugin=True, compiles=True),
    Addon("mp-api", "Materials Project client", ("mp-api",), "mp_api",
          "Searching the Materials Project, and its Pourbaix data (needs your API key)",
          "BSD-3-style licence. About 330 MB with what it needs (pyarrow, deltalake, boto3)."),
)  # fmt: skip


def by_key(key: str) -> Addon:
    for addon in ADDONS:
        if addon.key == key:
            return addon
    raise KeyError(key)


def listed() -> tuple[Addon, ...]:
    """The add-ons to offer now: the plugins only once they can be downloaded."""
    return tuple(a for a in ADDONS if PLUGINS_ON_PYPI or not a.plugin)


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


def _os_release() -> dict[str, str]:
    try:
        text = Path("/etc/os-release").read_text(encoding="utf-8")
    except OSError:
        return {}
    pairs = (line.split("=", 1) for line in text.splitlines() if "=" in line)
    return {k: v.strip().strip('"') for k, v in pairs}


def _linux_command(compiler: bool, headers: bool) -> str:
    """The command that installs the missing tools on this distribution."""
    release = _os_release()
    family = " ".join((release.get("ID", ""), release.get("ID_LIKE", ""))).lower()
    if any(name in family for name in ("debian", "ubuntu")):
        parts = ["python3-dev"] * headers + ["g++"] * compiler
        return "sudo apt install " + " ".join(parts)
    if any(name in family for name in ("fedora", "rhel", "centos", "suse")):
        tool = "zypper install" if "suse" in family else "dnf install"
        parts = ["python3-devel"] * headers + ["gcc-c++"] * compiler
        return f"sudo {tool} " + " ".join(parts)
    if "arch" in family:
        return "sudo pacman -S base-devel"  # Arch's python package has the headers
    return ""


def build_tools_missing(addon: Addon | str) -> str:
    """Why an add-on built from source cannot be built here, or "" if it can.

    BoltzTraP2 is compiled on the user's machine. On Ubuntu the compiler is often
    there and Python's header files (``Python.h``, package python3-dev) are not, and
    pip only says so after minutes of building (owner's test of 0.1.1, 17 Dec 2026).
    Both are checked before anything is downloaded. Windows is not checked for a
    compiler: setuptools finds Microsoft's compiler itself, off the PATH.
    """
    addon = by_key(addon) if isinstance(addon, str) else addon
    if not addon.compiles:
        return ""
    include = sysconfig.get_path("include") or ""
    headers = not (include and (Path(include) / "Python.h").is_file())
    compiler = sys.platform != "win32" and not any(
        shutil.which(name) for name in ("c++", "g++", "clang++")
    )
    if not (headers or compiler):
        return ""
    lacks = " and ".join(
        ["a C++ compiler"] * compiler
        + [f"Python's header files (Python.h, for Python {_py()})"] * headers
    )
    text = f"{addon.title} is built from source on this computer, which needs {lacks}. "
    if sys.platform.startswith("linux"):
        command = _linux_command(compiler, headers)
        text += (f"Install them in a terminal with:\n\n    {command}\n\n" if command else
                 "Install them with your distribution's package manager ")  # fmt: skip
        text += "then press Install again."
    elif sys.platform == "darwin":
        text += ("Install Apple's command-line tools in a terminal with:\n\n"
                 "    xcode-select --install\n\nthen press Install again.")  # fmt: skip
    elif headers:
        text += ("This copy of Python has no header files to build with; install "
                 "LumaCryst with pip in a Python of your own to use this add-on.")  # fmt: skip
    return text


def not_for_this_install(addon: Addon | str) -> bool:
    """True for an add-on that this copy of LumaCryst can never build: one compiled
    from source, in an installed app whose Python carries no header files (the
    Windows and macOS installers). Nothing the user installs fixes that, so the
    Add-ons window says so in its list instead of after Install is pressed."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    if not addon.compiles or not into_app():
        return False
    include = sysconfig.get_path("include") or ""
    return not (include and (Path(include) / "Python.h").is_file())


def _py() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def can_install() -> bool:
    """Whether this LumaCryst has a pip to install with."""
    return importlib.util.find_spec("pip") is not None


def into_app() -> bool:
    """Whether add-ons go into the app's own folder (a packaged app) or into the
    Python environment LumaCryst was pip-installed in."""
    return child.launcher() is not None


_COMPILED = (".so", ".pyd", ".dylib", ".dll")


def _compiled(dist) -> bool:
    try:
        return any(str(file).endswith(_COMPILED) for file in dist.files or ())
    except OSError:
        return False


def constraints(everything: bool = False) -> str:
    """One ``name==version`` line per *compiled* package already installed (numpy,
    torch, Qt ...), so pip picks versions of an add-on that work with them.

    Not the pure-Python ones, unless ``everything``: the app's copy of those is used
    whatever an add-on asks for (the add-ons folder is last on the import path, and
    ``addon_install`` never fetches what the app ships), and pinning them turned one
    cautious upper bound in an add-on's requirements into an endless search; see
    ``core.addon_install``. Nor what earlier add-ons put in the add-ons folder: ILMlip's
    PyTorch 2.16 pinned there made MACE, which needs an older one, impossible."""
    seen: dict[str, str] = {}
    ours = folder().resolve()
    for dist in metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if not name or not dist.version or name.lower() in seen:
            continue
        try:  # what an add-on brought may be replaced by the next one (torch)
            place = Path(str(dist.locate_file(""))).resolve()
            if place == ours or ours in place.parents:
                continue
        except OSError:
            pass
        if everything or _compiled(dist):
            seen[name.lower()] = f"{name}=={dist.version}"
    return "\n".join(sorted(seen.values())) + "\n"


def _pip(packages, log: Path | None, extra=()) -> list[str]:
    """The command that installs ``packages``.

    From a pip install it is plain pip, into the environment LumaCryst runs in. In a
    packaged app it is our two-step installer (``core.addon_install``), which takes
    into the add-ons folder only what the app does not already have, as ready-made
    packages; with ``--no-deps`` in ``extra`` (a plugin, after its library) it is pip
    straight into that folder."""
    logging = ["--log", str(log)] if log is not None else []
    if not into_app():
        return child.command("pip", "install", "--disable-pip-version-check", "--no-input",
                             *extra, *logging, *packages)  # fmt: skip
    target = folder()
    target.mkdir(parents=True, exist_ok=True)
    if "--no-deps" in extra:
        return child.command("pip", "install", "--disable-pip-version-check", "--no-input",
                             *extra, *logging, "--target", str(target), "--upgrade",
                             *packages)  # fmt: skip
    limits = Path(tempfile.gettempdir()) / "lumacryst-addon-constraints.txt"
    limits.write_text(constraints(), encoding="utf-8")
    return child.command("lumacryst.core.addon_install", "--target", str(target),
                         "--constraint", str(limits), *logging, *packages)  # fmt: skip


def install_commands(addon: Addon | str, log: Path | None = None) -> list[list[str]]:
    """The pip commands that install an add-on, in order. Running them is the
    caller's decision.

    In a packaged app a plugin is installed without its requirements, after the
    library it wraps: its one other requirement is LumaCryst itself, which is the
    app. With a pip install everything goes in one command and pip sorts it out."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    wanted = (*addon.packages, *addon.limits)
    if not addon.no_deps:
        return [_pip(wanted, log)]
    if not into_app():
        return [_pip((*wanted, *addon.no_deps), log)]
    return [_pip(wanted, log), _pip(addon.no_deps, log, extra=("--no-deps",))]


def install_command(addon: Addon | str, log: Path | None = None) -> list[str]:
    """The first (for most add-ons the only) pip command of :func:`install_commands`."""
    return install_commands(addon, log)[0]


def after_commands(addon: Addon | str) -> list[list[str]]:
    """The commands to run once the package is in: see ``Addon.then``."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    return [child.command(module, *args) for module, *args in addon.then]


def shown_command(addon: Addon | str) -> str:
    """The command as a user would type it, for the confirmation."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    where = f' --target "{folder()}"' if into_app() else ""
    # quoted where a shell would read < or > as a redirection
    names = [f'"{n}"' if any(c in n for c in "<>") else n
             for n in (*addon.packages, *addon.limits, *addon.no_deps)]  # fmt: skip
    text = f"pip install{where} {' '.join(names)}"
    return f"{text}\n{addon.then_says}" if addon.then_says else text


def _name(text: str) -> str:
    import re

    return re.sub(r"[-_.]+", "-", text).lower()


def _folder_packages(path: Path) -> dict:
    """Every package in the add-ons folder, by normalised name."""
    found = {}
    for dist in metadata.distributions(path=[str(path)]):
        name = dist.metadata["Name"] if dist.metadata else None
        if name:
            found.setdefault(_name(name), dist)
    return found


def _needs(dist, there: dict) -> set[str]:
    """The packages of the folder that ``dist`` requires (extras left out)."""
    from packaging.requirements import InvalidRequirement, Requirement

    out = set()
    for line in dist.requires or ():
        try:
            requirement = Requirement(line)
        except InvalidRequirement:
            continue
        try:
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
        except Exception:  # a marker this Python cannot judge: keep what it names
            pass
        if _name(requirement.name) in there:
            out.add(_name(requirement.name))
    return out


def _with_requirements(names, there: dict) -> set[str]:
    todo, seen = [n for n in names if n in there], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        todo.extend(_needs(there[name], there) - seen)
    return seen


def _roots(addon: Addon) -> set[str]:
    from packaging.requirements import Requirement

    return {_name(Requirement(text).name) for text in (*addon.packages, *addon.no_deps)}


def in_folder(addon: Addon | str) -> bool:
    """Whether this add-on is one the Add-ons window put into the app's folder (and
    so can be removed there), not one that came with LumaCryst."""
    addon = by_key(addon) if isinstance(addon, str) else addon
    path = folder()
    if not path.is_dir():
        return False
    return bool(_roots(addon) & set(_folder_packages(path)))


def remove(addon: Addon | str) -> tuple[list[str], list[str]]:
    """Delete one add-on from the app's folder: its packages and what only it needed.

    A package another installed add-on also needs stays (PyTorch, when MACE is
    removed and CHGNet is not). Returns (removed, kept) as lists of package names.
    The app's own packages are never touched: only the add-ons folder is read.
    Modules already imported stay in memory until LumaCryst is restarted.
    """
    addon = by_key(addon) if isinstance(addon, str) else addon
    path = folder()
    if not path.is_dir():
        return [], []
    there = _folder_packages(path)
    mine = _with_requirements(_roots(addon), there)
    others: set[str] = set()
    for other in ADDONS:
        if other.key != addon.key and _roots(other) & set(there):
            others |= _with_requirements(_roots(other), there)
    root = path.resolve()
    removed = []
    kept = sorted(there[name].metadata["Name"] for name in mine & others)
    for name in sorted(mine - others):
        dist = there[name]
        title = dist.metadata["Name"]  # before its files, the metadata among them, go
        folders = set()
        for item in dist.files or ():
            target = Path(str(dist.locate_file(item)))
            try:
                target.resolve().relative_to(root)
            except (ValueError, OSError):
                continue  # a script outside the folder, or a path that escapes it
            if target.suffix == ".py":
                for cached in target.parent.glob(f"__pycache__/{target.stem}.*.pyc"):
                    cached.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                target.unlink(missing_ok=True)
            folders.add(target.parent)
        for directory in sorted(folders, key=lambda d: len(d.parts), reverse=True):
            current = directory
            while current != path and current.is_dir():
                cache = current / "__pycache__"
                if cache.is_dir() and not any(cache.iterdir()):
                    with contextlib.suppress(OSError):
                        cache.rmdir()
                try:
                    current.rmdir()  # only when empty
                except OSError:
                    break
                current = current.parent
        removed.append(title)
    importlib.invalidate_caches()
    return removed, kept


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
    names = " ".join(f'"{p}"' if set(p) & set("<>") else p
                     for p in (*addon.packages, *addon.limits))  # fmt: skip
    return f"{addon.title} is not installed: pip install {names} (or Help → Add-ons)."
