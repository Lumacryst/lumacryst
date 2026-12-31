"""Install an add-on into a packaged LumaCryst, taking only what the app lacks.

Run as a child of the app (``core.child``), by Help → Add-ons:

    <launcher> --lumacryst-child lumacryst.core.addon_install
        --target FOLDER --constraint FILE [--log FILE] PACKAGE ...

``pip install --target`` on its own looks at nothing that is already installed: it
fetches the add-on's *whole* tree of requirements, the ones the app already has
included, and builds from source any that publish no ready-made package. An
installed app cannot build anything (it has no ``python`` to run a build with), so
the Materials Project client failed on ``bibtexparser``, a package the app already
contains, and pip then wandered through ever older versions of other packages.

So it is done in two steps, both pip's own:

1. a dry run *without* ``--target``, which sees what the app has and reports only
   what is missing, at versions that fit the app's (the constraints file);
2. those exact packages, and nothing else, into the add-ons folder.

Ready-made packages (wheels) are preferred. One that exists only as source is
prepared by pip if it is pure Python; one that needs a compiler fails with the
compiler's message.

**The app's own packages always win** (the add-ons folder is last on the import
path), so a package the app ships is never fetched, even when an add-on asks for
another version of it: that is noted in the report instead. The constraints file
pins only the app's compiled packages (numpy, torch, Qt ...), where a wrong version
cannot work. Pinning everything made pip search for ever: the Materials Project
client needs botocore, botocore asks for python-dateutil below 3, the app has 4, and
pip tried two thousand versions of boto3 looking for one that did not mind.

Both steps are pip started as a helper of its own. In a packaged app that is the
launcher again; see :func:`lumacryst.core.child.own_program` for how it is found.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from lumacryst.core import child

#: Ready-made packages (wheels) wherever there is one. A package published only as
#: source is prepared by pip, with the launcher standing in for Python
#: (``child._as_python``); that works for pure Python, not for one that needs a compiler.
COMMON = ("--no-input", "--disable-pip-version-check", "--prefer-binary")


#: Packages an add-on lists but works without, and which would have to be built from
#: source on the user's machine. MACE imports python-hostlist only to train on several
#: nodes of a SLURM cluster, and goes on without it (``slurm_distributed.py``).
NOT_NEEDED = {"python-hostlist": "MACE uses it only for training on a SLURM cluster"}
_PLACEHOLDER = "0+lumacryst"


def placeholders(folder: str | Path) -> Path:
    """Fill ``folder`` with an empty package for each of :data:`NOT_NEEDED`, for the dry
    run to choose instead of the real one, and return a constraints file that makes it.
    None of them is ever installed (see :func:`needed`)."""
    import zipfile

    folder = Path(folder)
    lines = []
    for name in NOT_NEEDED:
        stem = f"{name.replace('-', '_')}-{_PLACEHOLDER}"
        info = f"{stem}.dist-info"
        with zipfile.ZipFile(folder / f"{stem}-py3-none-any.whl", "w") as wheel:
            about = f"Metadata-Version: 2.1\nName: {name}\nVersion: {_PLACEHOLDER}\n"
            wheel.writestr(f"{info}/METADATA", about)
            tags = "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
            wheel.writestr(f"{info}/WHEEL", tags)
            wheel.writestr(f"{info}/RECORD", "")
        lines.append(f"{name}=={_PLACEHOLDER}\n")
    path = folder / "not-needed.txt"
    path.write_text("".join(lines), encoding="utf-8")
    return path


#: Packages with one compiled part that they work without. CHGNet publishes ready-made
#: packages for Python up to 3.12 only; for a later one pip compiles ``cygraph``, which
#: needs a C++ compiler few Windows computers have. Without it CHGNet builds its graphs
#: in Python: the same energies, forces, stresses and moments to the last digit, in the
#: same time (NaCl and Fe up to 216 atoms, 31 Dec 2026).
COMPILED_PART_OPTIONAL = frozenset({"chgnet"})


def from_source(report: dict) -> set[str]:
    """The packages of a pip ``--report`` that pip would build from source."""
    found = set()
    for item in report.get("install", []) or []:
        url = (item.get("download_info") or {}).get("url") or ""
        name = (item.get("metadata") or {}).get("name")
        if name and url.split("#")[0].endswith((".tar.gz", ".zip")):
            found.add(_key(name))
    return found


def without_compiled_part(item: str, folder: Path, log: str | None, run) -> str:
    """Fetch the source of ``item`` (``name==version``) into ``folder`` and take its
    compiled part out. Returns the folder for pip to install, or ``item`` as it was if
    that did not work, for pip to try the ordinary way."""
    import tarfile

    folder.mkdir(parents=True)
    name = item.partition("==")[0]
    logging = ["--log", log] if log else []
    code = int(run(child.command("pip", "download", *COMMON, "--no-deps", "--no-binary", name,
                                 "--dest", str(folder), *logging, item)))  # fmt: skip
    archives = list(folder.glob("*.tar.gz"))
    if code != 0 or len(archives) != 1:
        return item
    with tarfile.open(archives[0]) as archive:
        archive.extractall(folder / "source", filter="data")
    setups = list((folder / "source").glob("*/setup.py"))
    if len(setups) != 1 or not (setups[0].parent / "pyproject.toml").is_file():
        return item
    # everything but the compiled part is described in pyproject.toml
    setups[0].write_text("from setuptools import setup\n\nsetup()\n", encoding="utf-8")
    say(log, f"{item} has no ready-made package for this Python: installing it without its "
             "compiled part, which it does not need.")  # fmt: skip
    return str(setups[0].parent)


def _key(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def shipped(target: str | Path) -> dict[str, str]:
    """Name -> version of every installed package that is *not* in the add-ons
    folder: the application's own, which an add-on must not replace."""
    target = Path(target).resolve()
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"] if dist.metadata else None
        if not name or not dist.version:
            continue
        try:
            place = Path(str(dist.locate_file(""))).resolve()
        except OSError:
            continue
        if place != target and target not in place.parents:
            found.setdefault(_key(name), dist.version)
    return found


def needed(report: dict, shipped: dict[str, str] | None = None) -> list[str]:
    """``name==version`` for everything a pip ``--report`` says would be installed,
    without the packages the application ships (``shipped``, see above)."""
    wanted = []
    for item in report.get("install", []) or []:
        meta = item.get("metadata") or {}
        if meta.get("name") and meta.get("version"):
            if shipped and _key(meta["name"]) in shipped:
                continue
            if _key(meta["name"]) in NOT_NEEDED and meta["version"] == _PLACEHOLDER:
                continue
            wanted.append(f"{meta['name']}=={meta['version']}")
    return wanted


def kept(report: dict, shipped: dict[str, str]) -> list[str]:
    """One line per package the add-on wanted at another version than the app's."""
    lines = []
    for item in report.get("install", []) or []:
        meta = item.get("metadata") or {}
        mine = shipped.get(_key(meta.get("name") or ""))
        if mine and mine != meta.get("version"):
            lines.append(
                f"{meta['name']}: this add-on asks for {meta['version']}, LumaCryst has "
                f"{mine} and keeps it."
            )
    return lines


def missing(wanted, target: str | Path) -> list[str]:
    """Which of ``wanted`` (``name==version``) are not in the add-ons folder."""
    have = {}
    for dist in metadata.distributions(path=[str(target)]):
        name = dist.metadata["Name"] if dist.metadata else None
        if name and dist.version:
            have[_key(name)] = dist.version
    out = []
    for item in wanted:
        name, _, version = item.partition("==")
        if have.get(_key(name)) != version:
            out.append(item)
    return out


def clear_scripts(target: str | Path) -> None:
    """Take the folder of command-line scripts out of pip's way.

    pip puts the ``.exe`` scripts of the packages into ``bin`` and, when it installs
    again, deletes that folder first. On Windows the deletion is refused while
    anything has the folder or a script in it open (a virus scanner, a window of the
    file manager, a helper still running), and pip then ended with an error although
    every package was in place. The app never uses those scripts, so the folder is
    removed beforehand, or moved aside when it cannot be removed."""
    import shutil

    scripts = Path(target) / "bin"
    if not scripts.exists():
        return
    shutil.rmtree(scripts, ignore_errors=True)
    if scripts.exists():
        for n in range(1, 50):
            aside = scripts.with_name(f"bin.old-{n}")
            if not aside.exists():
                with contextlib.suppress(OSError):
                    scripts.rename(aside)
                break
    for old in Path(target).glob("bin.old-*"):  # those of earlier runs, now free
        shutil.rmtree(old, ignore_errors=True)


def say(log: str | None, text: str) -> None:
    """Tell the user: on standard output, and in the log file the Add-ons window
    reads (a packaged helper may have no standard output at all)."""
    print(text, flush=True)
    if log:
        try:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"LumaCryst: {text}\n")
        except OSError:
            pass


def resolve_command(packages, constraint: str, report: str, log: str | None,
                    stand_ins: Path | None = None) -> list[str]:  # fmt: skip
    extra = ["--log", log] if log else []
    if stand_ins is not None:
        extra += ["--constraint", str(stand_ins), "--find-links", str(stand_ins.parent)]
    return child.command("pip", "install", "--dry-run", *COMMON, "--constraint", constraint,
                         "--report", report, *extra, *packages)  # fmt: skip


def fetch_command(wanted, target: str, log: str | None) -> list[str]:
    extra = ["--log", log] if log else []
    # --no-compile: no .pyc files at install time. LumaCryst keeps them under its own
    # cache folder, and for PyTorch's deepest modules that path passed Windows' 260
    # characters, filling the log with hundreds of errors that were not the failure.
    return child.command("pip", "install", *COMMON, "--no-deps", "--no-compile",
                         "--target", target, "--upgrade", *extra, *wanted)  # fmt: skip


def main(argv=None, run=subprocess.call) -> int:
    parser = argparse.ArgumentParser(prog="lumacryst.core.addon_install")
    parser.add_argument("--target", required=True)
    parser.add_argument("--constraint", required=True)
    parser.add_argument("--log")
    parser.add_argument("packages", nargs="+")
    args = parser.parse_args(argv)
    if args.log:
        os.environ[child.LOG_ENV] = args.log  # for the launcher standing in for Python
    try:
        code = _install(args, run)
    except Exception:  # whatever it is, the window must be able to show it
        import traceback

        say(args.log, "the installer itself failed:\n" + traceback.format_exc())
        return 1
    # a helper killed by a signal comes back negative, which would leave as 250 or so
    return code if 0 <= code <= 125 else 1


def _install(args, run) -> int:
    with tempfile.TemporaryDirectory(prefix="lumacryst-addon-") as scratch:
        report = Path(scratch) / "report.json"
        stand_ins = placeholders(scratch)
        code = int(run(resolve_command(args.packages, args.constraint, str(report), args.log,
                                       stand_ins)))  # fmt: skip
        if code != 0:
            say(
                args.log,
                f"The requirements could not be worked out (pip ended with code {code}); "
                "nothing was installed. pip's own messages above say which package and "
                "why. A package that has to be compiled from source code needs LumaCryst "
                "installed with pip instead.",
            )
            return code
        try:
            plan = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            say(args.log, f"pip's report could not be read ({error}); nothing was installed.")
            return 1
    mine = shipped(args.target)
    wanted = needed(plan, mine)
    for line in kept(plan, mine):
        say(args.log, line)
    if not wanted:
        say(args.log, "Everything this needs is already installed.")
        return 0
    say(args.log, f"Installing {len(wanted)} package(s): {' '.join(wanted)}")
    Path(args.target).mkdir(parents=True, exist_ok=True)
    clear_scripts(args.target)
    with tempfile.TemporaryDirectory(
        prefix="lumacryst-addon-", ignore_cleanup_errors=True
    ) as build:
        built = from_source(plan) & COMPILED_PART_OPTIONAL
        sources = [
            without_compiled_part(item, Path(build) / str(n), args.log, run)
            if _key(item.partition("==")[0]) in built
            else item
            for n, item in enumerate(wanted)
        ]
        code = int(run(fetch_command(sources, args.target, args.log)))
    if code != 0:
        absent = missing(wanted, args.target)
        if not absent:
            # pip copies the packages first and the scripts last: it is the scripts
            # folder it could not replace (see clear_scripts)
            say(
                args.log,
                f"pip ended with code {code} while tidying up, after every package was "
                "in place: the add-on is installed. Restart LumaCryst before using it.",
            )
            return 0
        say(
            args.log,
            f"pip ended with code {code}; the add-on is not complete. Missing: " + " ".join(absent),
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
