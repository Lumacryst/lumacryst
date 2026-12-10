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

Only ready-made packages (wheels) are taken; one that exists only as source is
reported as such, not attempted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from lumacryst.core import child

COMMON = ("--no-input", "--disable-pip-version-check", "--only-binary", ":all:")


def needed(report: dict) -> list[str]:
    """``name==version`` for everything a pip ``--report`` says would be installed."""
    wanted = []
    for item in report.get("install", []) or []:
        meta = item.get("metadata") or {}
        if meta.get("name") and meta.get("version"):
            wanted.append(f"{meta['name']}=={meta['version']}")
    return wanted


def resolve_command(packages, constraint: str, report: str, log: str | None) -> list[str]:
    extra = ["--log", log] if log else []
    return child.command("pip", "install", "--dry-run", *COMMON, "--constraint", constraint,
                         "--report", report, *extra, *packages)  # fmt: skip


def fetch_command(wanted, target: str, log: str | None) -> list[str]:
    extra = ["--log", log] if log else []
    return child.command("pip", "install", *COMMON, "--no-deps", "--target", target,
                         "--upgrade", *extra, *wanted)  # fmt: skip


def main(argv=None, run=subprocess.call) -> int:
    parser = argparse.ArgumentParser(prog="lumacryst.core.addon_install")
    parser.add_argument("--target", required=True)
    parser.add_argument("--constraint", required=True)
    parser.add_argument("--log")
    parser.add_argument("packages", nargs="+")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="lumacryst-addon-") as scratch:
        report = Path(scratch) / "report.json"
        code = run(resolve_command(args.packages, args.constraint, str(report), args.log))
        if code != 0:
            print(
                "The requirements could not be worked out; nothing was installed. If pip "
                "says above that there is no matching distribution, the package is only "
                "published as source code for this Python, which an installed LumaCryst "
                "cannot build; it needs LumaCryst installed with pip.",
                flush=True,
            )
            return int(code)
        try:
            wanted = needed(json.loads(report.read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            print(f"pip's report could not be read ({error}); nothing was installed.", flush=True)
            return 1
    if not wanted:
        print("Everything this needs is already installed.", flush=True)
        return 0
    print(f"Installing {len(wanted)} package(s): {' '.join(wanted)}", flush=True)
    Path(args.target).mkdir(parents=True, exist_ok=True)
    return int(run(fetch_command(wanted, args.target, args.log)))


if __name__ == "__main__":
    sys.exit(main())
