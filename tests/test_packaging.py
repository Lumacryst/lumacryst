"""The packaging configuration must agree with the package it packages.

None of this is checked by building an installer in CI for every commit — that
takes an hour and three runners. These are the cheap checks that catch the ways
a release goes wrong quietly: a version that says one thing in the app and
another on the file you downloaded, an icon that is not there, an entry point
Briefcase cannot call.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import lumacryst

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())
BRIEFCASE = PYPROJECT["tool"]["briefcase"]
APP = BRIEFCASE["app"]["lumacryst"]


def test_the_installer_version_matches_the_package_version():
    """Briefcase cannot read hatch's dynamic version, so it carries its own copy.

    Two copies drift, and the drift is invisible until someone reports a bug
    from "0.1.0" that was fixed in the 0.2.0 they are actually running.
    """
    assert BRIEFCASE["version"] == lumacryst.__version__, (
        f"pyproject [tool.briefcase] version is {BRIEFCASE['version']!r} but "
        f"lumacryst.__version__ is {lumacryst.__version__!r}; update both."
    )


def test_the_version_is_a_release_number():
    parts = lumacryst.__version__.split(".")
    assert len(parts) == 3, "expected major.minor.patch"
    assert all(p.isdigit() for p in parts), lumacryst.__version__


def test_every_icon_the_installers_ask_for_is_there():
    """Briefcase takes `icon` as a base name and appends the extension each
    platform wants; a missing one fails an hour into a release build."""
    base = ROOT / APP["icon"]
    for suffix in (".ico", ".icns", ".png"):
        assert base.with_suffix(suffix).is_file(), f"missing {base.name}{suffix}"
    for size in (16, 32, 64, 128, 256, 512, 1024):
        assert (base.parent / f"{base.name}-{size}.png").is_file(), f"missing {size} px icon"


def test_the_packaged_app_has_an_entry_point_to_call():
    """A Briefcase app runs the package as a module, not the console script."""
    from lumacryst import __main__

    assert callable(__main__.main)


def test_the_installer_carries_what_the_gui_needs():
    """The bundle gets no pip, so anything the window imports at startup has to
    be in `requires` — a missing one is a build that installs and will not open."""
    required = {
        r.split(">")[0].split("=")[0].split(";")[0].strip().lower() for r in APP["requires"]
    }
    for needed in ("pyside6", "pygfx", "wgpu", "rendercanvas", "ase", "pymatgen", "numpy"):
        assert needed in required, f"{needed} is missing from the bundled requirements"


def test_the_interface_builder_pin_holds_in_the_installer_too():
    """The pin that keeps B17/B24 working (see pyproject) is in two places now,
    and an installer built without it would ship a hanging Interface dialog."""
    pins = [r for r in APP["requires"] if r.startswith("pymatgen-core")]
    assert pins == ["pymatgen-core<2026.12"], pins


def test_no_gpl_package_is_bundled():
    """LumaCryst is BSD-3 and the installers are redistributed, so a GPL
    dependency in the bundle would be a licensing problem, not a preference.
    ffmpeg, abTEM and BoltzTraP2 are the three that keep being tempting."""
    every = list(APP["requires"])
    for platform in ("macOS", "windows", "linux"):
        every.extend(APP.get(platform, {}).get("requires", []))
    bundled = " ".join(every).lower()
    for gpl in ("ffmpeg", "abtem", "boltztrap", "imageio-ffmpeg"):
        assert gpl not in bundled, f"{gpl} is GPL and must not be bundled"


@pytest.mark.parametrize("platform", ["macOS", "windows", "linux"])
def test_each_platform_is_configured(platform):
    assert platform in APP, f"no [tool.briefcase.app.lumacryst.{platform}] section"


def test_the_release_notes_exist_and_say_the_builds_are_unsigned():
    """The security warning is the first thing a user meets, and a release that
    does not explain it reads like a compromised download."""
    notes = (ROOT / ".github" / "RELEASE_BODY.md").read_text().lower()
    assert "not code-signed" in notes or "unsigned" in notes
    for topic in ("smartscreen", "potcar", "safe mode"):
        assert topic in notes, f"the release notes should mention {topic}"
