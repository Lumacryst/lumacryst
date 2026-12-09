"""Point the installer build at a locally built icet wheel, or leave icet out.

    python tools/bundle_icet.py FOLDER

Used by the release workflow on Windows and macOS, where Briefcase installs
ready-built packages only and icet publishes none. With one ``icet-*.whl`` in FOLDER
the ``icet`` requirement of ``[tool.briefcase]`` in pyproject.toml becomes a
reference to that file; with none, the requirement is removed, so the installer is
built without icet instead of not being built. Only the working copy of the build
machine is changed; nothing is committed.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LINE = re.compile(r'^(\s*)"icet[^"\n]*",[ \t]*\n', re.MULTILINE)


def rewrite(text: str, wheel: Path | None) -> str:
    """pyproject.toml with the icet requirement replaced (or, without a wheel, removed)."""
    if not LINE.search(text):
        raise SystemExit("pyproject.toml has no icet requirement to change")
    if wheel is None:
        return LINE.sub("", text, count=1)
    return LINE.sub(lambda m: f'{m.group(1)}"icet @ {wheel.resolve().as_uri()}",\n', text, count=1)


def main(argv: list[str]) -> int:
    folder = Path(argv[0]) if argv else Path("icet-wheel")
    wheels = sorted(folder.glob("icet-*.whl"))
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject.write_text(
        rewrite(pyproject.read_text(encoding="utf-8"), wheels[0] if wheels else None),
        encoding="utf-8",
    )
    print(f"icet from {wheels[0].name}" if wheels else "no icet wheel: built without icet")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
