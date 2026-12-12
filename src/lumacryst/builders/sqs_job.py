"""Make SQS candidates in a process of its own (B09).

An anneal of a hundred atoms takes tens of seconds and an ATAT search minutes, so
the window starts this module as a helper (``core.child``) and goes on working. The
two talk through files in one folder, never through pipes (a windowed launcher may
have none):

* ``request.json`` and ``parent.extxyz`` are written by the window;
* ``progress.json`` is rewritten as candidates arrive;
* ``candidate_<k>.extxyz`` and ``result.json`` are the answer, or ``error.txt``.

A process, not a thread, because it can be stopped at any moment, mcsqs's wrapper
changes the working directory, and icet's anneal would hold the window's
interpreter. ``read_result`` is the window's side of it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REQUEST, PROGRESS, RESULT, ERROR = "request.json", "progress.json", "result.json", "error.txt"
PARENT = "parent.extxyz"
MCSQS_FOLDER = "mcsqs"


def _replace(path: Path, text: str) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def write_request(folder, structure, settings: dict) -> None:
    from ase.io import write

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    atoms = structure.to_ase().copy()
    atoms.calc = None
    atoms.info = {}
    for name in list(atoms.arrays):
        if name not in ("numbers", "positions"):
            del atoms.arrays[name]
    atoms.set_constraint()
    write(str(folder / PARENT), atoms, format="extxyz")
    _replace(folder / REQUEST, json.dumps(settings))


def _report_dict(candidate) -> dict:
    r = candidate.report
    return dict(
        elements=list(r.elements), concentrations=r.concentrations, achieved=r.achieved,
        atoms=r.atoms, cutoffs=list(r.cutoffs), deviations=list(r.deviations), steps=r.steps,
        notes=list(r.notes), objective=candidate.objective, source=candidate.source,
        score=r.score, pair_range=r.pair_range,
    )  # fmt: skip


def write_candidates(folder, candidates) -> None:
    from ase.io import write

    folder = Path(folder)
    rows = []
    for k, candidate in enumerate(candidates):
        name = f"candidate_{k}.extxyz"
        atoms = candidate.atoms.copy()
        atoms.calc = None
        atoms.info = {}
        write(str(folder / name), atoms, format="extxyz")
        rows.append({"file": name, **_report_dict(candidate)})
    _replace(folder / RESULT, json.dumps({"candidates": rows}))


def read_result(folder):
    """The candidates a finished (or stopped) job left, best first, or []."""
    from ase.io import read

    from lumacryst.builders.alloys import Candidate, SqsReport

    folder = Path(folder)
    try:
        rows = json.loads((folder / RESULT).read_text(encoding="utf-8"))["candidates"]
    except (OSError, ValueError, KeyError):
        return []
    found = []
    for row in rows:
        atoms = read(str(folder / row["file"]), format="extxyz")
        objective = row.get("objective")
        report = SqsReport(
            elements=tuple(row["elements"]), concentrations=row["concentrations"],
            achieved=row["achieved"], atoms=row["atoms"], cutoffs=tuple(row["cutoffs"]),
            deviations=tuple(row["deviations"]), steps=row["steps"], notes=list(row["notes"]),
            score=row.get("score"), pair_range=float(row.get("pair_range") or 0.0),
        )  # fmt: skip
        found.append(Candidate(atoms, report, objective, row.get("source", "")))
    return found


def salvage(folder, settings: dict) -> list:
    """After a stop: what mcsqs had written by then, scored and ranked."""
    from ase.io import read

    from lumacryst.builders import alloys
    from lumacryst.core.data import Structure

    folder = Path(folder)
    got = alloys.collect_mcsqs(folder / MCSQS_FOLDER)
    if not got:
        return []
    parent = Structure.from_ase(read(str(folder / PARENT), format="extxyz"))
    primitive = parent.to_ase()
    fractions = {k: float(v) for k, v in settings["composition"].items()}
    names = tuple(fractions)
    sites = alloys.mixing_sites(parent, settings.get("sublattice"))
    cuts = [float(c) for c in settings.get("cutoffs", ()) if float(c) > 0]
    space = target = None
    try:
        space = alloys._cluster_space(primitive, names, sites, cuts)
        target = alloys._random_vector(space, fractions)
    except Exception:
        pass
    found = []
    for atoms, objective, name in got:
        report = alloys._score(space, target, atoms, names, 0, fractions, cuts)
        report.notes.append("the search was stopped before its time was up")
        found.append(alloys.Candidate(atoms, report, objective, f"mcsqs, {name}"))
    found.sort(key=lambda c: c.merit)
    return found


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1:
        print("usage: sqs_job FOLDER", file=sys.stderr)
        return 2
    folder = Path(argv[0])
    try:
        from ase.io import read

        from lumacryst.builders import alloys
        from lumacryst.core.data import Structure

        settings = json.loads((folder / REQUEST).read_text(encoding="utf-8"))
        parent = Structure.from_ase(read(str(folder / PARENT), format="extxyz"))

        def progress(done, total, text):
            _replace(folder / PROGRESS, json.dumps({"done": done, "total": total, "text": text}))

        settings = dict(settings)
        composition = {k: float(v) for k, v in settings.pop("composition").items()}
        candidates = alloys.sqs_candidates(
            parent, composition, progress=progress, workdir=folder / MCSQS_FOLDER, **settings
        )
        write_candidates(folder, candidates)
    except Exception as e:
        import traceback

        expected = type(e).__name__ == "AlloyError"
        _replace(folder / ERROR, str(e) if expected else traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
