"""Chainable, Atomsk-style command line (O05).

    lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp

One file in, a list of operations applied **in the order they are written**, one
file out. That ordering is the whole point and is why this is parsed by hand rather
than with argparse: ``--delete`` before ``--duplicate`` leaves one hole, and after
it leaves a hole in every copy, so a parser that gathers flags into a namespace and
loses their order would quietly do the wrong one.

Every operation is an existing pipeline step. Nothing here computes anything: the
chain builds the same `Document` the window builds, which means a script and a
session cannot drift apart, and `--python` can print the equivalent script (O03)
because the pipeline already knows how.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)


class ChainError(ValueError):
    """The chain cannot be built or run."""


@dataclass(frozen=True)
class Operation:
    """One ``--something`` and what it needs."""

    name: str
    takes: int  # how many values follow; -1 for "the rest of a known shape"
    help: str
    build: object  # (values) -> Step


def _ints(values, name, count):
    try:
        return [int(v) for v in values]
    except ValueError as e:
        raise ChainError(f"--{name} wants {count} whole number(s), got {' '.join(values)}") from e


def _floats(values, name, count):
    try:
        return [float(v) for v in values]
    except ValueError as e:
        raise ChainError(f"--{name} wants {count} number(s), got {' '.join(values)}") from e


def _axis(value: str, name: str) -> int:
    letters = {"a": 0, "b": 1, "c": 2, "x": 0, "y": 1, "z": 2}
    if value.lower() not in letters:
        raise ChainError(f"--{name} wants an axis (a, b or c), not {value!r}")
    return letters[value.lower()]


def _build_table() -> dict[str, Operation]:
    from lumacryst.pipeline import steps

    def duplicate(values):
        nx, ny, nz = _ints(values, "duplicate", 3)
        if min(nx, ny, nz) < 1:
            raise ChainError("--duplicate wants positive repeats")
        return steps.Supercell(repeat=(nx, ny, nz))

    def vacuum(values):
        # The step sets the gap along c, which is where a slab's vacuum goes; an
        # axis is still accepted so the command reads the way people write it, and
        # anything but c is refused rather than silently applied to c.
        if len(values) == 2:
            if _axis(values[0], "vacuum") != 2:
                raise ChainError(
                    "vacuum is set along c; orient the cell first (--orient) if the "
                    "gap belongs on another axis"
                )
            size = _floats(values[1:], "vacuum", 1)[0]
        else:
            size = _floats(values, "vacuum", 1)[0]
        return steps.SetVacuum(vacuum=size)

    def orient(values):
        a = _ints(values[0:3], "orient", 9)
        b = _ints(values[3:6], "orient", 9)
        c = _ints(values[6:9], "orient", 9)
        return steps.OrientCrystal(a=tuple(a), b=tuple(b), c=tuple(c))

    def rattle(values):
        amount = _floats(values[:1], "rattle", 1)[0]
        seed = int(values[1]) if len(values) > 1 else 0
        return steps.Rattle(amplitude=amount, seed=seed)

    def strain(values):
        six = _floats(values, "strain", 6)
        return steps.Strain(voigt=tuple(six), scale_atoms=True)

    def sort_atoms(values):
        key = values[0].lower()
        allowed = ("element", "x", "y", "z", "a", "b", "c")
        if key not in allowed:
            raise ChainError(f"--sort wants one of {', '.join(allowed)}, not {key!r}")
        return steps.SortAtoms(key=key)

    def replace(values):
        """Swap one element for another.

        Which atoms those are is not known until the file is open, so this returns
        something the runner calls with the document -- the one operation whose
        arguments are about the structure rather than about the cell.
        """

        def when_open(document):
            symbols = list(document.data.structure.symbols)
            found = tuple(i for i, s in enumerate(symbols) if s == values[0])
            if not found:
                raise ChainError(
                    f"there is no {values[0]} in this structure; it holds "
                    f"{', '.join(sorted(set(symbols)))}"
                )
            return steps.SetElement(indices=found, symbol=values[1])

        return when_open

    def centre(values):
        where = values[0].lower() if values else "cell"
        allowed = ("cell", "origin", "vacuum")
        if where not in allowed:
            raise ChainError(f"--centre wants one of {', '.join(allowed)}, not {where!r}")
        return steps.Center(about=where)

    def remove_duplicates(values):
        tolerance = _floats(values, "remove-duplicates", 1)[0] if values else 0.1
        return steps.RemoveDuplicates(tolerance=tolerance)

    def fix_layers(values):
        return steps.FixLayers(layers=_ints(values, "fix-layers", 1)[0])

    return {
        op.name: op
        for op in (
            Operation("duplicate", 3, "NX NY NZ — repeat the cell", duplicate),
            Operation("vacuum", -1, "[c] SIZE — vacuum along c, in Å", vacuum),
            Operation("orient", 9, "A1 A2 A3 B1 B2 B3 C1 C2 C3 — cut a new cell", orient),
            Operation("rattle", -1, "AMOUNT [SEED] — random displacements, in Å", rattle),
            Operation("strain", 6, "XX YY ZZ YZ XZ XY — Voigt strain", strain),
            Operation("sort", 1, "KEY — element, x, y, z, a, b or c", sort_atoms),
            Operation("replace", 2, "FROM TO — swap one element for another", replace),
            Operation("centre", -1, "[cell|origin|vacuum] — centre the structure", centre),
            Operation("center", -1, "the same as --centre", centre),
            Operation("wrap", 0, "put every atom inside the cell", lambda _v: steps.Wrap()),
            Operation(
                "primitive",
                0,
                "the primitive cell",
                lambda _v: steps.StandardCell(kind="primitive"),
            ),
            Operation(
                "conventional",
                0,
                "the conventional cell",
                lambda _v: steps.StandardCell(kind="conventional"),
            ),
            Operation(
                "symmetrize",
                0,
                "refine towards the detected symmetry",
                lambda _v: steps.Symmetrize(),
            ),
            Operation(
                "remove-duplicates",
                -1,
                "[TOLERANCE] — drop atoms on top of each other",
                remove_duplicates,
            ),
            Operation("fix-layers", 1, "N — hold the bottom N layers still", fix_layers),
        )
    }


OPERATIONS = None  # built on first use, so importing the CLI stays cheap


def table() -> dict[str, Operation]:
    global OPERATIONS
    if OPERATIONS is None:
        OPERATIONS = _build_table()
    return OPERATIONS


def looks_like_a_chain(argv: list[str]) -> bool:
    """Whether these arguments are a headless chain rather than "open this file".

    ``lumacryst file.cif`` opens the window, as it always has; the same file with an
    operation or an output after it is a chain. Deciding by the presence of a known
    operation rather than by any flag means a mistyped option opens the window with
    a complaint rather than silently doing nothing.
    """
    if not argv:
        return False
    known = table()
    for item in argv[1:]:
        if item in ("-o", "--output", "--python", "--list-operations"):
            return True
        if item.startswith("--") and item[2:] in known:
            return True
    return False


def parse(argv: list[str]):
    """``(input path, [steps], output path, options)`` from a chain.

    Parsed by hand, in order, because the order is what the operations mean.
    """
    known = table()
    if not argv:
        raise ChainError("give a structure file to start from")
    source = argv[0]
    if source.startswith("-"):
        raise ChainError(f"the first argument is the file to read, not {source!r}")

    built, output = [], None
    options = {"python": False, "frame": 0, "format": None}
    index = 1
    while index < len(argv):
        item = argv[index]
        if item in ("-o", "--output"):
            if index + 1 >= len(argv):
                raise ChainError("-o wants a file name")
            output = argv[index + 1]
            index += 2
            continue
        if item == "--python":
            options["python"] = True
            index += 1
            continue
        if item == "--frame":
            options["frame"] = int(argv[index + 1])
            index += 2
            continue
        if item == "--format":
            options["format"] = argv[index + 1]
            index += 2
            continue
        if not item.startswith("--"):
            raise ChainError(
                f"{item!r} is not an operation; operations start with -- (try --list-operations)"
            )
        name = item[2:]
        if name not in known:
            close = [k for k in known if k.startswith(name[:3])]
            hint = f"; did you mean --{close[0]}?" if close else ""
            raise ChainError(f"unknown operation --{name}{hint} (try --list-operations)")
        operation = known[name]
        values = _values_for(argv, index, operation, known)
        built.append(operation.build(values))
        index += 1 + len(values)
    return source, built, output, options


def _values_for(argv, index, operation, known) -> list[str]:
    """The values belonging to one operation, stopping at the next one."""
    rest = []
    position = index + 1
    while position < len(argv):
        item = argv[position]
        if item.startswith("--") and item[2:] in known:
            break
        if item in ("-o", "--output", "--python", "--frame", "--format"):
            break
        rest.append(item)
        position += 1
        if operation.takes >= 0 and len(rest) == operation.takes:
            break
    if operation.takes >= 0 and len(rest) != operation.takes:
        raise ChainError(
            f"--{operation.name} wants {operation.takes} value(s) "
            f"({operation.help}); it got {len(rest)}"
        )
    return rest


def describe() -> str:
    """Every operation, for ``--list-operations``."""
    known = table()
    width = max(len(name) for name in known)
    lines = ["Operations, applied in the order you write them:"]
    seen = set()
    for name, operation in known.items():
        if operation.build in seen:
            continue
        seen.add(operation.build)
        lines.append(f"  --{name:<{width}}  {operation.help}")
    lines += [
        "",
        "  -o, --output FILE   where to write the result",
        "  --format NAME       force the output format",
        "  --frame N           which frame of a trajectory to start from",
        "  --python            print the equivalent Python script instead (O03)",
        "",
        "Example: lumacryst in.cif --duplicate 2 2 1 --vacuum c 15 -o slab.vasp",
    ]
    return "\n".join(lines)


def run(argv: list[str]) -> int:
    """Apply a chain and write the result."""
    from lumacryst.io.writers import write_structure
    from lumacryst.pipeline.document import Document

    if "--list-operations" in argv:
        print(describe())
        return 0
    try:
        source, built, output, options = parse(argv)
    except ChainError as e:
        print(f"error: {e}")
        return 2

    path = Path(source)
    if not path.exists():
        print(f"error: {path} does not exist")
        return 2
    try:
        document = Document.open(path)
        if options["frame"]:
            document.set_frame(int(options["frame"]))
        for step in built:
            # an operation that needs the structure (--replace) comes as a callable
            document.apply(step(document) if callable(step) else step)
    except Exception as e:
        print(f"error: {e}")
        return 1

    if options["python"]:
        from lumacryst.pipeline.codegen import script

        print(script(document.state))
        return 0
    if not output:
        structure = document.data.structure
        print(
            f"{path.name}: {len(structure)} atoms after {len(built)} operation(s). "
            "Give -o to write it somewhere."
        )
        return 0
    try:
        write_structure(document.data, output, format=options["format"])
    except Exception as e:
        print(f"error: {output} could not be written: {e}")
        return 1
    print(f"Wrote {output}")
    return 0
