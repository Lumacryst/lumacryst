"""Python from a pipeline (O03): a script that rebuilds what the window shows.

Every step is asked for plain ASE code; the ones that have no short equivalent fall
back to calling the LumaCryst step itself, which is still reproducible and makes it
obvious which parts are ours. The script runs on its own, without the GUI.
"""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

from lumacryst.pipeline.document import BuildSource, FileSource, MemorySource, PipelineState

HEADER = """\"\"\"Written by LumaCryst {version} on {date}.

Rebuilds the structure that was open, step by step.{note}
\"\"\""""
ASE_ONLY = "every step below is plain ASE"
MIXED = "steps marked LumaCryst call the app's own code (pip install lumacryst)"


def literal(value) -> str:
    """A Python literal for a step's parameter."""
    if isinstance(value, tuple):
        return "(" + ", ".join(literal(v) for v in value) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, float):
        return repr(round(value, 10))
    if isinstance(value, Path):
        return repr(str(value))
    return repr(value)


def call(step) -> str:
    """The step as a constructor call, e.g. ``Supercell(repeat=(2, 2, 1))``."""
    given = []
    empty = type(step)()
    for f in fields(step):
        value = getattr(step, f.name)
        if value != getattr(empty, f.name, object()):
            given.append(f"{f.name}={literal(value)}")
    return f"{type(step).__name__}({', '.join(given)})"


def source_lines(source) -> tuple[list[str], list[str]]:
    """Imports and code that make the starting structure."""
    if isinstance(source, FileSource):
        fmt = f", format={source.format!r}" if source.format else ""
        return (["from ase.io import read"],
                [f"atoms = read({str(source.path)!r}{fmt})"])  # fmt: skip
    if isinstance(source, BuildSource):
        return _builder_lines(source)
    if isinstance(source, MemorySource):
        return ([], ["# The structure came from a script or the clipboard; load it here:",
                     "# atoms = read('structure.xyz')", "atoms = None"])  # fmt: skip
    return ([], [f"# unknown source: {source!r}", "atoms = None"])


def _builder_lines(source: BuildSource) -> tuple[list[str], list[str]]:
    p = dict(source.params)
    arguments = ", ".join(f"{k}={literal(v)}" for k, v in sorted(p.items()))
    builder = source.builder
    if builder == "bulk":
        return (["from lumacryst.builders.crystals import build_bulk"],
                [f"atoms = build_bulk({arguments})"])  # fmt: skip
    if builder == "surface":
        return (["from lumacryst.builders.crystals import build_standard_surface"],
                [f"atoms = build_standard_surface({arguments})"])  # fmt: skip
    if builder == "nanoparticle":
        return (["from lumacryst.builders.nanoparticles import build_nanoparticle"],
                [f"atoms = build_nanoparticle({arguments})"])  # fmt: skip
    if builder == "spacegroup":
        return (["from lumacryst.builders.spacegroup import build_from_spacegroup"],
                [f"atoms = build_from_spacegroup({arguments})"])  # fmt: skip
    return ([], [f"# builder {builder!r} is not written out yet", "atoms = None"])


def script(state: PipelineState, output: str | None = None, frame: int = 0,
           flavour: str = "ase") -> str:  # fmt: skip
    """A runnable script for ``state``.

    ``flavour`` "ase" uses plain ASE wherever a step has an equivalent and falls back
    to LumaCryst for the rest; "lumacryst" uses the pipeline throughout, which is
    exactly what the app did.
    """
    from datetime import date

    from lumacryst import __version__

    imports, body = source_lines(state.source)
    if frame:
        body.append(f"# the window was showing frame {frame} of the trajectory")
    pure_ase = not isinstance(state.source, BuildSource)
    if flavour == "lumacryst":
        return _pipeline_script(state, output, frame)
    for step in state.steps:
        lines = step.python()
        if lines is None:
            pure_ase = False
            imports.append(f"from lumacryst.pipeline.steps import {type(step).__name__}")
            body.append(f"atoms = {call(step)}.apply_to(atoms)  # LumaCryst")
            continue
        for line in lines:
            if line.startswith("import ") or line.startswith("from "):
                imports.append(line)
            else:
                body.append(line)
    if output:
        imports.append("from ase.io import write")
        body.append(f"write({output!r}, atoms)")
    note = f"\n\nNote: {ASE_ONLY if pure_ase else MIXED}." if state.steps else ""
    head = HEADER.format(version=__version__, date=date.today().isoformat(), note=note)
    return "\n".join([head, "", *_unique(imports), "", *body, ""])


def _pipeline_script(state: PipelineState, output: str | None, frame: int) -> str:
    """The same pipeline through LumaCryst's own API."""
    from datetime import date

    from lumacryst import __version__

    names = sorted({type(s).__name__ for s in state.steps})
    imports = ["from lumacryst.pipeline.document import Document"]
    if names:
        imports.append("from lumacryst.pipeline.steps import " + ", ".join(names))
    source = state.source
    if isinstance(source, FileSource):
        body = [f"document = Document.open({str(source.path)!r})"]
    elif isinstance(source, BuildSource):
        params = ", ".join(f"{k}={literal(v)}" for k, v in sorted(dict(source.params).items()))
        body = [f"document = Document.build({source.builder!r}, {params})"]
    else:
        body = ["# the structure came from a script; open a file instead",
                "document = Document.open('structure.xyz')"]  # fmt: skip
    if frame:
        body.append(f"document.set_frame({frame})")
    body += [f"document.apply({call(step)})" for step in state.steps]
    body.append("atoms = document.data.structure.to_ase()")
    if output:
        imports.append("from ase.io import write")
        body.append(f"write({output!r}, atoms)")
    head = HEADER.format(version=__version__, date=date.today().isoformat(),
                         note="\n\nNote: this is the pipeline as the app ran it.")  # fmt: skip
    return "\n".join([head, "", *_unique(imports), "", *body, ""])


def _unique(lines: list[str]) -> list[str]:
    """Tidy imports: one line per module, names merged and sorted."""
    plain, from_module = [], {}
    for line in lines:
        if line.startswith("from ") and " import " in line:
            module, names = line[5:].split(" import ", 1)
            from_module.setdefault(module, set()).update(n.strip() for n in names.split(","))
        elif line not in plain:
            plain.append(line)
    out = sorted(plain)
    for module in sorted(from_module):
        out.append(f"from {module} import " + ", ".join(sorted(from_module[module])))
    return out
