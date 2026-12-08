"""Inputs for other simulation codes (I05).

Saving a structure as a file another code can read is one step; handing that code a
file it will actually accept is another. ASE writes most of these formats, and what
this module adds is the preparation each code needs and the honest account of what the
file does not contain:

* **LAMMPS refuses a skewed box.** A data file is valid only if each tilt is no larger
  than half the box length beside it, and ASE's writer leaves the cell as it finds it
  unless asked not to — so a perfectly good triclinic cell becomes a file LAMMPS stops
  on with "triclinic box skew is too large". The cell is reduced here before writing,
  masses are included (LAMMPS cannot run without them), and velocities travel with the
  file when the structure has them.
* **Quantum ESPRESSO cannot be written without pseudopotentials.** ASE raises a bare
  ``KeyError`` on the first element it has no pseudopotential name for. Placeholder
  names are filled in, of the form every pseudopotential library uses, and the report
  says plainly that they must be replaced with the real files.
* **Every one of these files is a geometry, not a calculation.** Cut-offs, functionals,
  convergence thresholds and pseudopotentials are the user's to choose, and a file that
  pretended otherwise would be worse than one that says so. Each code's entry lists
  what has to be added before the input will run.

The set of codes is deliberately curated rather than "everything ASE can write": a
list of sixty formats is not a menu. Anything else ASE supports is still reachable
through Save As, which uses the full format registry (A01).
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class CodeError(Exception):
    """Raised when an input cannot be written, with the reason in words."""


@dataclass(frozen=True)
class Code:
    """One simulation code we can write an input for."""

    key: str
    name: str
    #: The ASE format name.
    format: str
    #: What the file is usually called.
    filename: str
    #: What the user still has to supply before the input will run.
    missing: tuple[str, ...] = ()
    #: Anything worth knowing about how the file was prepared.
    note: str = ""
    #: Whether the format carries the cell (a molecule-only format does not).
    periodic: bool = True
    #: Only offered for a structure that holds core-shell pairs (B35).
    shells: bool = False

    @property
    def extension(self) -> str:
        return Path(self.filename).suffix

    def describe(self) -> str:
        text = f"{self.name} — {self.filename}"
        if self.missing:
            text += f"; you still need: {', '.join(self.missing)}"
        return text


#: The codes offered, in the order a plasma of users would expect them.
CODES: dict[str, Code] = {
    "vasp": Code(
        "vasp",
        "VASP",
        "vasp",
        "POSCAR",
        ("INCAR", "KPOINTS", "POTCAR"),
        "Use Electronic → VASP Inputs for a full set of input files.",
    ),
    "espresso": Code(
        "espresso",
        "Quantum ESPRESSO",
        "espresso-in",
        "scf.in",
        ("real pseudopotential files", "cut-offs", "convergence settings"),
        "Pseudopotential names are placeholders of the form <Element>.upf.",
    ),
    "lammps": Code(
        "lammps",
        "LAMMPS",
        "lammps-data",
        "structure.data",
        ("a force field (pair_style and coefficients)", "an input script"),
        "The cell is reduced so the box skew is within what LAMMPS accepts, "
        "and masses are written.",
    ),
    "lammps-cs": Code(
        "lammps-cs",
        "LAMMPS (core-shell)",
        "",
        "coreshell.data",
        (
            "pair_style born/coul/long/cs or similar, and the spring (bond_style harmonic)",
            "an input script with fix nve and the CORESHELL thermostat groups",
        ),
        "atom_style full, a type for cores and one for shells of each element, a bond "
        "for every pair and the CS-Info section.",
        shells=True,
    ),
    "gulp": Code(
        "gulp",
        "GULP",
        "",
        "structure.gin",
        ("the potentials (buck, spring, …)", "the keywords for the run you want"),
        "Cell and fractional coordinates, with core and shel lines and their charges.",
    ),
    "castep": Code(
        "castep", "CASTEP", "castep-cell", "structure.cell", ("a .param file", "pseudopotentials")
    ),
    "abinit": Code(
        "abinit",
        "ABINIT",
        "abinit-in",
        "structure.abi",
        ("pseudopotentials", "cut-off and k-point settings"),
    ),
    "aims": Code("aims", "FHI-aims", "aims", "geometry.in", ("control.in with species defaults",)),
    "dftb": Code("dftb", "DFTB+", "gen", "geo.gen", ("dftb_in.hsd", "Slater-Koster files")),
    "elk": Code("elk", "Elk", "elk-in", "elk.in", ("task and cut-off settings",)),
    "nwchem": Code(
        "nwchem", "NWChem", "nwchem-in", "nwchem.nwi", ("basis set", "theory block"), periodic=False
    ),
    "gaussian": Code(
        "gaussian",
        "Gaussian",
        "gaussian-in",
        "input.com",
        ("method and basis set",),
        periodic=False,
    ),
    "onetep": Code(
        "onetep", "ONETEP", "onetep-in", "structure.dat", ("pseudopotentials", "cut-off energy")
    ),
    "crystal": Code("crystal", "CRYSTAL", "crystal", "fort.34", ("the d12 input deck",)),
    "wien2k": Code(
        "wien2k", "WIEN2k", "struct", "case.struct", ("RMT radii", "the rest of the case directory")
    ),
    "xsf": Code("xsf", "XCrySDen / XSF", "xsf", "structure.xsf", ()),
    "cube": Code("cube", "Gaussian cube", "cube", "structure.cube", ()),
}

#: Pseudopotential file names are a placeholder of this form.
PSEUDO_PATTERN = "{element}.upf"


@dataclass
class InputReport:
    """What was written, and what the user still has to do."""

    code: str = ""
    path: Path | None = None
    atoms: int = 0
    prepared: list[str] = field(default_factory=list)
    missing: tuple[str, ...] = ()
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        name = self.path.name if self.path else "?"
        text = f"{self.code}: wrote {name} ({self.atoms} atoms)"
        if self.prepared:
            text += ". " + " ".join(self.prepared)
        if self.missing:
            text += f" Still needed: {', '.join(self.missing)}."
        return text


def codes_for(structure) -> list[Code]:
    """The codes that can take this structure, periodic or not."""
    periodic = bool(getattr(structure, "has_cell", False))
    shells = False
    if structure is not None and hasattr(structure, "to_ase"):
        from lumacryst.builders.coreshell import pairs

        shells = bool(pairs(structure.to_ase()))
    return [code for code in CODES.values()
            if (periodic or not code.periodic) and (shells or not code.shells)]  # fmt: skip


def write_input(data, path, code: str = "lammps", kpoints=None,
                pseudopotentials: dict[str, str] | None = None, atom_style: str = "atomic",
                velocities: bool | None = None) -> InputReport:  # fmt: skip
    """Write a structure as an input for another code. Returns an :class:`InputReport`."""
    from ase.io import write

    if code not in CODES:
        raise CodeError(f"unknown code {code!r}; try one of {', '.join(CODES)}")
    entry = CODES[code]
    structure = getattr(data, "structure", data)
    if structure is None or not len(structure):
        raise CodeError("there are no atoms to write")
    atoms = structure.to_ase() if hasattr(structure, "to_ase") else structure
    if entry.periodic and not np.linalg.matrix_rank(np.asarray(atoms.cell, float)) == 3:
        raise CodeError(
            f"{entry.name} needs a periodic cell. Use Build → Tidy Cell to put a box "
            "around the structure first."
        )
    path = Path(path)
    report = InputReport(code=entry.name, path=path, atoms=len(atoms), missing=entry.missing)
    options: dict = {}
    if code in ("lammps-cs", "gulp"):
        from lumacryst.builders import coreshell

        try:
            text = (coreshell.lammps_data(atoms) if code == "lammps-cs"
                    else coreshell.gulp_input(atoms))  # fmt: skip
        except coreshell.CoreShellError as error:
            raise CodeError(str(error)) from error
        path.write_text(text)
        summary = coreshell.report(atoms)
        report.prepared.append(f"{summary.shells} shell(s) on {summary.cores} core(s); "
                               f"total charge {summary.charge:+.4g} e.")  # fmt: skip
        report.warnings.extend(summary.notes)
        report.warnings.append(entry.note)
        return report

    if code == "lammps":
        charged = atoms.has("initial_charges") and bool(np.any(atoms.get_initial_charges()))
        if charged and atom_style == "atomic":
            # An ionic model is no use without its charges, and "atomic" has no
            # column for them: write the style that does.
            atom_style = "charge"
            total = float(atoms.get_initial_charges().sum())
            report.prepared.append(
                f"The atoms carry charges, so the file uses atom_style charge "
                f"(total charge {total:+.4g} e)."
            )
        options.update(reduce_cell=True, masses=True, atom_style=str(atom_style))
        report.prepared.append(
            "The cell was reduced so the box skew is within what LAMMPS accepts, and "
            "masses were written."
        )
        has_velocities = atoms.has("momenta")
        if velocities if velocities is not None else has_velocities:
            if not has_velocities:
                raise CodeError(
                    "this structure has no velocities to write; "
                    "set them with Dynamics → Velocities first"
                )
            options["velocities"] = True
            report.prepared.append("Velocities were written with the atoms.")
    elif code == "espresso":
        names = pseudopotentials or {
            symbol: PSEUDO_PATTERN.format(element=symbol) for symbol in set(atoms.symbols)
        }
        options["pseudopotentials"] = names
        if pseudopotentials is None:
            report.prepared.append(
                "Pseudopotential names are placeholders "
                f"({', '.join(sorted(names.values())[:3])}…): replace them with your files."
            )
        if kpoints is not None:
            options["kpts"] = tuple(int(v) for v in kpoints)
            report.prepared.append(f"A {'×'.join(str(int(v)) for v in kpoints)} k-point grid "
                                   "was written.")  # fmt: skip
        options["input_data"] = _espresso_namelists(atoms)
        report.prepared.append(
            "The control and system namelists are a plain scf starting point; check "
            "the cut-offs against your pseudopotentials."
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            write(str(path), atoms, format=entry.format, **options)
        except KeyError as error:  # a missing pseudopotential, typically
            raise CodeError(
                f"{entry.name} needs more than a geometry: {error} was not supplied"
            ) from error
        except Exception as error:
            raise CodeError(f"{entry.name} input could not be written: {error}") from error
    if not path.exists() or path.stat().st_size == 0:
        raise CodeError(f"{entry.name} input came out empty")
    if entry.note:
        report.warnings.append(entry.note)
    return report


def _espresso_namelists(atoms) -> dict:
    """A plain scf input: enough to run, obvious about what to check."""
    control = {
        "calculation": "scf",
        "prefix": "lumacryst",
        "outdir": "./out",
        "pseudo_dir": "./pseudo",
        "tprnfor": True,
        "tstress": True,
    }
    system = {
        "ecutwfc": 60.0,
        "ecutrho": 480.0,
        "occupations": "smearing",
        "smearing": "mv",
        "degauss": 0.01,
    }
    return {
        "control": control,
        "system": system,
        "electrons": {"conv_thr": 1e-8, "mixing_beta": 0.4},
    }


def default_name(code: str, source: str | Path | None = None) -> str:
    """What to call the file for this code, based on the structure's own name."""
    entry = CODES.get(code)
    if entry is None:
        raise CodeError(f"unknown code {code!r}")
    if entry.filename in ("POSCAR", "fort.34", "geometry.in", "geo.gen", "elk.in"):
        return entry.filename  # these codes insist on the name
    stem = Path(source).stem if source else "structure"
    return f"{stem}{entry.extension}" if entry.extension else entry.filename
