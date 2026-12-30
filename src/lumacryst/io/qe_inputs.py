"""Quantum ESPRESSO inputs (R50): pw.x inputs by task, with the post-processing
inputs a band structure or a density of states needs, the pseudopotentials from the
user's own folder, and a ``run.sh`` that runs the steps in order.

The physics follows VASP Inputs (:mod:`lumacryst.io.vasp_inputs`) so the two codes
get the same choices: the k-point mesh from a spacing (one k-point across vacuum, Γ
for molecules), spin polarisation and initial moments (Materials Project values,
or a chosen antiferromagnetic order), Materials Project U values, DFT-D3, a dipole
correction for slabs and charged cells. Settings and units follow the pw.x input
description (QE 7.x): energies in Ry, the cell in Å, positions as fractions. Every
namelist line carries a comment saying why it is there.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lumacryst.analysis.dimensionality import classify, vacuum_gaps
from lumacryst.analysis.magnetic_order import MagneticOrder, moments
from lumacryst.core.cancel import tracked
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.pseudopotentials import Pseudo, PseudoError, PseudoLibrary, cutoffs
from lumacryst.io.vasp_inputs import (
    hubbard_values,
    initial_moments,
    kpoint_mesh,
    magnetic_cell,
    slab_centre,
    spin_polarised,
)

EV_PER_RY = 13.605693122994
EV_A_PER_RY_BOHR = 25.71104309541616  # force unit

TASKS = {
    "relax": "Relaxation: atoms and cell",
    "relax_ions": "Relaxation: atoms only (fixed cell)",
    "static": "Static (self-consistent) run",
    "bands": "Band structure (scf + bands on a k-path + bands.x)",
    "dos": "Density of states (scf + nscf + dos.x + projwfc.x)",
}
FUNCTIONALS = {
    "PBE": "PBE (GGA)",
    "PBEsol": "PBEsol (GGA for solids)",
    "HSE06": "HSE06 (hybrid; static runs and relaxations)",
}
VDW = {"none": "None", "D3": "DFT-D3 (zero damping)", "D3BJ": "DFT-D3(BJ)"}


@dataclass(frozen=True)
class QeSettings:
    task: str = "relax"
    functional: str = "PBE"
    spin: str = "auto"  # "auto", "on", "off"
    hubbard_u: str = "auto"  # "auto" (Materials Project rule) or "off"
    vdw: str = "none"
    dipole: str = "auto"  # "auto" (on for slabs), "on", "off"
    kspacing: float = 0.25  # Å⁻¹ including 2π, as VASP's KSPACING
    dos_kspacing_factor: float = 0.5
    ecutwfc: float | None = None  # Ry; None: from the pseudopotentials
    ecutrho: float | None = None
    pseudos: dict[str, str] = field(default_factory=dict)  # element -> file name
    line_divisions: int = 40
    magnetic_order: MagneticOrder | None = None
    charge: float = 0.0  # +1: one electron removed (tot_charge)
    smearing: float = 0.01  # Ry, Marzari-Vanderbilt
    prefix: str = "lumacryst"


@dataclass
class QeRun:
    """What :func:`prepare` produces: one folder of inputs run in order."""

    name: str
    structure: Structure
    inputs: dict[str, str]  # file name -> text, in the order they run
    steps: list[tuple[str, str, str]]  # (program, input, output)
    pseudos: dict[str, Pseudo | None]  # element -> pseudopotential (None: not found)
    notes: list[str]


# --------------------------------------------------------------------------- namelists
def _value(v) -> str:
    if isinstance(v, bool):
        return ".true." if v else ".false."
    if isinstance(v, int | np.integer):
        return str(int(v))
    if isinstance(v, float | np.floating):
        text = f"{float(v):.10g}"
        return text if any(c in text for c in ".e") else text + ".0"
    return "'" + str(v).replace("'", "") + "'"


class Namelist:
    def __init__(self, name: str):
        self.name = name
        self.entries: list[tuple[str, str, str]] = []

    def set(self, key: str, value, comment: str = "") -> None:
        text = _value(value)
        for i, (k, _v, c) in enumerate(self.entries):
            if k == key:
                self.entries[i] = (key, text, comment or c)
                return
        self.entries.append((key, text, comment))

    def note(self, comment: str) -> None:
        self.entries.append(("!", comment, ""))

    def get(self, key: str) -> str | None:
        return next((v for k, v, _c in self.entries if k == key), None)

    def text(self) -> str:
        width = max((len(f"{k} = {v}") for k, v, _ in self.entries if k != "!"), default=0)
        lines = [f"&{self.name}"]
        for k, v, c in self.entries:
            if k == "!":
                lines.append(f"  ! {v}")
                continue
            entry = f"{k} = {v}"
            lines.append(f"  {entry:<{width}}  ! {c}" if c else f"  {entry}")
        lines.append("/")
        return "\n".join(lines)


def _ascii(text: str) -> str:
    for a, b in (("Å", "A"), ("μ", "mu"), ("²", "^2"), ("–", "-"), ("Γ", "G"), ("×", "x"),
                 ("≥", ">="), ("\u2019", "'")):  # fmt: skip
        text = text.replace(a, b)
    return text.encode("ascii", "replace").decode("ascii")


# --------------------------------------------------------------------------- species
@dataclass
class _Species:
    label: str
    element: str
    moment: float
    pseudo: Pseudo | None
    file: str


def _species(structure: Structure, start: np.ndarray | None, pseudos) -> tuple[list, list]:
    """Species and the species label of each atom: atoms of one element with different
    initial moments are different species (Fe1, Fe2), as pw.x needs for an order."""
    keys: dict[tuple[str, float], int] = {}
    per_atom = []
    for i, el in enumerate(structure.symbols):
        m = round(float(start[i]), 3) if start is not None else 0.0
        per_atom.append(keys.setdefault((el, m), len(keys)))
    count = {}
    for el, _m in keys:
        count[el] = count.get(el, 0) + 1
    seen: dict[str, int] = {}
    species = []
    for (el, m), _k in sorted(keys.items(), key=lambda kv: kv[1]):
        seen[el] = seen.get(el, 0) + 1
        label = el if count[el] == 1 else f"{el}{seen[el]}"
        p = pseudos.get(el)
        species.append(_Species(label, el, m, p, p.name if p else f"{el}.UPF"))
    return species, [species[k].label for k in per_atom]


def _hubbard_orbital(element: str) -> str:
    from pymatgen.core import Element

    e = Element(element)
    if e.block == "f":
        return f"{e.row - 2}f"
    return f"{e.row - 1}d"


# --------------------------------------------------------------------------- pw.x input
def _pseudos_for(elements: list[str], s: QeSettings, library: PseudoLibrary | None):
    out: dict[str, Pseudo | None] = {}
    notes = []
    for el in elements:
        if library is None:
            out[el] = None
            continue
        try:
            out[el] = library.pick(el, s.pseudos.get(el), "PBE" if s.functional != "PBEsol"
                                   else "PBEsol")  # fmt: skip
        except PseudoError as error:
            out[el] = None
            notes.append(f"{error}: the input names {el}.UPF; put one in pseudo/.")
    return out, notes


def build_pw(structure: Structure, s: QeSettings, pseudos: dict[str, Pseudo | None],
             calculation: str, kpoints: str, nbnd: int | None = None,
             occupations: str = "smearing") -> tuple[str, list[str]]:  # fmt: skip
    """A pw.x input for ``calculation`` (scf, nscf, bands, relax, vc-relax)."""
    notes: list[str] = []
    kind, _dims = classify(structure)
    slab = kind in ("slab", "wire")
    nat = len(structure)
    start = None
    if spin_polarised(structure, s):
        given = moments(structure)
        start = np.asarray(given if given is not None else initial_moments(structure.symbols))
    species, labels = _species(structure, start, pseudos)
    known = [p for p in pseudos.values() if p is not None]

    control = Namelist("CONTROL")
    control.set("calculation", calculation, {
        "scf": "self-consistent run", "nscf": "non-self-consistent, on the scf density",
        "bands": "eigenvalues along the k-path, on the scf density",
        "relax": "atoms relaxed, cell fixed", "vc-relax": "atoms and cell relaxed",
    }.get(calculation, ""))  # fmt: skip
    control.set("prefix", s.prefix, "files in outdir are named after this")
    control.set("outdir", "./tmp", "wavefunctions and charge density")
    control.set("pseudo_dir", "./pseudo", "the pseudopotentials, copied here by LumaCryst")
    control.set("verbosity", "high" if calculation in ("bands", "nscf") else "low",
                "print every band" if calculation in ("bands", "nscf") else "")  # fmt: skip
    if calculation in ("scf", "relax", "vc-relax"):
        control.set("tprnfor", True, "print forces")
    if calculation in ("scf", "vc-relax"):
        control.set("tstress", True, "print the stress")
    if calculation in ("relax", "vc-relax"):
        control.set("nstep", 200, "maximum ionic steps")
        control.set("forc_conv_thr", round(0.02 / EV_A_PER_RY_BOHR, 6),
                    "stop below 0.02 eV/A (Ry/bohr)")  # fmt: skip
        control.set("etot_conv_thr", 1e-5 * nat, "energy change between steps (Ry)")

    system = Namelist("SYSTEM")
    system.set("ibrav", 0, "the cell is given in CELL_PARAMETERS")
    system.set("nat", nat)
    system.set("ntyp", len(species))
    if s.ecutwfc:
        ecutwfc = float(s.ecutwfc)
        ecutrho = float(s.ecutrho or ecutwfc * max((p.dual for p in known), default=8.0))
        system.set("ecutwfc", ecutwfc, "wavefunction cutoff (Ry), chosen by the user")
        system.set("ecutrho", ecutrho, "density cutoff (Ry)")
    elif len(known) == len(pseudos) and known:
        ecutwfc, ecutrho, more = cutoffs(known)
        notes += more
        sources = sorted({p.source for p in known})
        system.set("ecutwfc", ecutwfc, f"largest suggested cutoff ({', '.join(sources)})")
        system.set("ecutrho", ecutrho, "largest suggested; at least 4x (NC) or 8x (US, PAW)")
    else:
        system.set("ecutwfc", 50.0, "no pseudopotentials read: check this cutoff")
        system.set("ecutrho", 400.0, "8x ecutwfc, for ultrasoft or PAW")
        notes.append("ecutwfc 50 Ry and ecutrho 400 Ry are placeholders: no pseudopotential "
                     "library is set. Use the cutoffs your pseudopotentials need.")  # fmt: skip
    if occupations == "tetrahedra_opt":
        system.set("occupations", "tetrahedra_opt", "optimised tetrahedra, for the DOS")
    else:
        system.set("occupations", "smearing", "safe for metals and insulators")
        system.set("smearing", "mv", "Marzari-Vanderbilt cold smearing")
        system.set("degauss", float(s.smearing),
                   f"smearing width (Ry) = {s.smearing * EV_PER_RY:.3f} eV")  # fmt: skip
    if nbnd:
        system.set("nbnd", int(nbnd), "bands above the occupied ones")
    if s.functional == "PBEsol":
        system.set("input_dft", "pbesol", "PBEsol, overriding the pseudopotentials' functional")
        made = {p.gga for p in known}
        if made and made != {"PBEsol"}:
            made = ", ".join(sorted(made))
            notes.append(f"PBEsol with pseudopotentials made for {made}: use PBEsol ones if "
                         "you have them.")  # fmt: skip
    elif s.functional == "HSE06":
        system.set("input_dft", "hse", "HSE06")
        mesh = [int(x) for x in kpoints.split()[-6:-3]] if "automatic" in kpoints else [1, 1, 1]
        for i, n in enumerate(mesh):
            system.set(f"nqx{i + 1}", max(1, math.ceil(n / 2)),
                       "q-mesh for exact exchange: half the k-mesh")  # fmt: skip
        notes.append("HSE06 in pw.x is expensive: the exact-exchange q-mesh is half the k-mesh "
                     "(nqx); converge it. Hybrid band structures need Wannier interpolation "
                     "and are not written here.")  # fmt: skip
    if s.vdw != "none":
        system.set("vdw_corr", "dft-d3", VDW[s.vdw])
        system.set("dftd3_version", 3 if s.vdw == "D3" else 4,
                   "zero damping" if s.vdw == "D3" else "Becke-Johnson damping")  # fmt: skip
    if abs(s.charge) > 1e-9:
        system.set("tot_charge", float(s.charge), f"{s.charge:+g}: electrons removed (+)")
        notes.append(f"Charged cell ({s.charge:+g} e): pw.x adds a uniform background. The "
                     "energy needs a finite-size correction before use in a formation "
                     "energy (Electronic → Defect Energies).")  # fmt: skip
    if start is not None:
        system.set("nspin", 2, "spin polarised")
        for i, sp in enumerate(species, start=1):
            if abs(sp.moment) < 1e-9:
                continue
            z = sp.pseudo.zval if sp.pseudo and sp.pseudo.zval else None
            frac = max(-1.0, min(1.0, sp.moment / z)) if z else math.copysign(0.5, sp.moment)
            system.set(f"starting_magnetization({i})", round(frac, 4),
                       f"{sp.label}: {sp.moment:+g} muB of {z:g} valence electrons"
                       if z else f"{sp.label}: no valence known, half polarised")  # fmt: skip
        if s.magnetic_order is not None:
            notes.append(f"Magnetic order {s.magnetic_order.name}: species "
                         + ", ".join(f"{sp.label} ({sp.moment:+g} muB)" for sp in species)
                         + ". Compare total energies per formula unit with the ferromagnetic "
                         "run at the same cutoffs and k-spacing.")  # fmt: skip
        elif moments(structure) is None:
            notes.append("Initial moments are ferromagnetic (Materials Project values); "
                         "choose an antiferromagnetic order to compare.")  # fmt: skip
    dipole = s.dipole == "on" or (s.dipole == "auto" and kind == "slab")
    if dipole and kind == "slab" and calculation in ("scf", "relax"):
        axis = int(np.argmax(vacuum_gaps(structure)))
        centre = slab_centre(structure, axis)
        vacuum = float(vacuum_gaps(structure)[axis]) / float(
            np.linalg.norm(structure.cell[axis]))  # fmt: skip
        eopreg = round(min(0.1, 0.5 * vacuum), 4)
        middle = (centre + 0.5) % 1.0  # the middle of the vacuum
        # tefield and dipfield are &CONTROL variables; the rest are &SYSTEM ones
        control.set("tefield", True, "sawtooth potential, needed by dipfield")
        control.set("dipfield", True, "dipole correction for the slab")
        system.set("edir", axis + 1, "along the vacuum direction (lattice vector)")
        system.set("emaxpos", round((middle - eopreg / 2) % 1.0, 4),
                   "where the correction starts: in the vacuum")  # fmt: skip
        system.set("eopreg", eopreg, "width of the region where it falls")
        system.set("eamp", 0.0, "no external field: the dipole correction only")
    u = hubbard_values(list(dict.fromkeys(structure.symbols)), s)

    electrons = Namelist("ELECTRONS")
    static_like = calculation in ("scf", "nscf", "bands")
    electrons.set("conv_thr", (1e-9 if static_like else 1e-8) * nat,
                  "scf accuracy (Ry), scaled by the number of atoms")  # fmt: skip
    electrons.set("electron_maxstep", 120, "maximum scf steps")
    electrons.set("mixing_beta", 0.3 if slab or start is not None else 0.4,
                  "smaller for slabs and magnets, which slosh" if slab or start is not None
                  else "density mixing")  # fmt: skip
    if calculation == "bands":
        electrons.set("diago_full_acc", True, "empty states as accurate as filled ones")

    blocks = [control.text(), system.text(), electrons.text()]
    if calculation in ("relax", "vc-relax"):
        ions = Namelist("IONS")
        ions.set("ion_dynamics", "bfgs", "quasi-Newton (BFGS)")
        blocks.append(ions.text())
    if calculation == "vc-relax":
        cell = Namelist("CELL")
        cell.set("cell_dynamics", "bfgs", "cell relaxed with BFGS")
        cell.set("press_conv_thr", 0.5, "stop below 0.5 kbar")
        blocks.append(cell.text())
        notes.append("vc-relax ends with an scf in the final cell. If the volume changed "
                     "much, run once more from the final cell: the plane-wave basis was set "
                     "for the starting one (Pulay stress).")  # fmt: skip

    cards = ["ATOMIC_SPECIES"]
    for sp in species:
        from ase.data import atomic_masses, atomic_numbers

        cards.append(f"  {sp.label:<4} {atomic_masses[atomic_numbers[sp.element]]:10.4f}  "
                     f"{sp.file}")  # fmt: skip
    cards.append("")
    cards.append("CELL_PARAMETERS angstrom")
    for row in structure.cell:
        cards.append("  " + "  ".join(f"{x:16.10f}" for x in row))
    cards.append("")
    fixed = structure.fixed if calculation in ("relax", "vc-relax") else None
    if fixed is not None and not np.any(fixed):
        fixed = None
    cards.append("ATOMIC_POSITIONS crystal")
    frac = structure.to_ase().get_scaled_positions(wrap=False)
    frac[np.abs(frac) < 1e-12] = 0.0  # no "-0.0000000000"
    for i, (label, f) in enumerate(zip(labels, frac, strict=True)):
        hold = "  0 0 0" if fixed is not None and fixed[i] else ""
        cards.append(f"  {label:<4} " + "  ".join(f"{x:14.10f}" for x in f) + hold)
    if fixed is not None:
        notes.append(f"{int(np.sum(fixed))} atoms are held fixed (0 0 0 after their "
                     "positions).")  # fmt: skip
    cards.append("")
    cards.append(kpoints)
    if u:
        cards.append("")
        cards.append("HUBBARD {ortho-atomic}")
        for sp in species:
            if u.get(sp.element, 0) > 0:
                cards.append(f"  U {sp.label}-{_hubbard_orbital(sp.element)} {u[sp.element]:g}")
        notes.append("DFT+U with the Materials Project U values (" + ", ".join(
            f"{e} {v:g} eV" for e, v in u.items() if v > 0) + "), written as a HUBBARD card "
            "(QE 7.1 or later). They were fitted for VASP's projectors: with QE's "
            "ortho-atomic projectors the same U is not the same correction, so take them as "
            "a starting point or compute your own with hp.x.")  # fmt: skip
    head = f"! {TASKS.get(s.task, calculation)} - {structure.formula} - written by LumaCryst"
    return _ascii(head + "\n" + "\n".join(blocks) + "\n" + "\n".join(cards) + "\n"), notes


# --------------------------------------------------------------------------- k-points
def mesh_card(structure: Structure, spacing: float) -> tuple[str, tuple[int, int, int]]:
    mesh = kpoint_mesh(structure, spacing)
    kind, _ = classify(structure)
    if kind in ("molecule", "cluster") or not structure.has_cell:
        return "K_POINTS gamma", mesh
    return (f"K_POINTS automatic\n  {mesh[0]} {mesh[1]} {mesh[2]}  0 0 0", mesh)


def path_card(kpath, divisions: int) -> str:
    """K_POINTS crystal_b: each corner with the number of points to the next; a break
    between segments is a jump of one point."""
    from lumacryst.analysis.kpath import vasp_label

    lines = []
    for k, seg in enumerate(kpath.segments):
        for j, (label, f) in enumerate(seg):
            last = j == len(seg) - 1
            weight = 1 if last and k < len(kpath.segments) - 1 else (0 if last else divisions)
            lines.append(f"  {f[0]:12.8f} {f[1]:12.8f} {f[2]:12.8f}  {weight:4d}  "
                         f"! {vasp_label(label)}")  # fmt: skip
    return f"K_POINTS crystal_b\n  {len(lines)}\n" + "\n".join(lines)


def _electrons(structure: Structure, pseudos, charge: float) -> float | None:
    if any(p is None or p.zval is None for p in pseudos.values()):
        return None
    return sum(pseudos[el].zval for el in structure.symbols) - charge


def _nbnd(structure, pseudos, s) -> int | None:
    n = _electrons(structure, pseudos, s.charge)
    if n is None:
        return None
    half = n / 2
    return int(max(math.ceil(1.5 * half), math.ceil(half) + 8))


# --------------------------------------------------------------------------- whole runs
def prepare(data: DataCollection | Structure, s: QeSettings,
            library: PseudoLibrary | None = None) -> QeRun:  # fmt: skip
    """The inputs of one run folder for the settings."""
    structure = data.structure if isinstance(data, DataCollection) else data
    if structure is None or len(structure) == 0:
        raise ValueError("there is no structure")
    if s.task not in TASKS:
        raise ValueError(f"unknown task {s.task!r}")
    if s.magnetic_order is not None and s.spin == "off":
        raise ValueError("a magnetic order needs spin polarisation (spin is off)")
    if s.functional == "HSE06" and s.task in ("bands", "dos"):
        raise ValueError("hybrid band structures and DOS in pw.x need Wannier interpolation; "
                         "run HSE06 as a static run or a relaxation")  # fmt: skip
    structure = magnetic_cell(structure, s)
    kind, _ = classify(structure)
    if s.task == "bands":
        return _bands(structure, s, library)
    elements = list(dict.fromkeys(structure.symbols))
    pseudos, notes = _pseudos_for(elements, s, library)
    if s.task in ("relax", "relax_ions"):
        cell_fixed = s.task == "relax_ions" or kind in ("slab", "wire", "molecule", "cluster")
        calc = "relax" if cell_fixed else "vc-relax"
        if s.task == "relax" and cell_fixed and kind in ("slab", "wire"):
            notes.append("A slab keeps its cell (relax, not vc-relax): relaxing the vacuum "
                         "makes no sense.")  # fmt: skip
        card, _ = mesh_card(structure, s.kspacing)
        text, more = build_pw(structure, s, pseudos, calc, card)
        inputs, steps = {"relax.in": text}, [("pw.x", "relax.in", "relax.out")]
    elif s.task == "static":
        card, _ = mesh_card(structure, s.kspacing)
        text, more = build_pw(structure, s, pseudos, "scf", card)
        inputs, steps = {"scf.in": text}, [("pw.x", "scf.in", "scf.out")]
    else:  # dos
        card, _ = mesh_card(structure, s.kspacing)
        scf, more = build_pw(structure, s, pseudos, "scf", card)
        dense, _ = mesh_card(structure, s.kspacing * s.dos_kspacing_factor)
        nscf, extra = build_pw(structure, s, pseudos, "nscf", dense,
                               _nbnd(structure, pseudos, s), "tetrahedra_opt")  # fmt: skip
        more += [n for n in extra if n not in more]
        inputs = {"scf.in": scf, "nscf.in": nscf, "dos.in": _dos_in(s),
                  "projwfc.in": _pdos_in(s)}  # fmt: skip
        steps = [("pw.x", "scf.in", "scf.out"), ("pw.x", "nscf.in", "nscf.out"),
                 ("dos.x", "dos.in", "dos.out"),
                 ("projwfc.x", "projwfc.in", "projwfc.out")]  # fmt: skip
        notes.append("dos.dat: total DOS (states/eV) and its integral; pdos.pdos_atm#..: "
                     "projected on each atom and orbital; projwfc.out: Lowdin "
                     "charges.")  # fmt: skip
    notes = notes + [n for n in more if n not in notes] + _pseudo_notes(pseudos, structure, s)
    return QeRun(s.task, structure, inputs, steps, pseudos, notes)


def _dos_in(s: QeSettings) -> str:
    n = Namelist("DOS")
    n.set("prefix", s.prefix)
    n.set("outdir", "./tmp")
    n.set("fildos", "dos.dat", "energy (eV), DOS, integrated DOS")
    n.set("DeltaE", 0.01, "energy step (eV)")
    return n.text() + "\n"


def _pdos_in(s: QeSettings) -> str:
    n = Namelist("PROJWFC")
    n.set("prefix", s.prefix)
    n.set("outdir", "./tmp")
    n.set("filpdos", "pdos", "pdos.pdos_tot and one file per atom and orbital")
    n.set("DeltaE", 0.01, "energy step (eV)")
    return n.text() + "\n"


def _bands(structure: Structure, s: QeSettings, library) -> QeRun:
    from lumacryst.analysis.kpath import standard_kpath

    kind, _ = classify(structure)
    if kind != "bulk":
        raise ValueError("band paths are generated for bulk crystals (slab paths are planned)")
    kpath = standard_kpath(structure, "setyawan_curtarolo")
    prim = kpath.structure
    notes = [f"k-path {kpath.text} (Setyawan-Curtarolo) on the standard primitive cell "
             f"({len(prim)} atoms)."]  # fmt: skip
    if not kpath.matches_cell(structure.cell):
        notes.append("The structure was converted to the standard primitive cell, which "
                     "the path is defined for; both runs use it.")  # fmt: skip
    elements = list(dict.fromkeys(prim.symbols))
    pseudos, more = _pseudos_for(elements, s, library)
    card, _ = mesh_card(prim, s.kspacing)
    scf, n1 = build_pw(prim, replace(s, task="static"), pseudos, "scf", card)
    bands, n2 = build_pw(prim, s, pseudos, "bands", path_card(kpath, s.line_divisions),
                         _nbnd(prim, pseudos, s))  # fmt: skip
    pp = Namelist("BANDS")
    pp.set("prefix", s.prefix)
    pp.set("outdir", "./tmp")
    pp.set("filband", "bands.dat", "bands.dat.gnu: k-distance and energy (eV), for plotting")
    pp.set("lsym", False, "no symmetry labels (fails on some cells)")
    inputs = {"scf.in": scf, "bands.in": bands, "bands_pp.in": pp.text() + "\n"}
    steps = [("pw.x", "scf.in", "scf.out"), ("pw.x", "bands.in", "bands.out"),
             ("bands.x", "bands_pp.in", "bands_pp.out")]  # fmt: skip
    every = notes + more + [n for n in n1 + n2 if n not in notes]
    return QeRun("bands", prim, inputs, steps, pseudos,
                 every + _pseudo_notes(pseudos, prim, s))  # fmt: skip


def _pseudo_notes(pseudos, structure, s: QeSettings) -> list[str]:
    missing = [el for el, p in pseudos.items() if p is None]
    if missing:
        names = ", ".join(el + ".UPF" for el in missing)
        return [
            f"No pseudopotential read for {', '.join(missing)}: the inputs name {names}. "
            "Put your files in pseudo/ and edit ATOMIC_SPECIES, or set your "
            "pseudopotential folder in QE Inputs."
        ]
    n = _electrons(structure, pseudos, s.charge)
    files = ", ".join(p.describe() for p in pseudos.values())
    return [f"Pseudopotentials: {files}."] + ([f"{n:g} valence electrons."] if n else [])


def run_script(run: QeRun) -> str:
    variables = {"pw.x": "PW", "dos.x": "DOS", "projwfc.x": "PROJWFC", "bands.x": "BANDS"}
    lines = ["#!/bin/bash",
             f"# {run.name}: {run.structure.formula}, Quantum ESPRESSO, written by LumaCryst.",
             "# Each program can be started your way, for example",
             '#   PW="mpirun -np 16 pw.x" ./run.sh',
             "# or call this script from your job script.",
             "set -e", 'cd "$(dirname "$0")"']  # fmt: skip
    for program in dict.fromkeys(p for p, _i, _o in run.steps):
        var = variables.get(program, program.split(".")[0].upper())
        lines.append(f'{var}="${{{var}:-{program}}}"')
    for program, inp, out in run.steps:
        var = variables.get(program, program.split(".")[0].upper())
        lines.append(f"${var} -in {inp} > {out}")
    return "\n".join(lines) + "\n"


def write_inputs(run: QeRun, folder: str | Path, overrides: dict[str, str] | None = None,
                 copy_pseudos: bool = True) -> Path:  # fmt: skip
    """The run folder: inputs, ``pseudo/`` with copies of the files, ``run.sh`` and a
    README. ``overrides``: input texts edited by the user, by file name."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in run.inputs.items():
        text = (overrides or {}).get(name, text)
        (folder / name).write_text(text, encoding="ascii", newline="\n")
    pseudo = folder / "pseudo"
    pseudo.mkdir(exist_ok=True)
    for p in tracked(run.pseudos.values()):
        if p is not None and copy_pseudos:
            shutil.copy2(p.path, pseudo / p.name)
    script = folder / "run.sh"
    script.write_text(run_script(run), encoding="ascii", newline="\n")
    script.chmod(0o755)
    readme = [f"{run.name}: {run.structure.formula}, {len(run.structure)} atoms",
              "Run in order (run.sh does): " + "; ".join(
                  f"{p} -in {i} > {o}" for p, i, o in run.steps), *run.notes]  # fmt: skip
    (folder / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return folder
