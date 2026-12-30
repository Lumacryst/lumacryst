"""VASP input files (I01, I02, I04): annotated INCAR templates by task, k-point meshes
from a spacing, POSCAR and POTCAR. Settings follow the VASP manual; defaults that come
from the Materials Project (U values, initial moments, POTCAR choices) are read from
pymatgen's input-set configuration, not copied.

Every INCAR line carries a short comment saying why it is there, so the file doubles
as a record of the choices made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from lumacryst.analysis.dimensionality import classify, vacuum_gaps
from lumacryst.analysis.magnetic_order import MAGNETIC, MagneticOrder, moments
from lumacryst.builders.spin_spiral import moment_vectors
from lumacryst.core.data import DataCollection, Structure
from lumacryst.io.potcar import (
    PotcarError,
    PotcarInfo,
    PotcarLibrary,
    default_symbol,
    element_order,
    write_potcar,
    write_spec,
)

TASKS = {
    "relax": "Relaxation: atoms and cell",
    "relax_ions": "Relaxation: atoms only (fixed cell)",
    "static": "Static (self-consistent) run",
    "bands": "Band structure (SCF + non-SCF on a k-path)",
    "dos": "Density of states (non-SCF, dense mesh)",
    "parchg": "Partial charge of chosen bands and k-points (needs a WAVECAR)",
}
FUNCTIONALS = {
    "PBE": "PBE (GGA)",
    "PBEsol": "PBEsol (GGA for solids)",
    "r2SCAN": "r²SCAN (meta-GGA)",
    "HSE06": "HSE06 (hybrid)",
}
VDW = {"none": "None", "D3": "DFT-D3 (zero damping)", "D3BJ": "DFT-D3(BJ)"}
VACUUM_GAP = 5.0  # Å: axes with more vacuum than this get one k-point


@dataclass(frozen=True)
class VaspSettings:
    task: str = "relax"
    functional: str = "PBE"
    spin: str = "auto"  # "auto", "on", "off"
    hubbard_u: str = "auto"  # "auto" (Materials Project rule) or "off"
    vdw: str = "none"
    dipole: str = "auto"  # "auto" (on for slabs), "on", "off"
    kspacing: float = 0.25  # Å⁻¹ including 2π (VASP's KSPACING definition)
    dos_kspacing_factor: float = 0.5  # denser mesh for DOS runs
    encut: float | None = None  # None: 1.3 × the largest ENMAX (520 eV without POTCARs)
    preset: str = "materials_project"
    potcars: dict[str, str] = field(default_factory=dict)  # element -> symbol overrides
    potcar_set: str | None = None  # library set; None: newest PBE set
    line_divisions: int = 40
    #: Which states a partial-charge run writes out (F12); see analysis.wavefunction.
    partial_charge: object | None = None
    hybrid_divisions: int = 12  # path points per segment for hybrids (each one costs)
    magnetic_order: MagneticOrder | None = None  # None: ferromagnetic (or the file's moments)
    #: Charge of the cell in units of |e| (B11): +1 is one electron removed. Written
    #: as NELECT, which needs the POTCARs' valence counts.
    charge: float = 0.0
    #: Real-space projection: None chooses by size (Auto above 20 atoms); False keeps
    #: every structure in reciprocal space, as a training set needs (R01): the same
    #: setting in every structure, and forces without real-space projection noise.
    lreal: bool | None = None
    #: A fixed k-point mesh in place of the one from ``kspacing`` (R01: the strained
    #: copies of one supercell keep its mesh, so a mesh jump does not step the energies).
    kmesh: tuple[int, int, int] | None = None
    #: Parallelisation (speed only, the results are the same): NCORE, cores sharing each
    #: band; KPAR, groups of k-points worked on at once. None leaves VASP's default.
    ncore: int | None = None
    kpar: int | None = None
    #: Electronic convergence (eV); None takes the task's own. Phonon forces need 1e-8.
    ediff: float | None = None

    def symbol(self, element: str) -> str:
        return self.potcars.get(element) or default_symbol(element, self.preset)


@dataclass
class InputFiles:
    """What :func:`prepare` produces for one calculation folder."""

    name: str
    structure: Structure
    incar: str
    kpoints: str
    potcar_symbols: list[str]
    potcars: list[PotcarInfo]
    notes: list[str]


# --------------------------------------------------------------------------- k-points
def kpoint_mesh(structure: Structure, kspacing: float) -> tuple[int, int, int]:
    """N_i = max(1, ceil(|b_i| / kspacing)), |b_i| with 2π (VASP's KSPACING rule); one
    k-point along vacuum directions; Γ only for molecules and clusters."""
    kind, _dims = classify(structure)
    if kind in ("molecule", "cluster") or not structure.has_cell:
        return (1, 1, 1)
    rec = 2 * np.pi * np.linalg.inv(structure.cell).T
    n = [max(1, math.ceil(float(np.linalg.norm(b)) / kspacing - 1e-9)) for b in rec]
    gaps = vacuum_gaps(structure)
    return tuple(1 if gaps[i] >= VACUUM_GAP else n[i] for i in range(3))


def kpoints_text(mesh, kspacing: float, note: str = "") -> str:
    comment = f"Gamma-centred mesh, spacing {kspacing:g} 1/A (incl. 2pi){note} - LumaCryst"
    return f"{comment}\n0\nGamma\n{mesh[0]} {mesh[1]} {mesh[2]}\n0 0 0\n"


# --------------------------------------------------------------------------- INCAR
class Incar:
    """Ordered INCAR entries with comments."""

    def __init__(self):
        self.entries: list[tuple[str, str, str]] = []

    def set(self, tag: str, value, comment: str = "") -> None:
        text = _fmt(value)
        for i, (t, _v, c) in enumerate(self.entries):
            if t == tag:
                self.entries[i] = (tag, text, comment or c)
                return
        self.entries.append((tag, text, comment))

    def section(self, title: str) -> None:
        self.entries.append(("#", title, ""))

    def get(self, tag: str) -> str | None:
        return next((v for t, v, _c in self.entries if t == tag), None)

    def text(self) -> str:
        """The INCAR, ASCII only (older VASP builds reject other bytes)."""
        out = self._text()
        for a, b in (("Å", "A"), ("μ", "mu"), ("²", "^2"), ("–", "-"), ("Γ", "G"), ("Ö", "oe")):
            out = out.replace(a, b)
        return out.encode("ascii", "replace").decode("ascii")

    def _text(self) -> str:
        width = max((len(t) + len(v) + 3 for t, v, _ in self.entries if t != "#"), default=20)
        lines = []
        for tag, value, comment in self.entries:
            if tag == "#":
                lines.append(("\n" if lines else "") + f"# {value}")
                continue
            line = f"{tag} = {value}"
            if comment:
                line = f"{line:<{width}}  ! {comment}"
            lines.append(line)
        return "\n".join(lines) + "\n"


def _fmt(value) -> str:
    if isinstance(value, bool):
        return ".TRUE." if value else ".FALSE."
    if isinstance(value, float):
        return f"{value:g}" if abs(value) >= 1e-3 or value == 0 else f"{value:.0E}"
    return str(value)


def compress(values: list[float]) -> str:
    """VASP's run-length form: 4*5.0 8*0.6."""
    out, run = [], []
    for v in values:
        if run and abs(v - run[0]) < 1e-9:
            run.append(v)
            continue
        if run:
            out.append(f"{len(run)}*{run[0]:g}" if len(run) > 1 else f"{run[0]:g}")
        run = [v]
    if run:
        out.append(f"{len(run)}*{run[0]:g}" if len(run) > 1 else f"{run[0]:g}")
    return " ".join(out)


def _mp_incar() -> dict:
    from pymatgen.io.vasp.sets import MPRelaxSet

    return MPRelaxSet.CONFIG["INCAR"]


#: Elements whose moments are 4f or 5f electrons, for which spin-orbit coupling matters.
_F = "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Th Pa U Np Pu Am Cm"
F_ELEMENTS = frozenset(_F.split())


def spin_polarised(structure: Structure, s: VaspSettings) -> bool:
    if s.spin in ("on", "off"):
        return s.spin == "on"
    if s.magnetic_order is not None or moments(structure) is not None:
        return True
    return any(el in MAGNETIC for el in structure.symbols)


def order_magnitudes(structure: Structure) -> dict[str, float]:
    """Materials Project initial moment per element, for the moments of an order."""
    elements = element_order(structure.symbols)
    return dict(zip(elements, initial_moments(elements), strict=True))


def magnetic_cell(structure: Structure, s: VaspSettings) -> Structure:
    """The structure the inputs are written for: the magnetic cell of the chosen order."""
    if s.magnetic_order is None:
        return structure
    return s.magnetic_order.apply(structure, order_magnitudes(structure))


def initial_moments(symbols: list[str]) -> list[float]:
    """Materials Project's initial moments (pymatgen), 0.6 μB otherwise."""
    defaults = _mp_incar()["MAGMOM"]
    return [float(defaults.get(el, 0.6)) for el in symbols]


def hubbard_values(elements: list[str], s: VaspSettings) -> dict[str, float] | None:
    """Materials Project rule: U on the d metals they list when the most
    electronegative element is O or F (values from pymatgen's MPRelaxSet)."""
    if s.hubbard_u == "off":
        return None
    from pymatgen.core import Element

    anion = max(elements, key=lambda e: Element(e).X if Element(e).X == Element(e).X else 0)
    table = _mp_incar()["LDAUU"].get(anion)
    if not table or not any(el in table for el in elements):
        return None
    return {el: float(table.get(el, 0.0)) for el in elements}


def build_incar(structure: Structure, s: VaspSettings, potcars: list[PotcarInfo],
                stage: str | None = None) -> tuple[Incar, list[str]]:  # fmt: skip
    """INCAR for ``s.task`` (``stage`` picks "scf" or "bands" of a band-structure run)."""
    task = stage or s.task
    notes: list[str] = []
    symbols = structure.symbols
    elements = element_order(symbols)
    kind, _dims = classify(structure)
    slab = kind in ("slab", "wire")
    natoms = len(structure)

    inc = Incar()
    inc.section(f"{TASKS.get(s.task, task)} - {structure.formula} - written by LumaCryst")
    inc.set("SYSTEM", structure.formula)

    inc.section("Electronic minimisation")
    enmax = [p.enmax for p in potcars if p.enmax]
    if s.encut:
        inc.set("ENCUT", float(s.encut), "plane-wave cutoff (eV), chosen by the user")
    elif enmax:
        encut = math.ceil(1.3 * max(enmax) / 10) * 10
        inc.set("ENCUT", float(encut), f"1.3 x largest ENMAX ({max(enmax):g} eV), "
                                       "safe for stresses")  # fmt: skip
    else:
        inc.set("ENCUT", 520.0, "no POTCARs read: Materials Project default; check ENMAX")
        notes.append(
            "ENCUT is 520 eV because no POTCAR library is set; check the ENMAX "
            "of your POTCARs (1.3 x the largest is safe for cell relaxations)."
        )
    inc.set("PREC", "Accurate", "accurate forces and stresses")
    static_like = task in ("static", "scf", "bands", "dos", "parchg")
    inc.set("EDIFF", s.ediff or (1e-6 if static_like else 1e-5), "electronic convergence (eV)")
    inc.set("NELM", 120, "maximum electronic steps")
    inc.set("ALGO", "Normal" if s.functional != "HSE06" else "Damped",
            "Davidson" if s.functional != "HSE06" else "damped, robust for hybrids")  # fmt: skip
    big = natoms > 20 if s.lreal is None else bool(s.lreal)
    why = "small cell" if s.lreal is None else "the same in every structure"
    inc.set("LREAL", "Auto" if big else False,
            "real-space projection" if big else f"reciprocal space ({why})")  # fmt: skip
    inc.set("LASPH", True, "non-spherical PAW terms (d/f elements, meta-GGA)")
    if s.ncore:
        inc.set("NCORE", int(s.ncore), "cores sharing each band (speed only)")
    if s.kpar and s.kpar > 1:
        inc.set("KPAR", int(s.kpar), "k-point groups (speed only; more memory)")

    inc.section("Exchange-correlation")
    if s.functional == "PBE":
        inc.set("GGA", "PE", "PBE")
    elif s.functional == "PBEsol":
        inc.set("GGA", "PS", "PBEsol")
    elif s.functional == "r2SCAN":
        inc.set("METAGGA", "R2SCAN", "needs PBE.52/54/64 POTCARs (kinetic-energy density)")
        inc.set("ALGO", "All", "conjugate gradient, stable for meta-GGA")
    elif s.functional == "HSE06":
        inc.set("LHFCALC", True, "hybrid functional")
        inc.set("HFSCREEN", 0.2, "HSE06 screening (1/A)")
        inc.set("PRECFOCK", "Normal", "FFT grid for exact exchange")
        inc.set("TIME", 0.4, "damping step for ALGO = Damped")
    if s.vdw != "none":
        inc.set("IVDW", 11 if s.vdw == "D3" else 12, VDW[s.vdw])

    inc.section("Smearing")
    if task == "dos":
        inc.set("ISMEAR", -5, "tetrahedron method with Bloechl corrections (DOS)")
    else:
        inc.set("ISMEAR", 0, "Gaussian: safe for metals and insulators")
        inc.set("SIGMA", 0.05, "smearing width (eV)")

    if abs(s.charge) > 1e-9:
        inc.section("Charged cell")
        known = [p for p in potcars
                 if p.path is not None and p.titel != "missing" and p.zval is not None]  # fmt: skip
        if len(known) == len(potcars) and potcars:
            counts = {el: symbols.count(el) for el in elements}
            neutral = sum(p.zval * counts[el] for p, el in zip(potcars, elements, strict=True))
            inc.set("NELECT", round(neutral - s.charge, 6),
                    f"charge {s.charge:+g}: {neutral:g} valence electrons if neutral")  # fmt: skip
        else:
            inc.set("# NELECT", f"N_neutral - ({s.charge:+g})",
                    "set this: N_neutral is the sum of the POTCAR ZVALs")  # fmt: skip
            notes.append(f"Charge {s.charge:+g}: NELECT could not be worked out without the "
                         "POTCARs. Set your POTCAR folder, or put NELECT = (sum of ZVAL × "
                         f"atoms) − ({s.charge:+g}) in the INCAR yourself.")  # fmt: skip
        notes.append(f"Charged cell ({s.charge:+g} e): VASP adds a uniform compensating "
                     "background. The total energy needs a finite-size correction before it "
                     "is used in a formation energy (Electronic → Defect Energies), and a "
                     "charged slab or molecule needs more care than that.")  # fmt: skip

    vectors = moment_vectors(structure)
    if s.spin != "off" and vectors is not None and not vectors[1]:
        # three numbers per atom (a spin spiral, L05): a non-collinear run
        inc.section("Magnetism")
        inc.set("LNONCOLLINEAR", True, "non-collinear moments: run vasp_ncl")
        inc.set("MAGMOM", " ".join(f"{x:.4g}" for x in np.round(vectors[0], 4).ravel() + 0.0),
                "initial moments (muB): x y z of each atom")  # fmt: skip
        inc.set("SAXIS", "0 0 1", "spin axes = Cartesian axes, so MAGMOM is in x y z")
        if any(el in F_ELEMENTS for el in symbols):
            inc.set("# LSORBIT", True, "spin-orbit coupling: add it for 4f/5f anisotropy")
            notes.append("4f or 5f elements: without spin-orbit coupling the energy does not "
                         "depend on the direction of the spiral's plane, only on the angles "
                         "between moments. Uncomment LSORBIT for anisotropy (it costs about "
                         "twice as much again).")  # fmt: skip
        notes.append("Non-collinear moments from the structure (a spin spiral): MAGMOM has "
                     "three numbers per atom, and the run needs vasp_ncl.")  # fmt: skip
    elif spin_polarised(structure, s):
        inc.section("Magnetism")
        inc.set("ISPIN", 2, "spin polarised")
        given = moments(structure)
        if given is not None and s.magnetic_order is not None:
            inc.set("MAGMOM", compress(list(given)),
                    f"initial moments (muB): {s.magnetic_order.name} order")  # fmt: skip
        elif given is not None:
            inc.set("MAGMOM", compress(list(given)), "initial moments (muB) from the structure")
            notes.append("MAGMOM is taken from the initial moments stored in the structure.")
        else:
            inc.set("MAGMOM", compress(initial_moments(symbols)),
                    "initial moments (muB), Materials Project defaults")  # fmt: skip
            notes.append("Initial magnetic moments are ferromagnetic; choose an "
                         "antiferromagnetic order to compare (Magnetic order).")  # fmt: skip
    else:
        inc.set("ISPIN", 1, "not spin polarised")

    u = hubbard_values(elements, s)
    if u:
        inc.section("DFT+U (Dudarev)")
        inc.set("LDAU", True, "Materials Project U values (via pymatgen)")
        inc.set("LDAUTYPE", 2, "Dudarev: only U - J matters")
        inc.set("LDAUL", " ".join("2" if u[e] > 0 else "-1" for e in elements),
                "d states; -1 = no U")  # fmt: skip
        inc.set("LDAUU", " ".join(f"{u[e]:g}" for e in elements), "U (eV), POSCAR order")
        inc.set("LDAUJ", " ".join("0" for _ in elements))
        inc.set("LMAXMIX", 4, "d electrons: mix up to l = 2 (6 for f)")

    inc.section("Task")
    if task in ("relax", "relax_ions"):
        cell_fixed = task == "relax_ions" or slab or kind in ("molecule", "cluster")
        inc.set("IBRION", 2, "conjugate-gradient relaxation")
        inc.set("ISIF", 2 if cell_fixed else 3,
                "atoms only" if cell_fixed else "atoms, cell shape and volume")  # fmt: skip
        if slab and task == "relax":
            notes.append("A slab keeps its cell (ISIF = 2): relaxing the vacuum makes no sense.")
        inc.set("NSW", 200, "maximum ionic steps")
        inc.set("EDIFFG", -0.02, "stop when forces are below 0.02 eV/A")
        inc.set("LCHARG", False)
        inc.set("LWAVE", False)
    else:
        # A single-point run. IBRION is left out: -1 is what VASP takes when NSW = 0,
        # and a relaxation tag in a static INCAR reads as if something were relaxed.
        inc.set("NSW", 0, "no ionic steps: a single static run")
        hybrid = s.functional == "HSE06"
        if task in ("bands", "dos") and hybrid:
            # ICHARG = 11 is not available for hybrids: this run is self-consistent, and
            # zero-weight k-points (bands) do not change the density.
            inc.set("ISTART", 1, "start from the WAVECAR of 1-scf (copy it here)")
            inc.set("LCHARG", False)
            inc.set("LWAVE", False)
        elif task in ("bands", "dos"):
            inc.set("ICHARG", 11, "non-SCF: read CHGCAR of the SCF run, keep it fixed")
            inc.set("LCHARG", False)
            inc.set("LWAVE", False)
        else:
            inc.set("LCHARG", True, "keep CHGCAR for band/DOS runs and plots")
            inc.set("LWAVE", hybrid, "WAVECAR: starting point of hybrid band/DOS runs"
                    if hybrid else "")  # fmt: skip
        inc.set("LORBIT", 11, "site- and orbital-projected DOS and bands (PROCAR)")
        if task == "dos":
            inc.set("NEDOS", 3001, "fine DOS energy grid")

    if task == "parchg":
        request = s.partial_charge
        if request is None:
            from lumacryst.analysis.wavefunction import PartialChargeRequest

            request = PartialChargeRequest()
            notes.append("No states were chosen: every occupied state is written out.")
        inc.section("Partial charge (F12)")
        for tag, value, comment in request.incar_lines():
            inc.set(tag, value, comment)
        notes.append("Run this in the folder of the finished run, with its WAVECAR "
                     "(and CHGCAR) in place: VASP reads them and writes PARCHG files.")  # fmt: skip

    dipole = s.dipole == "on" or (s.dipole == "auto" and kind == "slab")
    if dipole and kind == "slab":
        axis = int(np.argmax(vacuum_gaps(structure)))
        centre = np.full(3, 0.5)
        centre[axis] = slab_centre(structure, axis)
        inc.section("Dipole correction (slab)")
        inc.set("LDIPOL", True, "dipole correction for the slab")
        inc.set("IDIPOL", axis + 1, "along the vacuum direction")
        inc.set("DIPOL", " ".join(f"{c:.4f}" for c in centre), "centre of the slab (fractional)")
    return inc, notes


def slab_centre(structure: Structure, axis: int) -> float:
    """Fractional centre of a slab along ``axis``: opposite the middle of the largest
    gap between atoms, so slabs that wrap across the cell boundary are handled."""
    z = np.sort(structure.to_ase().get_scaled_positions(wrap=True)[:, axis])
    gaps = np.diff(np.concatenate([z, [z[0] + 1.0]]))
    i = int(np.argmax(gaps))
    vacuum_middle = z[i] + gaps[i] / 2
    return float((vacuum_middle + 0.5) % 1.0)


def grouped(structure: Structure) -> Structure:
    """Atoms grouped by element (first-appearance order), as POSCAR and POTCAR need.
    MAGMOM, LDAU lists and POTCARs are built from this order."""
    from lumacryst.io.writers import _grouped_by_element

    return Structure.from_ase(_grouped_by_element(structure.to_ase()))


# --------------------------------------------------------------------------- whole folders
def _potcar_infos(elements: list[str], s: VaspSettings, library: PotcarLibrary | None):
    symbols = [s.symbol(el) for el in elements]
    if library is None:
        return symbols, [PotcarInfo(sym, None) for sym in symbols]
    infos = []
    for sym in symbols:
        try:
            infos.append(library.info(sym, s.potcar_set))
        except PotcarError:  # not in this set: fall back to POTCAR.spec, say so in the notes
            infos.append(PotcarInfo(sym, None, titel="missing"))
    return symbols, infos


def prepare(data: DataCollection | Structure, s: VaspSettings,
            library: PotcarLibrary | None = None) -> list[InputFiles]:  # fmt: skip
    """The calculation folders for the settings: one, or "scf" + "bands" for a band
    structure (both on the standard primitive cell its k-path is defined for)."""
    structure = data.structure if isinstance(data, DataCollection) else data
    if structure is None or len(structure) == 0:
        raise ValueError("there is no structure")
    if s.task not in TASKS:
        raise ValueError(f"unknown task {s.task!r}")
    if s.magnetic_order is not None and s.spin == "off":
        raise ValueError("a magnetic order needs spin polarisation (spin is off)")
    structure = magnetic_cell(structure, s)
    if s.task == "bands":
        return _band_workflow(structure, s, library)
    structure = grouped(structure)
    elements = element_order(structure.symbols)
    symbols, infos = _potcar_infos(elements, s, library)
    incar, notes = build_incar(structure, s, infos)
    spacing = s.kspacing * (s.dos_kspacing_factor if s.task == "dos" else 1.0)
    fixed = s.kmesh is not None and s.task != "dos"
    mesh = tuple(int(n) for n in s.kmesh) if fixed else kpoint_mesh(structure, spacing)
    if s.task == "dos" and s.functional == "HSE06":
        notes.append("Hybrid DOS: self-consistent on the dense mesh (ICHARG = 11 is not "
                     "available for hybrids); copy the WAVECAR of a static run here.")  # fmt: skip
    elif s.task == "dos":
        notes.append("Copy CHGCAR from the static (SCF) run into this folder before running.")
    notes = _order_notes(s) + notes + _potcar_notes(infos, structure)
    note = "; fixed, the unstrained supercell's mesh" if fixed else ""
    return [InputFiles(s.task, structure, incar.text(), kpoints_text(mesh, spacing, note),
                       symbols, infos, notes)]  # fmt: skip


def _order_notes(s: VaspSettings) -> list[str]:
    o = s.magnetic_order
    if o is None:
        return []
    return [f"Magnetic order {o.name}: {o.description}. Moments start from the Materials "
            "Project magnitudes. Compare total energies per formula unit with the "
            "ferromagnetic run and the other orders, at the same ENCUT and k-point "
            "spacing; check the final moments in OUTCAR (the order can relax)."]  # fmt: skip


def _band_workflow(structure: Structure, s: VaspSettings, library) -> list[InputFiles]:
    from lumacryst.analysis.kpath import standard_kpath, write_kpoints

    kind, _ = classify(structure)
    if kind != "bulk":
        raise ValueError("band paths are generated for bulk crystals (slab paths are planned)")
    kpath = standard_kpath(structure, "setyawan_curtarolo")
    prim = grouped(kpath.structure)
    notes = [*_order_notes(s),
             f"k-path {kpath.text} (Setyawan-Curtarolo), on the standard primitive cell "
             f"({len(prim)} atoms)" + (" of the magnetic structure." if moments(prim) is not None
                                       else ".")]  # fmt: skip
    if not kpath.matches_cell(structure.cell):
        notes.append("The structure was converted to the standard primitive cell, which the "
                     "path is defined for; both runs use it.")  # fmt: skip
    elements = element_order(prim.symbols)
    symbols, infos = _potcar_infos(elements, s, library)
    scf_incar, scf_notes = build_incar(prim, replace(s, task="static"), infos)
    band_incar, band_notes = build_incar(prim, s, infos, stage="bands")
    mesh = kpoint_mesh(prim, s.kspacing)
    import tempfile

    hybrid = s.functional == "HSE06"
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "KPOINTS"
        if hybrid:
            from lumacryst.analysis.kpath import (
                irreducible_kpoints,
                path_points,
                write_hybrid_kpoints,
            )

            start = moments(prim)
            if start is None and spin_polarised(prim, s):
                start = initial_moments(prim.symbols)
            frac, weights = irreducible_kpoints(prim, mesh, start)
            points = path_points(kpath, s.hybrid_divisions)
            grid = f"{mesh[0]}x{mesh[1]}x{mesh[2]}"
            comment = (f"{len(frac)} weighted k-points ({grid} mesh) + {len(points)} "
                       "zero-weight path points - LumaCryst")  # fmt: skip
            write_hybrid_kpoints(p, frac, weights, points, comment)
            band_notes = [
                f"Hybrid band structure (zero-weight scheme): {len(frac)} irreducible k-points of "
                f"the {mesh[0]}x{mesh[1]}x{mesh[2]} mesh with their weights, then the path with "
                "weight 0. The run is self-consistent; copy 1-scf/WAVECAR here to start from "
                "it. For identical weights you may paste 1-scf/IBZKPT over the weighted part.",
                *band_notes,
            ]  # fmt: skip
        else:
            write_kpoints(kpath, p, s.line_divisions)
        line_kpoints = p.read_text()
    pot_notes = _potcar_notes(infos, prim)
    return [
        InputFiles("1-scf", prim, scf_incar.text(), kpoints_text(mesh, s.kspacing), symbols,
                   infos, notes + scf_notes + pot_notes),
        InputFiles("2-bands", prim, band_incar.text(), line_kpoints, symbols, infos,
                   band_notes if hybrid else
                   ["Copy CHGCAR from 1-scf into this folder before running.", *band_notes]),
    ]  # fmt: skip


def _potcar_notes(infos: list[PotcarInfo], structure: Structure) -> list[str]:
    missing = [p.symbol for p in infos if p.titel == "missing"]
    if missing:
        return [f"{', '.join(missing)} not found in the POTCAR folder: POTCAR.spec written "
                "instead. Pick another variant or set."]  # fmt: skip
    if any(p.path is None for p in infos):
        return [
            "No POTCAR written: POTCAR.spec lists the symbols in POSCAR order. Set "
            "your POTCAR folder in the VASP Inputs dialog to assemble it here."
        ]
    counts = {el: structure.symbols.count(el) for el in element_order(structure.symbols)}
    nelect = sum(p.zval * counts[el] for p, el in zip(infos, counts, strict=True))
    return [f"NELECT = {nelect:g} (from the POTCAR ZVALs)."]


def write_inputs(files: list[InputFiles], folder: str | Path,
                 library: PotcarLibrary | None = None, potcar_set: str | None = None,
                 incar_override: str | None = None,
                 potcar_cache: dict | None = None) -> list[Path]:  # fmt: skip
    """Write each InputFiles into ``folder`` (or ``folder/<name>`` for several).
    ``incar_override`` replaces the INCAR of a single-folder run (edited in the GUI);
    ``potcar_cache`` (a dict kept between calls) reads each POTCAR combination from the
    library once."""
    from lumacryst.core.cancel import tracked
    from lumacryst.io.writers import write_structure

    folder = Path(folder)
    written = []
    potcar_cache = {} if potcar_cache is None else potcar_cache
    for f in tracked(files, lambda f: f.name):
        target = folder / f.name if len(files) > 1 else folder
        target.mkdir(parents=True, exist_ok=True)
        incar = incar_override if (incar_override and len(files) == 1) else f.incar
        (target / "INCAR").write_text(incar, encoding="utf-8")
        (target / "KPOINTS").write_text(f.kpoints, encoding="ascii")
        write_structure(DataCollection(structure=f.structure), target / "POSCAR", format="vasp")
        if library is not None and all(p.path is not None for p in f.potcars):
            write_potcar(f.potcar_symbols, library, potcar_set, target / "POTCAR",
                         cache=potcar_cache)  # fmt: skip
        else:
            write_spec(f.potcar_symbols, target / "POTCAR.spec")
        readme = [f"{f.name}: {f.structure.formula}, {len(f.structure)} atoms",
                  "POTCARs: " + ", ".join(
                      f"{p.symbol}" + (f" (ENMAX {p.enmax:g} eV, ZVAL {p.zval:g})"
                                       if p.enmax else "") for p in f.potcars),
                  *f.notes]  # fmt: skip
        (target / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
        written.append(target)
    return written
