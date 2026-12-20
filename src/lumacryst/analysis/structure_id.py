"""Which crystal structure is each atom in? (N01, N03, N04, N05, N06, N07)

These are the questions OVITO's structure-identification modifiers answer: in a
deformed or molten or irradiated sample, which atoms are still fcc, which have
become hcp (a stacking fault), which sit on a defect, which are simply
disordered.

The algorithms are **pyscal3's** (BSD-3, C++ backed, wheels for every Python and
platform we support), wrapped rather than rewritten, in keeping with the rule
that applies to ASE and pymatgen. Polyhedral template matching is the exception
and lives in :mod:`lumacryst.analysis.ptm`: pyscal3 does not have it.

Two things this wrapper exists to do, beyond calling the functions:

* **Keep the methods apart.** pyscal3 writes several different classifications
  into one array called ``pyscal_structure``: after common neighbour analysis a
  1 means fcc, and after diamond identification a 1 means cubic diamond. Running
  one then the other silently relabels the first. Every method here is read out
  into a property of its own name, immediately.
* **Leave the caller's atoms alone.** pyscal3 writes its results into the
  ``Atoms`` it is given, and it needs a neighbour list computed into the same
  object first. Both happen on a private copy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from lumacryst.analysis.ptm import KINDS as PTM_KINDS

log = logging.getLogger(__name__)

#: What a classifier could not name. Code 0 in every pyscal3 classification, and
#: we keep that, so "other" is falsy and the structured atoms are the truthy ones.
OTHER = "other"


class StructureIdError(Exception):
    """A method that cannot run, with the reason the user needs."""


@dataclass(frozen=True)
class Method:
    """One structure-identification method.

    ``labels`` is the code-to-name mapping for a classifier, in pyscal3's own
    order, and empty for a method that returns a number per atom instead.
    """

    id: str
    title: str
    summary: str
    feature: str  # the inventory row this is
    reference: str
    labels: tuple[str, ...] = ()
    unit: str = ""
    #: Neighbours pyscal3 must have been given before the method is called.
    #: None means the method finds its own (the adaptive ones do).
    neighbors: dict | None = None
    needs_reference: bool = False
    #: Label for the cutoff control, empty when the method has none to offer.
    cutoff_label: str = ""
    cutoff_suffix: str = " Å"
    cutoff_default: float = 0.0

    @property
    def classifies(self) -> bool:
        return bool(self.labels)


# ---------------------------------------------------------------------------
# The methods. Label orders are pyscal3's own, read off the dict it returns;
# a test checks each one against a crystal whose answer is known, so a change
# upstream shows up as a failure here rather than as mislabelled atoms.
# ---------------------------------------------------------------------------
_CNA_LABELS = (OTHER, "fcc", "hcp", "bcc", "ico")
#: The templates template matching looks for unless told otherwise.
PTM_DEFAULTS = ("fcc", "hcp", "bcc")
#: The templates the planar-fault method matches against.
FAULT_TEMPLATES = ("fcc", "hcp")

METHODS: dict[str, Method] = {
    "cna": Method(
        id="cna",
        title="Common neighbour analysis",
        summary=(
            "Names each atom fcc, hcp, bcc or icosahedral from the bonds among its "
            "neighbours. The cutoff is chosen per atom (adaptive CNA), so a strained "
            "or hot crystal is still identified."
        ),
        feature="N01",
        reference="Honeycutt & Andersen 1987; Stukowski 2012 (adaptive)",
        labels=_CNA_LABELS,
    ),
    "ackland_jones": Method(
        id="ackland_jones",
        title="Ackland–Jones",
        summary=(
            "Bond-angle classification. More tolerant of thermal noise than CNA on "
            "bcc metals, and the method that tells bcc from a distorted fcc best."
        ),
        feature="N04",
        reference="Ackland & Jones, Phys. Rev. B 73, 054104 (2006)",
        labels=_CNA_LABELS,
        neighbors={"method": "number", "nmax": 14},
    ),
    "diamond": Method(
        id="diamond",
        title="Diamond identification",
        summary=(
            "Cubic and hexagonal diamond, including the first and second neighbour "
            "shells, which CNA cannot name at all — it reports every diamond atom as "
            "'other', because a diamond atom has only four neighbours."
        ),
        feature="N04",
        reference="Maras et al., Comput. Phys. Commun. 205, 13 (2016)",
        labels=(
            OTHER,
            "cubic diamond",
            "cubic diamond 1NN",
            "cubic diamond 2NN",
            "hex diamond",
            "hex diamond 1NN",
            "hex diamond 2NN",
        ),
    ),
    "chill": Method(
        id="chill",
        title="CHILL+ (ice and hydrates)",
        summary=(
            "For water: names each molecule hexagonal ice, cubic ice, interfacial ice, "
            "clathrate hydrate or liquid, from how the order around it lines up with "
            "that of its four neighbours. It looks at the oxygen atoms only (at every "
            "atom when there is no oxygen, as in a coarse-grained water model)."
        ),
        feature="N04",
        reference="Nguyen & Molinero, J. Phys. Chem. B 119, 9369 (2015)",
        labels=(
            "other",
            "hexagonal ice",
            "cubic ice",
            "interfacial ice",
            "clathrate hydrate",
            "interfacial clathrate",
        ),
        cutoff_label="O–O cutoff",
        cutoff_default=3.5,
    ),
    "centrosymmetry": Method(
        id="centrosymmetry",
        title="Centrosymmetry parameter",
        summary=(
            "How far an atom's surroundings depart from having a centre of symmetry. "
            "Near zero inside a perfect centrosymmetric crystal, large at a surface, "
            "a dislocation or a stacking fault — so it separates defects from bulk "
            "without naming a structure."
        ),
        feature="N03",
        reference="Kelchner, Plimpton & Hamilton, Phys. Rev. B 58, 11085 (1998)",
        unit="Å²",
        neighbors={"method": "number", "nmax": 12},
    ),
    "q6": Method(
        id="q6",
        title="Steinhardt q6",
        summary=(
            "The sixth-order bond-orientational order parameter: 0.575 in fcc, 0.485 "
            "in bcc, 0.663 in an icosahedron, and near zero in a liquid. The usual way "
            "to tell solid from liquid atom by atom."
        ),
        feature="N05",
        reference="Steinhardt, Nelson & Ronchetti, Phys. Rev. B 28, 784 (1983)",
        neighbors={"method": "cutoff", "cutoff": 0},  # 0 = pyscal3's adaptive cutoff
        cutoff_label="Neighbour cutoff",
    ),
    "voronoi_volume": Method(
        id="voronoi_volume",
        title="Voronoi volume",
        summary=(
            "The volume of each atom's Voronoi cell, and the number of faces it has "
            "(its Voronoi coordination). Free volume per atom, which is how porosity "
            "and local density are read off a glass."
        ),
        feature="N06",
        reference="Voronoi tessellation via pyscal3",
        unit="Å³",
        neighbors={"method": "voronoi"},
    ),
    "ptm": Method(
        id="ptm",
        title="Polyhedral template matching",
        summary=(
            "Matches the shape of each neighbour polyhedron against templates of "
            "the known structures, so it keeps working where CNA has given up: in "
            "copper displaced by 0.25 Å it identifies 70 % against CNA's 15 %. The "
            "RMSD cutoff decides how far from a template an atom may be and still "
            "be named: lower is stricter."
        ),
        feature="N02",
        reference="Larsen, Schmidt & Schiøtz, Modelling Simul. Mater. Sci. Eng. 24, 055007 (2016)",
        labels=(OTHER, *PTM_KINDS),
        cutoff_label="RMSD cutoff",
        cutoff_suffix="",
        cutoff_default=0.1,
    ),
    "fcc_faults": Method(
        id="fcc_faults",
        title="fcc planar faults",
        summary=(
            "Template matching, then each hcp-like atom of an fcc crystal named by the "
            "planar fault it belongs to, from how many adjacent {111} layers are hcp-like: "
            "one is a coherent twin boundary, two an intrinsic stacking fault, two with "
            "an fcc layer between an extrinsic one, three or more a multi-layer fault. "
            "Gives the area of each. Isolated hcp atoms (dislocation cores) are kept apart."
        ),
        feature="N02",
        reference="Stacking-fault crystallography; after OVITO's Identify fcc planar faults",
        labels=(
            OTHER,
            "fcc",
            "hcp",
            "intrinsic stacking fault",
            "extrinsic stacking fault",
            "twin boundary",
            "multi-layer fault",
        ),
        cutoff_label="RMSD cutoff",
        cutoff_suffix="",
        cutoff_default=0.1,
    ),
    "wigner_seitz": Method(
        id="wigner_seitz",
        title="Wigner–Seitz defects",
        summary=(
            "Counts how many atoms sit in each site of a perfect reference lattice: "
            "0 is a vacancy, 2 or more an interstitial. The standard way to count "
            "point defects after irradiation or a cascade."
        ),
        feature="N07",
        reference="Wigner–Seitz cell occupancy; Stukowski 2010",
        unit="atoms per site",
        needs_reference=True,
    ),
}


@dataclass
class StructureReport:
    """What a method found, per atom and in total."""

    method: Method
    #: Per-atom integer codes into ``method.labels``, for a classifier.
    codes: np.ndarray | None = None
    #: Per-atom numbers, for a method that measures rather than classifies.
    values: np.ndarray | None = None
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: Other per-atom results of the same run, by name (PTM's RMSD).
    extras: dict[str, np.ndarray] = field(default_factory=dict)

    MAX_LISTED: ClassVar[int] = 8

    @property
    def n_atoms(self) -> int:
        array = self.codes if self.codes is not None else self.values
        return 0 if array is None else len(array)

    def names(self) -> np.ndarray:
        """The per-atom label as text, for a table or an export."""
        if self.codes is None:
            raise StructureIdError(f"{self.method.title} measures a value, it does not classify")
        labels = np.asarray(self.method.labels, dtype=object)
        safe = np.clip(self.codes, 0, len(labels) - 1)
        return labels[safe]

    def fractions(self) -> dict[str, float]:
        total = self.n_atoms
        if not total:
            return {}
        return {name: count / total for name, count in self.counts.items()}

    def text(self) -> str:
        lines = [f"{self.method.title} over {self.n_atoms} atoms"]
        if self.method.classifies:
            found = {k: v for k, v in self.counts.items() if v}
            if not found:
                lines.append("  nothing identified")
            for name, count in sorted(found.items(), key=lambda kv: -kv[1])[: self.MAX_LISTED]:
                lines.append(f"  {name:<22} {count:>8}  {100 * count / self.n_atoms:5.1f} %")
            if len(found) > self.MAX_LISTED:
                lines.append(f"  … and {len(found) - self.MAX_LISTED} more")
        elif self.values is not None and self.n_atoms:
            v = np.asarray(self.values, dtype=float)
            unit = f" {self.method.unit}" if self.method.unit else ""
            lines.append(f"  mean    {v.mean():.4g}{unit}")
            lines.append(f"  range   {v.min():.4g} to {v.max():.4g}{unit}")
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Running one
# ---------------------------------------------------------------------------
def available() -> bool:
    """Whether pyscal3 can be imported, so the tools can be greyed out honestly."""
    try:
        import pyscal3  # noqa: F401
    except ImportError:
        return False
    return True


def _pyscal():
    try:
        import pyscal3
    except ImportError as e:  # pragma: no cover - a core dependency in practice
        raise StructureIdError(
            "Structure identification needs pyscal3, which should have come with "
            "LumaCryst. Install it with: pip install pyscal3"
        ) from e
    return pyscal3


def identify(
    atoms,
    method: str = "cna",
    *,
    reference=None,
    cutoff: float | None = None,
    kinds: tuple[str, ...] | None = None,
    progress=None,
    cancelled=None,
) -> StructureReport:
    """Run one identification method and report it per atom and in total.

    ``atoms`` is never modified: pyscal3 writes its neighbour list and its results
    into the object it is handed, so everything happens on a copy.
    """
    if method not in METHODS:
        close = ", ".join(sorted(METHODS))
        raise StructureIdError(f"no such method {method!r}; there is {close}")
    spec = METHODS[method]
    if not len(atoms):
        raise StructureIdError("there are no atoms to identify")
    if spec.needs_reference and reference is None:
        raise StructureIdError(
            f"{spec.title} compares against a perfect lattice, so it needs a "
            "reference structure — usually the same cell before it was damaged."
        )

    if method == "chill":
        from lumacryst.analysis import chill

        element = "O" if "O" in atoms.get_chemical_symbols() else None
        try:
            codes = chill.chill_plus(atoms, element, float(cutoff) if cutoff else chill.CUTOFF)
        except chill.ChillError as e:
            raise StructureIdError(str(e)) from e
        notes = ["the oxygen atoms were classified; the others are 'other'"] if element else []
        return StructureReport(spec, codes=codes, counts=_tally(codes, spec), notes=notes)

    pyscal3 = None if method == "ptm" else _pyscal()
    work = atoms.copy()
    notes: list[str] = []

    if spec.neighbors:
        options = dict(spec.neighbors)
        if cutoff is not None and "cutoff" in options:
            options["cutoff"] = float(cutoff)
        try:
            pyscal3.find_neighbors(work, **options)
        except Exception as e:
            raise StructureIdError(
                f"{spec.title} could not find neighbours for this structure: {e}"
            ) from e

    try:
        if method == "fcc_faults":
            from lumacryst.analysis import planar_faults
            from lumacryst.analysis import ptm as ptm_module

            result = ptm_module.classify(
                work,
                rmsd_max=cutoff if cutoff else ptm_module.RMSD_MAX,
                orientations=False,
                kinds=FAULT_TEMPLATES,
                progress=progress,
                cancelled=cancelled,
            )
            names = np.asarray(result.labels, dtype=object)[result.codes]
            faults = planar_faults.classify(work, names)
            assert tuple(spec.labels) == planar_faults.LABELS
            notes = [*result.notes, *faults.notes]
            for kind, area in faults.areas.items():
                if area:
                    notes.append(f"{kind}: {area:,.1f} Å² ({area / 100:,.2f} nm²)")
            return StructureReport(
                spec, codes=faults.codes, counts=faults.counts, notes=notes,
                extras={"rmsd": result.rmsd, "areas": faults.areas},
            )  # fmt: skip

        if method == "ptm":
            from lumacryst.analysis import ptm as ptm_module

            result = ptm_module.classify(
                work,
                rmsd_max=cutoff if cutoff else ptm_module.RMSD_MAX,
                orientations=False,
                kinds=kinds,
                progress=progress,
                cancelled=cancelled,
            )
            # A code means the same structure whichever templates were asked for
            # (fcc is 1, hcp 2, bcc 3, ... as the method lists them), so a colour
            # or a selection by code survives a change of templates.
            to_method = np.array([spec.labels.index(name) for name in result.labels])
            codes = to_method[result.codes]
            counts = {name: int((codes == k).sum()) for k, name in enumerate(spec.labels)}
            return StructureReport(
                spec,
                codes=codes,
                counts=counts,
                notes=[*result.notes, *_ptm_notes(result)],
                extras={"rmsd": result.rmsd},
            )

        if method == "cna":
            counts = pyscal3.common_neighbor_analysis(work)
            codes = np.asarray(work.arrays["pyscal_structure"], dtype=int)
            return StructureReport(spec, codes=codes, counts=_counted(counts), notes=notes)

        if method == "ackland_jones":
            pyscal3.identify_ackland_jones(work)
            codes = np.asarray(work.arrays["pyscal_ackland_label"], dtype=int)
            return StructureReport(spec, codes=codes, counts=_tally(codes, spec), notes=notes)

        if method == "diamond":
            counts = pyscal3.diamond_structure(work)
            codes = np.asarray(work.arrays["pyscal_structure"], dtype=int)
            return StructureReport(spec, codes=codes, counts=_counted(counts), notes=notes)

        if method == "centrosymmetry":
            values = np.asarray(pyscal3.centrosymmetry(work), dtype=float)
            return StructureReport(spec, values=values, notes=notes)

        if method == "q6":
            pyscal3.steinhardt_parameter(work, 6)
            values = np.asarray(work.arrays["pyscal_q6"], dtype=float)
            return StructureReport(spec, values=values, notes=notes)

        if method == "voronoi_volume":
            values, faces = _voronoi(pyscal3, work)
            notes.append(f"mean Voronoi coordination {float(np.mean(faces)):.2f} faces")
            return StructureReport(spec, values=values, notes=notes)

        if method == "wigner_seitz":
            return _wigner_seitz(pyscal3, work, reference, spec, notes)
    except StructureIdError:
        raise
    except Exception as e:
        raise StructureIdError(f"{spec.title} failed on this structure: {e}") from e

    raise StructureIdError(f"{method!r} is listed but not wired up")  # pragma: no cover


def _counted(counts: dict) -> dict[str, int]:
    """pyscal3's own totals, renamed to ours where they differ."""
    return {(OTHER if k == "others" else k): int(v) for k, v in counts.items()}


def _tally(codes: np.ndarray, spec: Method) -> dict[str, int]:
    """Totals for a method that reports per-atom codes but no summary."""
    out = {name: 0 for name in spec.labels}
    values, counts = np.unique(codes, return_counts=True)
    for value, count in zip(values, counts, strict=True):
        name = spec.labels[value] if 0 <= value < len(spec.labels) else f"code {value}"
        out[name] = out.get(name, 0) + int(count)
    return out


def _voronoi(pyscal3, work):
    """Voronoi cell volume and face count per atom.

    pyscal3 publishes no face *count*. What it gives is ``pyscal_face_vertices``,
    an (atoms x faces) table of how many vertices each face has, padded with
    zeros, so the faces are the non-zero entries of a row. Checked on fcc, whose
    Voronoi cell is the rhombic dodecahedron: 12 faces of 4 vertices each.
    """
    volume_key = next(
        (k for k in ("pyscal_voronoi_volume", "voronoi_volume") if k in work.arrays), None
    )
    if volume_key is None:
        found = ", ".join(sorted(k for k in work.arrays if "voro" in k.lower())) or "none"
        raise StructureIdError(
            "pyscal3 did not return Voronoi volumes under a name we know "
            f"(Voronoi arrays present: {found})"
        )
    volumes = np.asarray(work.arrays[volume_key], dtype=float)

    faces_table = work.arrays.get("pyscal_face_vertices")
    if faces_table is None:
        return volumes, np.full(len(volumes), np.nan)
    table = np.atleast_2d(np.asarray(faces_table))
    return volumes, np.count_nonzero(table > 0, axis=1).astype(float)


def _wigner_seitz(pyscal3, work, reference, spec, notes) -> StructureReport:
    """Site occupancies against a perfect reference lattice."""
    result = pyscal3.wigner_seitz_analysis(work, reference=reference.copy())
    occupancy = None
    if isinstance(result, dict):
        for key in ("occupancy", "site_occupancy", "occupancies"):
            if key in result:
                occupancy = np.asarray(result[key], dtype=float)
                break
        notes.extend(f"{k}: {v}" for k, v in result.items() if np.isscalar(v) and k != "occupancy")
    if occupancy is None:
        keys = ", ".join(sorted(result)) if isinstance(result, dict) else type(result).__name__
        raise StructureIdError(
            f"pyscal3 did not return site occupancies under a name we know ({keys})"
        )
    vacancies = int(np.count_nonzero(occupancy == 0))
    interstitials = int(np.count_nonzero(occupancy > 1))
    notes.append(f"{vacancies} empty sites, {interstitials} sites holding more than one atom")
    return StructureReport(spec, values=occupancy, notes=notes)


def _ptm_notes(result) -> list[str]:
    """What the RMSD distribution says, carried into the report."""
    notes = [f"RMSD cutoff {result.rmsd_max}"]
    suggestion = result.suggested_cutoff()
    if suggestion is not None:
        notes.append(
            f"many atoms matched a template just outside the cutoff; a warmer "
            f"structure needs a larger one, so try {suggestion:.2f}"
        )
    return notes
