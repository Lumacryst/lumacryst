"""Read electronic structure from VASP output (A03): vasprun.xml(.gz), with k-path
labels from a KPOINTS file next to it when present.

Parsing is pymatgen's; everything we keep is converted to plain arrays
(:mod:`lumacryst.core.electronic`). The band gap is computed by our own analysis
(:func:`lumacryst.analysis.electronic.band_gap`); ``validation/electronic.py`` checks
it against pymatgen's.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path

import numpy as np

from lumacryst.analysis.electronic import band_gap
from lumacryst.core.data import Structure
from lumacryst.core.electronic import DOS, ORBITALS, Bands, ElectronicStructure

log = logging.getLogger(__name__)

_VASPRUN = re.compile(r"vasprun.*\.xml(\.gz|\.bz2|\.xz)?$", re.I)
#: Orbital columns of VASP projections: s; py pz px; 5 d; 7 f.
_ORBITAL_SLICES = {"s": slice(0, 1), "p": slice(1, 4), "d": slice(4, 9), "f": slice(9, 16)}


class ElectronicReadError(Exception):
    """Raised when a file cannot be read as electronic-structure output."""


def is_vasprun(path: str | Path) -> bool:
    return bool(_VASPRUN.search(Path(path).name))


def read_vasprun(path: str | Path, kpoints: str | Path | None = None, projections: bool = True):
    """Read a vasprun.xml. Returns ``(Structure, ElectronicStructure)``.

    ``kpoints``: KPOINTS file with the path labels; by default ``KPOINTS`` next to the
    vasprun is used when it is in line mode.
    """
    from pymatgen.io.vasp.outputs import Vasprun

    path = Path(path)
    if not path.is_file():
        raise ElectronicReadError(f"File not found: {path}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run = Vasprun(
                str(path),
                parse_projected_eigen=projections,
                parse_potcar_file=False,
                exception_on_bad_xml=False,
            )
    except Exception as e:
        raise ElectronicReadError(f"Could not read {path.name}: {e}") from e

    pmg = run.final_structure
    structure = Structure.from_pymatgen(pmg)
    try:
        bands = _bands(run, pmg, path, kpoints)
    except Exception as e:  # keep the DOS and the structure if only the bands fail
        log.warning("%s: no band information (%s)", path.name, e)
        bands = None
    dos = _dos(run, pmg)
    gap = None
    if bands is not None and bands.occupations is not None:
        gap = band_gap(bands.eigenvalues, bands.occupations, run.efermi)
    params = run.parameters
    details = {
        key: params.get(key)
        for key in ("ISPIN", "ISMEAR", "SIGMA", "NBANDS", "LORBIT", "LSORBIT")
        if params.get(key) is not None
    }
    details["run type"] = getattr(run, "run_type", None) or "?"
    dielectric = _dielectric(run)
    if dielectric is not None:
        details["dielectric"] = dielectric
    es = ElectronicStructure(
        efermi=float(run.efermi),
        bands=bands,
        dos=dos,
        gap=gap,
        nelect=float(params["NELECT"]) if params.get("NELECT") is not None else None,
        code="VASP",
        details=details,
    )
    log.info("Read %s: %s, %s", path.name, structure.formula,
             "path" if bands is not None and bands.path else "mesh")  # fmt: skip
    return structure, es


def _dielectric(run):
    """The frequency-dependent dielectric function, if the run computed one (L01).

    ``Vasprun.dielectric`` is ``(energies, real, imaginary)`` with the two tensors in
    Voigt order. A run without LOPTICS has no such block, and some runs carry one with
    a single zero row, which is not a dielectric function either.
    """
    import numpy as np

    try:
        found = run.dielectric
    except Exception as error:  # a run that has no optical block at all
        log.debug("no dielectric function: %s", error)
        return None
    if not found or len(found) != 3:
        return None
    energies = np.asarray(found[0], float).reshape(-1)
    real = np.asarray(found[1], float)
    imaginary = np.asarray(found[2], float)
    if energies.size < 2 or real.size == 0 or imaginary.size == 0:
        return None
    if not np.any(np.abs(imaginary) > 0):
        return None
    return energies, real, imaginary


# --------------------------------------------------------------------------- bands
def _spins(d: dict) -> list:
    from pymatgen.electronic_structure.core import Spin

    return [s for s in (Spin.up, Spin.down) if s in d]


def _bands(run, pmg, path: Path, kpoints_file) -> Bands:
    spins = _spins(run.eigenvalues)
    raw = np.stack([np.asarray(run.eigenvalues[s]) for s in spins])  # (ns, nk, nb, 2)
    eig, occ = raw[..., 0], raw[..., 1]
    kpts = np.asarray(run.actual_kpoints, float)
    weights = np.asarray(run.actual_kpoints_weights, float)

    # Hybrid-functional band structures: the path is the zero-weight k-points that
    # follow the weighted SCF mesh.
    keep = np.ones(len(kpts), bool)
    zero = weights == 0
    if zero.any() and (~zero).any():
        keep = zero
    kpts, weights = kpts[keep], weights[keep]
    eig, occ = eig[:, keep], occ[:, keep]

    style = getattr(getattr(run.kpoints, "style", None), "name", "")
    recip = pmg.lattice.reciprocal_lattice.matrix  # rows, with the 2π
    cart = kpts @ recip
    line_mode = style.lower().startswith("line")
    is_path = line_mode or bool(keep is zero) or _looks_like_path(cart)

    distances, breaks, labels = None, (), ()
    if is_path:
        distances, breaks = _path_geometry(cart)
        labels = _labels(kpts, path, kpoints_file, line_mode, pmg)

    projections, site_projections = {}, None
    if run.projected_eigenvalues is not None:
        projections = _band_projections(run, spins, keep, pmg)
        site_projections = _site_projections(run, spins, keep)
    return Bands(
        kpoints=kpts,
        eigenvalues=eig,
        occupations=occ,
        weights=weights,
        path=bool(is_path),
        distances=distances,
        labels=labels,
        breaks=breaks,
        projections=projections,
        site_projections=site_projections,
    )


def _looks_like_path(cart: np.ndarray) -> bool:
    """An explicit k-point list that walks in small, regular steps (most steps the
    same length) rather than sampling a mesh."""
    if len(cart) < 8:
        return False
    steps = np.linalg.norm(np.diff(cart, axis=0), axis=1)
    moving = steps[steps > 1e-8]
    if len(moving) < 4:
        return False
    typical = np.median(moving)
    regular = np.mean(np.abs(moving - typical) < 0.25 * typical)
    return bool(regular > 0.7)


def _path_geometry(cart: np.ndarray):
    """Cumulative distance along the path. Repeated points (segment joints) add no
    length; jumps much longer than a regular step are discontinuities (K|U) and add
    no length either."""
    steps = np.linalg.norm(np.diff(cart, axis=0), axis=1)
    moving = steps[steps > 1e-8]
    typical = float(np.median(moving)) if len(moving) else 0.0
    jump = (steps > 4 * typical) & (steps > 1e-8) if typical > 0 else np.zeros_like(steps, bool)
    advance = np.where(jump, 0.0, steps)
    distances = np.concatenate([[0.0], np.cumsum(advance)])
    breaks = tuple(int(i) for i in np.flatnonzero(jump))
    return distances, breaks


def _labels(kpts, path: Path, kpoints_file, line_mode: bool, pmg) -> tuple:
    labels: dict[int, str] = {}
    kp_path = Path(kpoints_file) if kpoints_file else path.with_name("KPOINTS")
    if kp_path.is_file():  # line mode, or explicit lists with labels (hybrid band runs)
        labels = _labels_from_kpoints(kp_path, kpts)
    if not labels:
        labels = _labels_from_symmetry(kpts, pmg)
    return tuple(sorted((k, _pretty(v)) for k, v in labels.items() if v))


def _labels_from_kpoints(kp_path: Path, kpts: np.ndarray) -> dict[int, str]:
    from pymatgen.io.vasp.inputs import Kpoints

    try:
        kp = Kpoints.from_file(str(kp_path))
    except Exception as e:
        log.info("Could not read %s for labels: %s", kp_path.name, e)
        return {}
    out: dict[int, str] = {}
    for lab, coord in zip(kp.labels or [], kp.kpts, strict=False):
        if not lab:
            continue
        d = np.abs(kpts - np.asarray(coord, float)).sum(axis=1)
        for k in np.flatnonzero(d < 1e-5):
            out[int(k)] = lab
    return out


def _labels_from_symmetry(kpts: np.ndarray, pmg) -> dict[int, str]:
    """Γ always; other points from pymatgen's high-symmetry path when the calculation
    used the standard primitive cell (otherwise coordinates are not comparable)."""
    out = {int(k): "Γ" for k in np.flatnonzero(np.abs(kpts - np.round(kpts)).sum(axis=1) < 1e-5)}
    try:
        from pymatgen.symmetry.bandstructure import HighSymmKpath

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpath = HighSymmKpath(pmg, path_type="setyawan_curtarolo")
        if not np.allclose(kpath.prim.lattice.matrix, pmg.lattice.matrix, atol=1e-3):
            return out
        for lab, coord in kpath.kpath["kpoints"].items():
            d = np.abs(kpts - np.asarray(coord, float)).sum(axis=1)
            for k in np.flatnonzero(d < 1e-4):
                out[int(k)] = lab
    except Exception as e:  # symmetry analysis is a nicety here
        log.info("No symmetry labels: %s", e)
    return out


def _pretty(label: str) -> str:
    label = label.strip()
    if label.upper() in ("G", "GAMMA", "\\GAMMA", "Γ"):
        return "Γ"
    return label.replace("\\Sigma", "Σ").replace("_1", "₁").replace("_0", "₀")


def _band_projections(run, spins, keep, pmg) -> dict[str, np.ndarray]:
    symbols = [str(sp.symbol) if hasattr(sp, "symbol") else str(sp) for sp in pmg.species]
    out: dict[str, np.ndarray] = {}
    data = {
        s: np.asarray(run.projected_eigenvalues[s])[keep] for s in spins
    }  # (nk, nb, nion, norb)
    norb = next(iter(data.values())).shape[-1]
    for el in dict.fromkeys(symbols):
        ions = [i for i, s in enumerate(symbols) if s == el]
        per_spin = [data[s][:, :, ions, :] for s in spins]  # (nk, nb, n_el, norb)
        out[el] = np.stack([p.sum(axis=(2, 3)) for p in per_spin])
        for orb, sl in _ORBITAL_SLICES.items():
            if sl.start >= norb:
                continue
            w = np.stack([p[..., sl].sum(axis=(2, 3)) for p in per_spin])
            if w.max() > 1e-6:
                out[f"{el} {orb}"] = w
    return out


def _site_projections(run, spins, keep) -> np.ndarray | None:
    """Weight on each atom, summed over orbitals: (nspin, nk, nbands, natoms). This is
    what localisation (F12) is measured from."""
    try:
        data = [np.asarray(run.projected_eigenvalues[s])[keep] for s in spins]
    except (KeyError, IndexError, TypeError):
        return None
    if not data or data[0].ndim != 4:
        return None
    return np.stack([d.sum(axis=-1) for d in data])  # (ns, nk, nb, nion)


# --------------------------------------------------------------------------- DOS
def _dos(run, pmg) -> DOS | None:
    try:
        tdos = run.tdos
    except Exception:
        return None
    if tdos is None:
        return None
    spins = _spins(tdos.densities)
    total = np.stack([np.asarray(tdos.densities[s], float) for s in spins])
    projected: dict[str, np.ndarray] = {}
    try:
        cdos = run.complete_dos if run.pdos else None
    except Exception:
        cdos = None
    if cdos is not None:
        for el, d in cdos.get_element_dos().items():
            projected[str(el)] = np.stack([np.asarray(d.densities[s], float) for s in spins])
            for orb, od in cdos.get_element_spd_dos(el).items():
                name = str(orb).lower()[0]
                if name in ORBITALS:
                    arr = np.stack([np.asarray(od.densities[s], float) for s in spins])
                    if arr.max() > 1e-8:
                        projected[f"{el} {name}"] = arr
    integrated = None
    idos = getattr(run, "idos", None)
    if idos is not None and len(idos.energies) == len(tdos.energies):
        integrated = np.stack([np.asarray(idos.densities[s], float) for s in spins])
    return DOS(energies=np.asarray(tdos.energies, float), total=total, projected=projected,
               integrated_total=integrated)  # fmt: skip
