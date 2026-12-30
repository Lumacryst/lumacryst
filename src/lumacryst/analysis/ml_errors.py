"""How well a trained potential reproduces its reference data (R03).

Parity of energies (per atom), forces (per component) and stresses against the DFT
values of a test set, with RMSE, MAE, the largest error and R², overall and for each
``config_type`` of the training set (R01), so a potential that is good on the bulk
and poor on surfaces says so. Three sources:

* an extended-XYZ file holding both the reference and the predictions, such as
  ``mace_eval_configs``' output (``REF_energy`` beside ``MACE_energy`` and so on;
  the prefixes are found by themselves when they are not given);
* GPUMD's NEP output (``energy_test.out``, ``force_test.out``, ``virial_test.out``
  or ``stress_test.out``, beside ``test.xyz`` for the config types);
* a calculator in the app (a built-in one, or a MACE model file) run on a test set.

:func:`learning_curve` reads the training history: GPUMD's ``loss.out`` or the JSON
lines MACE writes into ``results/*_train.txt``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EV_A3_TO_GPA = 160.21766208


class ErrorsError(ValueError):
    """The predictions cannot be compared."""


@dataclass
class Quantity:
    name: str
    unit: str
    predicted: np.ndarray
    reference: np.ndarray
    kinds: np.ndarray  # config_type of each value

    def stats(self, mask=None) -> dict[str, float]:
        p, r = (self.predicted, self.reference) if mask is None else (
            self.predicted[mask], self.reference[mask])  # fmt: skip
        if not len(p):
            return {"n": 0}
        d = p - r
        spread = float(np.sum((r - r.mean()) ** 2))
        return {
            "n": len(d),
            "rmse": float(np.sqrt(np.mean(d**2))),
            "mae": float(np.mean(np.abs(d))),
            "max": float(np.max(np.abs(d))),
            "r2": float(1 - np.sum(d**2) / spread) if spread > 0 else float("nan"),
        }

    def by_kind(self) -> dict[str, dict[str, float]]:
        return {k: self.stats(self.kinds == k) for k in dict.fromkeys(self.kinds)}


@dataclass
class Parity:
    energy: Quantity | None = None  # meV/atom
    forces: Quantity | None = None  # meV/Å
    stress: Quantity | None = None  # GPa (or virial in meV/atom from GPUMD)
    source: str = ""
    notes: list[str] = field(default_factory=list)

    def quantities(self) -> list[Quantity]:
        return [q for q in (self.energy, self.forces, self.stress) if q is not None]

    def summary(self) -> str:
        lines = [self.source] if self.source else []
        for q in self.quantities():
            s = q.stats()
            lines.append(f"{q.name}: RMSE {s['rmse']:.3g} {q.unit}, MAE {s['mae']:.3g}, "
                         f"largest {s['max']:.3g}, R² {s['r2']:.4f} ({s['n']} values)")  # fmt: skip
        kinds = list(dict.fromkeys(self.energy.kinds)) if self.energy is not None else []
        if len(kinds) > 1:
            lines.append("")
            lines.append("by config_type (RMSE): " + " | ".join(q.name for q in self.quantities()))
            for kind in kinds:
                cells = []
                for q in self.quantities():
                    s = q.by_kind().get(kind, {"n": 0})
                    cells.append(f"{s['rmse']:.3g} {q.unit}" if s["n"] else "—")
                lines.append(f"  {kind}: " + " | ".join(cells))
        return "\n".join(lines + self.notes)


def _full_stress(value) -> np.ndarray | None:
    from ase.stress import voigt_6_to_full_3x3_stress

    a = np.asarray(value, float).ravel()
    if a.size == 9:
        return a.reshape(3, 3)
    if a.size == 6:
        return voigt_6_to_full_3x3_stress(a)
    return None


def _prefix(frames, reference: str) -> str:
    keys = {k for f in frames for k in f.info if k.endswith("energy")}
    others = sorted(k[: -len("energy")] for k in keys if k[: -len("energy")] != reference)
    if not others:
        raise ErrorsError("no predicted energies beside the reference ones: give the file "
                          "mace_eval_configs wrote, or evaluate the model here")  # fmt: skip
    return others[0]


def _from_frames(frames, reference: str, predicted: str, source: str) -> Parity:
    e_p, e_r, e_k, f_p, f_r, f_k, s_p, s_r, s_k = ([] for _ in range(9))
    notes = []
    skipped = 0
    for f in frames:
        kind = str(f.info.get("config_type", "Default"))
        if f"{reference}energy" not in f.info or f"{predicted}energy" not in f.info:
            skipped += 1
            continue
        n = len(f)
        e_p.append(float(f.info[f"{predicted}energy"]) / n)
        e_r.append(float(f.info[f"{reference}energy"]) / n)
        e_k.append(kind)
        if f"{reference}forces" in f.arrays and f"{predicted}forces" in f.arrays:
            f_p.append(np.asarray(f.arrays[f"{predicted}forces"]).ravel())
            f_r.append(np.asarray(f.arrays[f"{reference}forces"]).ravel())
            f_k += [kind] * (3 * n)
        sp, sr = (_full_stress(f.info[k]) if k in f.info else None
                  for k in (f"{predicted}stress", f"{reference}stress"))  # fmt: skip
        if sp is not None and sr is not None and n > 1:
            pick = np.array([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)])
            s_p.append(sp[pick[:, 0], pick[:, 1]] * EV_A3_TO_GPA)
            s_r.append(sr[pick[:, 0], pick[:, 1]] * EV_A3_TO_GPA)
            s_k += [kind] * 6
    if skipped:
        notes.append(f"{skipped} structures without both energies were left out")
    if not e_p:
        raise ErrorsError(f"no structure has both {reference}energy and {predicted}energy")
    parity = Parity(source=source, notes=notes)
    parity.energy = Quantity("Energy", "meV/atom", np.array(e_p) * 1000, np.array(e_r) * 1000,
                             np.array(e_k))  # fmt: skip
    if f_p:
        parity.forces = Quantity("Forces", "meV/Å", np.concatenate(f_p) * 1000,
                                 np.concatenate(f_r) * 1000, np.array(f_k))  # fmt: skip
    if s_p:
        parity.stress = Quantity("Stress", "GPa", np.concatenate(s_p), np.concatenate(s_r),
                                 np.array(s_k))  # fmt: skip
    return parity


def from_extxyz(path, reference: str = "REF_", predicted: str | None = None) -> Parity:
    """Reference and predictions in one extended-XYZ file."""
    from ase.io import read

    frames = read(path, index=":")
    predicted = predicted if predicted is not None else _prefix(frames, reference)
    return _from_frames(frames, reference, predicted,
                        f"{Path(path).name}: {predicted}* against {reference}*")  # fmt: skip


def _gpumd_kinds(folder: Path, which: str) -> tuple[list[str], list[int]]:
    """config_type and atom count of each structure of train.xyz / test.xyz."""
    path = folder / f"{which}.xyz"
    kinds, sizes = [], []
    if not path.is_file():
        return kinds, sizes
    with open(path) as handle:
        while True:
            head = handle.readline()
            if not head.strip():
                break
            n = int(head)
            comment = handle.readline()
            kind = "Default"
            for word in comment.split():
                if word.lower().startswith("config_type="):
                    kind = word.split("=", 1)[1].strip('"').replace("_", " ")
            kinds.append(kind)
            sizes.append(n)
            for _ in range(n):
                handle.readline()
    return kinds, sizes


def from_gpumd(folder, which: str = "test") -> Parity:
    """NEP's predictions in ``folder`` (``energy_test.out`` and the rest)."""
    folder = Path(folder)
    energy_file = folder / f"energy_{which}.out"
    if not energy_file.is_file():
        raise ErrorsError(f"no energy_{which}.out in {folder}")
    e = np.atleast_2d(np.loadtxt(energy_file))
    kinds, sizes = _gpumd_kinds(folder, which)
    notes = []
    if len(kinds) != len(e):
        notes.append(f"{which}.xyz is not beside the output or does not match it: "
                     "config types not known")  # fmt: skip
        kinds, sizes = ["Default"] * len(e), []
    parity = Parity(source=f"GPUMD NEP, {which} set in {folder.name}", notes=notes)
    parity.energy = Quantity("Energy", "meV/atom", e[:, 0] * 1000, e[:, 1] * 1000,
                             np.array(kinds))  # fmt: skip
    force_file = folder / f"force_{which}.out"
    if force_file.is_file():
        f = np.atleast_2d(np.loadtxt(force_file))
        atom_kinds = (np.repeat(kinds, sizes) if sizes and sum(sizes) == len(f)
                      else np.array(["Default"] * len(f)))  # fmt: skip
        parity.forces = Quantity("Forces", "meV/Å", f[:, :3].ravel() * 1000,
                                 f[:, 3:6].ravel() * 1000, np.repeat(atom_kinds, 3))  # fmt: skip
    stress_file, virial_file = folder / f"stress_{which}.out", folder / f"virial_{which}.out"
    for path, name, unit, scale in ((stress_file, "Stress", "GPa", 1.0),
                                    (virial_file, "Virial", "meV/atom", 1000.0)):  # fmt: skip
        if not path.is_file():
            continue
        v = np.atleast_2d(np.loadtxt(path))
        keep = np.all(v[:, 6:12] > -1e5, axis=1)  # GPUMD writes -1e6 where there is none
        if keep.any():
            parity.stress = Quantity(name, unit, v[keep, :6].ravel() * scale,
                                     v[keep, 6:12].ravel() * scale,
                                     np.repeat(np.array(kinds)[keep], 6))  # fmt: skip
        break
    return parity


def _deepmd_systems(data: Path, energies: np.ndarray) -> list[tuple[str, int]]:
    """(config type, atoms) of every tested frame. ``dp test`` puts the systems one after the
    other and names only the first, so each is found by its reference energies; [] if they
    cannot all be."""
    left = {}
    for folder in sorted(p for p in data.iterdir() if p.is_dir()) if data.is_dir() else ():
        file, types = folder / "set.000" / "energy.npy", folder / "type.raw"
        if file.is_file() and types.is_file():
            atoms = len(types.read_text(encoding="utf-8").split())
            left[folder] = (np.load(file).ravel() / atoms, atoms)
    out: list[tuple[str, int]] = []
    while len(out) < len(energies):
        at = len(out)
        found = next((f for f, (e, _n) in left.items() if len(energies) - at >= len(e) > 0
                      and np.allclose(energies[at : at + len(e)], e, atol=1e-6)), None)  # fmt: skip
        if found is None:
            return []
        e, atoms = left.pop(found)
        listed = found / "config_types.txt"
        kinds = listed.read_text(encoding="utf-8").split("\n")[:-1] if listed.is_file() else []
        if len(kinds) != len(e):
            kinds = [found.name] * len(e)
        out += [(kind, atoms) for kind in kinds]
    return out


def from_deepmd(folder) -> Parity:
    """``dp test -d``'s predictions in ``folder`` (``test.e_peratom.out`` and the rest, R58).
    The config types come from the data the test ran on, if it is where the inputs say."""
    folder = Path(folder)
    found = sorted(folder.glob("*.e_peratom.out"))
    if not found:
        raise ErrorsError(f"no *.e_peratom.out in {folder}: dp test -d test writes it")
    stem = found[0].name[: -len(".e_peratom.out")]

    def table(which: str) -> np.ndarray:
        path = folder / f"{stem}.{which}.out"
        if not path.is_file():
            return np.empty((0, 2))
        return np.array([[float(x) for x in line.split()]
                         for line in path.read_text(encoding="utf-8").splitlines()
                         if line.strip() and not line.startswith("#")])  # fmt: skip

    energy = table("e_peratom")
    if not len(energy):
        raise ErrorsError(f"{found[0].name} holds no numbers")
    head = found[0].read_text(encoding="utf-8").split("\n", 1)[0]
    first = re.split(r"(?: \(|: )", head.lstrip("# "), maxsplit=1)[0]
    frames = _deepmd_systems((folder / first).parent, energy[:, 0])
    kinds = [kind for kind, _ in frames] or ["Default"] * len(energy)
    parity = Parity(source=f"DeePMD test in {folder.name}")
    parity.energy = Quantity("Energy", "meV/atom", energy[:, 1] * 1000, energy[:, 0] * 1000,
                             np.array(kinds))  # fmt: skip
    force = table("f")
    if len(force):
        per_atom = [kind for kind, atoms in frames for _ in range(atoms)]
        if len(per_atom) != len(force):
            per_atom = ["Default"] * len(force)
        parity.forces = Quantity("Forces", "meV/Å", force[:, 3:].ravel() * 1000,
                                 force[:, :3].ravel() * 1000, np.repeat(per_atom, 3))  # fmt: skip
    virial = table("v_peratom")
    if len(virial):
        keep = [0, 4, 8, 5, 2, 1]
        own = kinds if len(virial) == len(kinds) else ["Default"] * len(virial)
        parity.stress = Quantity("Virial", "meV/atom", virial[:, 9:][:, keep].ravel() * 1000,
                                 virial[:, :9][:, keep].ravel() * 1000,
                                 np.repeat(own, 6))  # fmt: skip
    return parity


def evaluate(frames, calculator, reference: str = "REF_") -> Parity:
    """Run ``calculator`` (a key of ``analysis.calculators``, a MACE model file, or a
    function of the atoms that returns a calculator) on frames holding reference
    data, and compare."""
    from lumacryst.analysis.calculators import is_model, make, model_key, plain_info
    from lumacryst.core.data import Structure

    def calc_for(atoms):
        if callable(calculator):
            return calculator(atoms)
        key = str(calculator)
        if not is_model(key) and (key.endswith(".model") or Path(key).is_file()):
            key = model_key(key)  # loaded once, not once per frame
        return make(key, Structure.from_ase(atoms))

    out = []
    for f in frames:
        atoms = f.copy()
        plain_info(atoms)
        atoms.info = dict(f.info)
        for key in list(f.arrays):
            atoms.arrays[key] = f.arrays[key]
        atoms.calc = calc_for(atoms)
        atoms.info["APP_energy"] = float(atoms.get_potential_energy())
        atoms.arrays["APP_forces"] = atoms.get_forces()
        try:
            atoms.info["APP_stress"] = atoms.get_stress(voigt=False).ravel()
        except Exception:  # the calculator has no stress, or the cell is not periodic
            atoms.info.pop("APP_stress", None)
        atoms.calc = None
        out.append(atoms)
    name = Path(str(calculator)).name if not callable(calculator) else "the calculator"
    return _from_frames(out, reference, "APP_", f"{name} against {reference}*")


@dataclass
class Curve:
    x: np.ndarray
    label: str  # "epoch" or "generation"
    series: dict[str, np.ndarray]  # name -> values
    units: dict[str, str]


def learning_curve(path) -> Curve:
    """Training history: GPUMD's loss.out, DeePMD's lcurve.out, or MACE's
    ``*_train.txt`` (a file or a folder holding ``results/``)."""
    path = Path(path)
    if path.is_dir():
        found = sorted((path / "results").glob("*_train.txt")) or sorted(path.glob("*_train.txt"))
        if (path / "loss.out").is_file():
            path = path / "loss.out"
        elif (path / "lcurve.out").is_file():
            path = path / "lcurve.out"
        elif found:
            path = found[-1]
        else:
            raise ErrorsError(f"no loss.out or results/*_train.txt in {path}")
    if path.name == "loss.out":
        data = np.atleast_2d(np.loadtxt(path, comments="#"))
        names = ["energy, train", "force, train", "virial, train", "energy, test",
                 "force, test", "virial, test"]  # fmt: skip
        units = ["eV/atom", "eV/Å", "eV/atom"] * 2
        series = {n: data[:, 4 + k] for k, n in enumerate(names) if data.shape[1] > 4 + k}
        return Curve(data[:, 0], "generation", series, dict(zip(names, units, strict=True)))
    if path.name == "lcurve.out":  # DeePMD-kit: a column per name on the first line
        lines = path.read_text(encoding="utf-8").splitlines()
        names = lines[0].lstrip("# ").split() if lines else []
        data = np.array([[float(x) for x in line.split()] for line in lines
                         if line.strip() and not line.startswith("#")])  # fmt: skip
        if "step" not in names or not len(data) or data.shape[1] != len(names):
            raise ErrorsError(f"{path.name} is not a DeePMD learning curve")
        units = {"e": "eV/atom", "f": "eV/Å", "v": "eV/atom"}
        series, unit = {}, {}
        for k, name in enumerate(names):
            part = name.split("_")
            if part[0] == "rmse" and len(part) == 3 and part[1] in units:
                what = {"e": "energy", "f": "force", "v": "virial"}[part[1]]
                label = f"{what}, {'test' if part[2] == 'val' else 'train'}"
                series[label], unit[label] = data[:, k], units[part[1]]
        return Curve(data[:, names.index("step")], "step", series, unit)
    rows = []
    for line in path.read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and item.get("mode") == "eval" and "epoch" in item:
            rows.append(item)
    if not rows:
        raise ErrorsError(f'{path.name}: no evaluation lines (mode "eval") found')
    keys = [k for k in rows[0] if k.startswith(("rmse", "mae")) and k != "mae"]
    epochs = np.array([r["epoch"] for r in rows], float)
    series = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}
    return Curve(epochs, "epoch", series, {k: "" for k in keys})
