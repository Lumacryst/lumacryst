"""Calculators that can run inside the app (I08, and the engine behind K06).

LumaCryst does not do DFT: it prepares inputs and reads outputs, and that is a
deliberate non-goal. What it *can* do is the cheap kind of calculation that makes
the structure in front of you usable — push a rattled cell downhill before writing
a POSCAR, or get vibrational frequencies for a molecule without queueing a job.

Three things matter about how this is offered.

**Say what the calculator is worth.** EMT is an effective-medium potential fitted to
a handful of fcc metals; it is fine for pushing a surface into shape and useless for
an energy you would quote. A machine-learned potential is far better and still not
DFT. Each entry here carries that in :attr:`Calculator.caveat`, and every report
repeats it, because a relaxed structure with no note attached looks like a result.

**Do not pretend to have what is not installed.** MACE and CHGNet are large (torch,
and a model download), so they are optional and detected. A missing one is named
with the command that installs it, not hidden from the list.

**Your own models.** A MACE model you trained (Dynamics → ML Potentials) is a
calculator too: its key is ``model:`` followed by the file's path, and the elements
it covers are read from the model itself.

**Know which elements a potential covers.** EMT silently gives nonsense for an
element it was not fitted to rather than refusing, so the elements are checked here
before the calculator ever sees the structure.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

#: Elements EMT was fitted for. ASE will happily run on others using default
#: parameters, which is worse than refusing, so this is checked first.
EMT_ELEMENTS = frozenset({"Ag", "Al", "Au", "C", "Cu", "H", "N", "Ni", "O", "Pd", "Pt"})


class CalculatorError(ValueError):
    """The calculator asked for cannot be used here."""


@dataclass(frozen=True)
class Calculator:
    """One way of getting energies and forces inside the app."""

    key: str
    name: str
    caveat: str
    install: str = ""
    elements: frozenset[str] | None = None  # None: anything

    def covers(self, symbols) -> tuple[bool, str]:
        if self.elements is None:
            return True, ""
        missing = sorted(set(symbols) - self.elements)
        if not missing:
            return True, ""
        return False, (
            f"{self.name} was not fitted for {', '.join(missing)}. It covers "
            f"{', '.join(sorted(self.elements))}; for anything else it returns numbers "
            "that look fine and mean nothing, so it is refused here."
        )


CALCULATORS: dict[str, Calculator] = {
    "emt": Calculator(
        key="emt",
        name="EMT",
        caveat=(
            "an effective-medium potential fitted to a few fcc metals: good for "
            "pushing a structure into shape, not for an energy you would quote"
        ),
        elements=EMT_ELEMENTS,
    ),
    "mace": Calculator(
        key="mace",
        name="MACE-MP",
        caveat=(
            "a machine-learned potential trained on Materials Project data: much "
            "closer to DFT than EMT across the periodic table, and still not DFT"
        ),
        install="pip install mace-torch",
    ),
    "chgnet": Calculator(
        key="chgnet",
        name="CHGNet",
        caveat=(
            "a machine-learned potential trained on Materials Project relaxations, "
            "with magnetic moments; close to its training data and not beyond it"
        ),
        install="pip install chgnet",
    ),
    "ilmlip": Calculator(
        key="ilmlip",
        name="ILMlip-S",
        caveat=(
            "a small, fast machine-learned potential (ILMlip, model OAM-S-omat, trained on "
            "PBE data without dispersion): built for speed, less accurate zero-shot than "
            "the large potentials, and by its authors' own tests 11 to 18 % low on the "
            "density of molten alkali chlorides. Free for noncommercial use only "
            "(PolyForm Noncommercial 1.0.0)"
        ),
        install="pip install ilmlip",
    ),
    "ilmlip-l": Calculator(
        key="ilmlip-l",
        name="ILMlip-L",
        caveat=(
            "the larger ILMlip model OAM-L-omat (PBE data without dispersion): more "
            "accurate than ILMlip-S and about a third slower, with the same weaknesses. "
            "Free for noncommercial use only (PolyForm Noncommercial 1.0.0)"
        ),
        install="pip install ilmlip",
    ),
}

#: The pretrained model behind each ILMlip entry.
ILMLIP_MODELS = {"ilmlip": "OAM-S-omat", "ilmlip-l": "OAM-L-omat"}
_MODULES = {"mace": "mace", "chgnet": "chgnet", "ilmlip": "ilmlip", "ilmlip-l": "ilmlip"}


MODEL_PREFIX = "model:"
#: Model files used lately, newest first (paths), offered in every calculator list.
MODELS_SETTING = "calculators/models"
_loaded: dict[tuple[str, str], object] = {}  # (path, device) -> MACE calculator


def is_model(key) -> bool:
    """Whether ``key`` names a model file (``model:/path/to/x.model``), MACE's or, by its
    ending, DeePMD-kit's (.pth, .pb) or an EAM potential (.eam, .alloy, .fs)."""
    return str(key).startswith(MODEL_PREFIX)


def _deepmd(key) -> bool:
    from lumacryst.analysis.deepmd_calculator import is_deepmd

    return is_model(key) and is_deepmd(model_path(key))


def _eam(key) -> bool:
    from lumacryst.analysis.eam_calculator import is_eam

    return is_model(key) and is_eam(model_path(key))


def model_key(path) -> str:
    from pathlib import Path

    return MODEL_PREFIX + str(Path(path).expanduser().resolve())


def model_path(key: str):
    from pathlib import Path

    return Path(str(key)[len(MODEL_PREFIX) :])


def model_name(key: str) -> str:
    kind = "EAM" if _eam(key) else "Your model"
    return f"{kind} {model_path(key).name}"


def recent_models() -> list[str]:
    """Keys of the model files used lately that are still on this machine."""
    from lumacryst.core import settings

    paths = settings.get(MODELS_SETTING, []) or []
    return [model_key(p) for p in paths if isinstance(p, str) and model_path(
        MODEL_PREFIX + p).is_file()]  # fmt: skip


def remember_model(path) -> str:
    """Put a model file first in the remembered list (at most 6); its key."""
    from lumacryst.core import settings

    key = model_key(path)
    text = str(model_path(key))
    old = [p for p in (settings.get(MODELS_SETTING, []) or []) if p != text]
    settings.set(MODELS_SETTING, [text, *old][:6])
    return key


def hint(key: str) -> str:
    """Where to get a calculator that is not installed (its add-on)."""
    from lumacryst.core import addons

    if _deepmd(key):
        from lumacryst.analysis.deepmd_calculator import MISSING

        return MISSING
    if _eam(key):
        return f"{model_path(key)} is not there any more."
    if is_model(key):
        return addons.hint("mace")
    return addons.hint(_MODULES.get(str(key).lower(), key))


def installed(key: str) -> bool:
    """Whether this calculator can actually be made here."""
    if key == "emt":
        return True
    if _deepmd(key):
        from lumacryst.analysis.deepmd_calculator import python

        return bool(python()) and model_path(key).is_file()
    if _eam(key):
        return model_path(key).is_file()
    if is_model(key):
        return importlib.util.find_spec("mace") is not None and model_path(key).is_file()
    module = _MODULES.get(key)
    return bool(module) and importlib.util.find_spec(module) is not None


def available() -> list[Calculator]:
    """The ones that can be used now, EMT first."""
    return [c for c in CALCULATORS.values() if installed(c.key)]


def describe() -> str:
    """A line per calculator, installed or not, for a dialog or the CLI."""
    lines = []
    for calculator in CALCULATORS.values():
        if installed(calculator.key):
            lines.append(f"{calculator.name}: {calculator.caveat}")
        else:
            lines.append(f"{calculator.name}: not installed ({calculator.install})")
    return "\n".join(lines)


#: Whether potentials that need PyTorch run in a process of their own. The window
#: turns it on (``gui.app.run``); scripts and the command line compute where they are.
IN_A_PROCESS = False


def make(key: str, structure=None):
    """An ASE calculator, or a :class:`CalculatorError` saying why not."""
    if _deepmd(key):  # in a process of its own always: see deepmd_calculator
        from lumacryst.analysis.deepmd_calculator import DeepmdCalculator

        calc = DeepmdCalculator(model_path(key))
        if structure is not None:
            check_elements(key, set(calc.elements), structure.symbols)
        return calc
    if _eam(key):
        from lumacryst.analysis.eam_calculator import EamCalculator

        if not model_path(key).is_file():
            raise CalculatorError(hint(key))
        calc = EamCalculator(model_path(key))
        if structure is not None:
            missing = sorted(set(structure.symbols) - calc.elements)
            if missing:
                raise CalculatorError(f"{model_path(key).name} has no {', '.join(missing)}; it "
                                      f"covers {', '.join(sorted(calc.elements))}")  # fmt: skip
        return calc
    if is_model(key):
        if IN_A_PROCESS and model_path(key).is_file() and installed(key):
            return _remote(key, structure)
        return _own_model(key, structure)
    key = str(key).lower()
    if key not in CALCULATORS:
        raise CalculatorError(
            f"unknown calculator {key!r}; the ones there are: {', '.join(CALCULATORS)}"
        )
    calculator = CALCULATORS[key]
    if structure is not None:
        ok, why = calculator.covers(structure.symbols)
        if not ok:
            raise CalculatorError(why)
    if not installed(key):
        raise CalculatorError(
            f"{hint(key)} It is a large download and is deliberately not part of LumaCryst."
        )
    if key == "emt":
        from ase.calculators.emt import EMT

        return EMT()
    if IN_A_PROCESS:
        return _remote(key, structure)
    if key in ILMLIP_MODELS:
        return _ilmlip(ILMLIP_MODELS[key])
    if key == "mace":
        try:
            from mace.calculators import mace_mp
        except Exception as e:
            raise CalculatorError(f"MACE could not be loaded ({e})") from e
        device, _why = torch_device()
        try:
            # double precision: MACE's own advice for geometry optimisation, and what a
            # force tolerance of 0.001 eV/Å needs (single precision is for long MD)
            return mace_mp(device=device, default_dtype="float64")
        except TypeError:  # a version without the arguments
            return mace_mp()
    try:
        from chgnet.model.dynamics import CHGNetCalculator
    except Exception as e:
        raise CalculatorError(f"CHGNet could not be loaded ({e})") from e
    device, _why = torch_device()
    try:
        return CHGNetCalculator(use_device=device)
    except TypeError:
        return CHGNetCalculator()


def _remote(key: str, structure=None):
    from lumacryst.analysis.calculator_process import RemoteCalculator

    return RemoteCalculator(key, structure)


def check_elements(key: str, covered: set[str], symbols) -> None:
    """Refuse elements a trained model has never seen (``covered`` empty: unknown)."""
    missing = sorted(set(symbols) - covered) if covered else []
    if missing:
        raise CalculatorError(
            f"{model_path(key).name} was trained without {', '.join(missing)}; it covers "
            f"{', '.join(sorted(covered))}. It cannot give energies for elements it "
            "has never seen."
        )


def _own_model(key: str, structure=None):
    """A MACE calculator for a model file of the user's, loaded once per session."""
    path = model_path(key)
    if not path.is_file():
        raise CalculatorError(f"the model file {path} is not there any more")
    try:
        from mace.calculators import MACECalculator
    except Exception as e:
        raise CalculatorError(f"{hint(key)} MACE could not be loaded ({e})") from e
    device, _why = torch_device()
    calc = _loaded.get((str(path), device))
    if calc is None:
        try:
            # double precision, as for MACE-MP: relaxations to small forces need it
            calc = MACECalculator(model_paths=str(path), device=device,
                                  default_dtype="float64")  # fmt: skip
        except Exception as e:
            raise CalculatorError(f"{path.name} could not be loaded as a MACE model ({e})") from e
        _loaded[(str(path), device)] = calc
    if structure is not None:
        check_elements(key, model_elements(calc), structure.symbols)
    return calc


def model_elements(calc) -> set[str]:
    """The elements a loaded MACE model was trained on (empty if it cannot say)."""
    from ase.data import chemical_symbols

    try:
        model = calc.models[0]
        numbers = model.atomic_numbers.tolist()
    except Exception:
        return set()
    return {chemical_symbols[int(z)] for z in numbers}


def plain_info(atoms):
    """Leave only plain values (numbers, text, true/false) in ``atoms.info``, in place.

    Call it on the working copy before a calculator is attached. MACE decides whether
    to recompute by comparing ``atoms.info`` entry by entry with ``!=``, which raises
    "The truth value of an array with more than one element is ambiguous" as soon as
    an entry is, or holds, an array. Such entries are common and mean nothing to a
    potential: ASE's own surface builders store ``adsorbate_info`` (a dict with the
    cell and the sites), and a frame of an extended-XYZ file brings its stress or
    virial. Returns the atoms.
    """
    import numpy as np

    plain = (str, bool, int, float, np.integer, np.floating, np.bool_)
    for name in [k for k, v in atoms.info.items() if not isinstance(v, plain)]:
        del atoms.info[name]
    return atoms


#: Settings key and environment variable: "auto" (default), "cpu" or "cuda".
DEVICE_SETTING = "calculators/device"
DEVICE_ENV = "LUMACRYST_DEVICE"
_device: tuple[str, str] | None = None


def torch_device(refresh: bool = False) -> tuple[str, str]:
    """Where a PyTorch potential should run, and why: ("cuda" or "cpu", a sentence).

    ``torch.cuda.is_available()`` is not enough. It says a driver and a card are
    there, not that this PyTorch was built for the card: on a card older (or newer)
    than the build supports, the first operation fails with "CUDA error: no kernel
    image is available for execution on the device". So the card's generation is
    compared with the ones the build lists, and then one small operation is really
    run on it. Anything short of that working means the CPU, with the reason.
    """
    global _device
    if _device is not None and not refresh:
        return _device
    import os

    from lumacryst.core import settings

    asked = str(os.environ.get(DEVICE_ENV) or settings.get(DEVICE_SETTING, "auto")).lower()
    if asked == "cpu":
        _device = ("cpu", "The CPU was asked for in the settings.")
        return _device
    try:
        import torch
    except Exception:
        _device = ("cpu", "")
        return _device
    _device = _probe_cuda(torch)
    return _device


def _probe_cuda(torch) -> tuple[str, str]:
    try:
        if not torch.cuda.is_available():
            return "cpu", ""
        name = str(torch.cuda.get_device_name(0))
        major, minor = torch.cuda.get_device_capability(0)
        built = sorted(
            int(a.split("_")[1]) for a in torch.cuda.get_arch_list() if a.startswith("sm_")
        )
        mine = int(major) * 10 + int(minor)
        if built and not (built[0] <= mine and int(major) <= built[-1] // 10):
            age = "old" if mine < built[0] else "new"
            return "cpu", (
                f"Running on the CPU: the graphics card ({name}) is too {age} for the "
                f"installed PyTorch {torch.__version__}, so it cannot be used."
            )
        probe = torch.ones(16, device="cuda")
        if float((probe * 2.0).sum().item()) != 32.0:
            raise RuntimeError("wrong answer from the graphics card")
        return "cuda", f"Running on the graphics card ({name})."
    except Exception as e:
        first = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
        return "cpu", f"Running on the CPU: the graphics card could not be used ({first})."


def device_note(key: str) -> str:
    """What to tell the user about where ``key`` runs; empty when there is nothing
    to say (EMT, or a machine with no graphics card PyTorch can see)."""
    if str(key).lower() in ("emt", "") or _deepmd(key):
        return ""
    if IN_A_PROCESS:
        from lumacryst.analysis.calculator_process import helper

        return helper().note(str(key) if is_model(key) else str(key).lower())
    return torch_device()[1]


def ilmlip_model_file(model: str):
    """The file of an ILMlip model if it is on this machine, else None. Never downloads."""
    try:
        from ilmlip import pretrained

        name = pretrained.canonical(model)
        return pretrained.find(name) if name else None
    except Exception:
        return None


def _ilmlip(model: str):
    """An ILMlip calculator for a model that is already on this machine.

    ilmlip downloads a missing model by itself the first time it is asked for. That
    would be a network call nobody pressed a button for, so the file is looked for
    first and its absence is an error that says where to get it."""
    try:
        from ilmlip import load_calculator
    except Exception as e:
        raise CalculatorError(f"ILMlip could not be loaded ({e})") from e
    if ilmlip_model_file(model) is None:
        raise CalculatorError(
            f"The ILMlip model {model} is not on this machine yet. Help → Add-ons → "
            f"ILMlip downloads it, or run: python -m ilmlip.pretrained {model}"
        )
    device, _why = torch_device()
    try:
        return load_calculator(model, device=device)
    except Exception as e:
        raise CalculatorError(f"ILMlip could not start with {model} ({e})") from e


def display_name(key) -> str:
    """How a calculator is named in a report: ``EMT``, ``MACE-MP``, ``your model x``."""
    if _eam(key):
        return f"the EAM potential {model_path(key).name}"
    if is_model(key):
        return f"your model {model_path(key).name}"  # it stands inside a sentence
    calculator = CALCULATORS.get(str(key).lower())
    return calculator.name if calculator else str(key)


def caveat(key: str) -> str:
    """The sentence that has to travel with any number this calculator produced."""
    if _eam(key):
        return (f"{model_name(key)}: good for what its paper fitted and tested; cite the paper "
                "named in the file's first lines")  # fmt: skip
    if is_model(key):
        return (f"{model_name(key)} (MACE, trained by you): as good as its training "
                "data and no better; check it with Dynamics → Model Errors on structures "
                "like this one")  # fmt: skip
    calculator = CALCULATORS.get(str(key).lower())
    return f"{calculator.name}: {calculator.caveat}" if calculator else ""


@dataclass
class EnergyReport:
    """A single-point energy, with what produced it."""

    calculator: str = ""
    energy: float = 0.0
    max_force: float = 0.0
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        return "\n".join(
            [
                f"energy {self.energy:.6f} eV, largest force {self.max_force:.4f} eV/Å",
                caveat(self.calculator),
                *self.notes,
            ]
        )


def single_point(structure, key: str = "emt") -> EnergyReport:
    """Energy and forces of the structure as it stands."""
    import numpy as np

    atoms = structure.to_ase().copy()
    plain_info(atoms)
    atoms.calc = make(key, structure)
    try:
        energy = float(atoms.get_potential_energy())
        forces = np.asarray(atoms.get_forces(), float)
    except Exception as e:
        raise CalculatorError(f"the calculation did not finish ({e})") from e
    return EnergyReport(
        calculator=key,
        energy=energy,
        max_force=float(np.linalg.norm(forces, axis=1).max()) if len(forces) else 0.0,
    )
