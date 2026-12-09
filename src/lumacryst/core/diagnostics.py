"""Collect system information for bug reports and the diagnostics panel.

GPU probing runs in a separate process: a broken graphics driver can crash
the process that queries it, and diagnostics must never take LumaCryst down.
"""

from __future__ import annotations

import json
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from importlib import metadata

import lumacryst

#: Distributions whose versions matter for support. Missing ones are reported as such.
TRACKED_PACKAGES = (
    "numpy",
    "ase",
    "pymatgen",
    "spglib",
    "acat",
    "PySide6",
    "pygfx",
    "wgpu",
    "rendercanvas",
    "mitsuba",
    "oidn",
)


@dataclass
class SystemInfo:
    lumacryst_version: str
    python: str
    implementation: str
    os: str
    machine: str
    packages: dict[str, str | None] = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)
    #: Compiled packages that cannot run with the installed NumPy, with the error.
    binary_problems: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def package_versions(names: tuple[str, ...] = TRACKED_PACKAGES) -> dict[str, str | None]:
    """Installed versions without importing the packages (fast and side-effect free)."""
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def probe_gpu(timeout: float = 15.0) -> dict:
    """List GPU adapters via wgpu in a process of its own. Never raises.

    A separate process, because a broken graphics driver can crash the interpreter
    that asks it; the answer comes back through a file (see ``core.child``)."""
    import tempfile
    from pathlib import Path

    from lumacryst.core import child

    with tempfile.TemporaryDirectory(prefix="lumacryst-gpu-") as folder:
        result = Path(folder) / "gpu.json"
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                child.command("lumacryst.core.gpu_probe", str(result)),
                capture_output=True,
                timeout=timeout,
                creationflags=flags,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"GPU probe timed out after {timeout:.0f} s"}
        except OSError as e:
            return {"ok": False, "error": f"could not start GPU probe: {e}"}
        if proc.returncode != 0:
            return {"ok": False, "error": f"GPU probe exited with code {proc.returncode}"}
        try:
            return json.loads(result.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"ok": False, "error": "GPU probe produced no result"}


#: Compiled packages worth checking: mixing conda and pip can leave one of them built
#: against a different NumPy, which only fails when it is first imported.
COMPILED_PACKAGES = ("skimage", "scipy", "spglib", "pymatgen.optimization.neighbors")


def binary_problems(names: tuple[str, ...] = COMPILED_PACKAGES) -> dict[str, str]:
    """Which compiled packages fail to import here, and why (Q03).

    A "numpy.dtype size changed" ValueError means the package was built against
    another NumPy; the fix is to reinstall it, not to change the structure file.
    """
    import importlib

    out: dict[str, str] = {}
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            continue  # simply not installed; package_versions already reports that
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    return out


def collect(include_gpu: bool = True, gpu_timeout: float = 15.0) -> SystemInfo:
    return SystemInfo(
        lumacryst_version=lumacryst.__version__,
        python=platform.python_version(),
        implementation=platform.python_implementation(),
        os=platform.platform(),
        machine=platform.machine(),
        packages=package_versions(),
        gpu=probe_gpu(gpu_timeout) if include_gpu else {"ok": False, "error": "not probed"},
        binary_problems=binary_problems(),
    )


def format_markdown(info: SystemInfo) -> str:
    """Human-readable report, also used to pre-fill GitHub issues."""
    lines = [
        f"- LumaCryst: {info.lumacryst_version}",
        f"- Python: {info.python} ({info.implementation})",
        f"- OS: {info.os}",
        f"- Machine: {info.machine}",
        "- Packages:",
    ]
    for name, ver in info.packages.items():
        lines.append(f"  - {name}: {ver or 'not installed'}")
    gpu = info.gpu
    if gpu.get("ok"):
        adapters = gpu.get("adapters", [])
        if not adapters:
            lines.append("- GPU: no adapters found")
        for k, a in enumerate(adapters):
            lines.append(
                f"- GPU {k}: {a.get('device') or 'unknown'} "
                f"[{a.get('adapter_type', '?')}, {a.get('backend_type', '?')}] "
                f"{a.get('description', '')}".rstrip()
            )
    else:
        lines.append(f"- GPU: {gpu.get('error', 'unknown')}")
    try:  # the format tables come from the installed ASE (A01)
        from lumacryst.io import formats

        lines.append(f"- File formats: {formats.describe()}")
    except Exception as error:  # pragma: no cover - a broken ASE is its own report
        lines.append(f"- File formats: could not be listed ({error})")
    try:  # the language and locale in use (O11)
        from lumacryst.gui import language

        lines.append(f"- Language: {language.describe()}")
    except Exception:  # pragma: no cover - no GUI installed
        pass
    from lumacryst.core import plugins as plugin_registry

    lines.append(f"- Plugins: {plugin_registry.describe()}")
    if info.gpu.get("ok"):  # does it actually draw? (Q03)
        try:
            from lumacryst.render.realtime import selftest

            lines.append(f"- Render self-test: {selftest.describe()}")
        except Exception as error:  # pragma: no cover - no GUI extras installed
            lines.append(f"- Render self-test: not run ({error})")
    if info.binary_problems:
        lines.append("- Packages that cannot run with this NumPy (reinstall them):")
        for name, error in info.binary_problems.items():
            lines.append(f"  - {name}: {error}")
    return "\n".join(lines)
