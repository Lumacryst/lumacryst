"""Collect system information for bug reports and the diagnostics panel.

GPU probing runs in a separate process: a broken graphics driver can crash
the process that queries it, and diagnostics must never take LumaCryst down.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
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

_GPU_PROBE = """
import json
try:
    import wgpu
    infos = []
    for a in wgpu.gpu.enumerate_adapters_sync():
        i = dict(a.info)
        infos.append({k: i.get(k, "") for k in
                      ("device", "description", "vendor", "adapter_type", "backend_type")})
    print(json.dumps({"ok": True, "adapters": infos}))
except ImportError:
    print(json.dumps({"ok": False, "error": "wgpu not installed"}))
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
"""


@dataclass
class SystemInfo:
    lumacryst_version: str
    python: str
    implementation: str
    os: str
    machine: str
    packages: dict[str, str | None] = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)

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
    """List GPU adapters via wgpu in a subprocess. Never raises."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _GPU_PROBE],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"GPU probe timed out after {timeout:.0f} s"}
    except OSError as e:
        return {"ok": False, "error": f"could not start GPU probe: {e}"}
    if proc.returncode != 0:
        return {"ok": False, "error": f"GPU probe exited with code {proc.returncode}"}
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {"ok": False, "error": "GPU probe produced no result"}


def collect(include_gpu: bool = True, gpu_timeout: float = 15.0) -> SystemInfo:
    return SystemInfo(
        lumacryst_version=lumacryst.__version__,
        python=platform.python_version(),
        implementation=platform.python_implementation(),
        os=platform.platform(),
        machine=platform.machine(),
        packages=package_versions(),
        gpu=probe_gpu(gpu_timeout) if include_gpu else {"ok": False, "error": "not probed"},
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
    return "\n".join(lines)
