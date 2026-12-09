"""List the graphics adapters, in a process of its own (see ``diagnostics.probe_gpu``).

    python -m lumacryst.core.gpu_probe RESULT.json

The result is written to a file, not printed: a packaged app's child may have no
standard output."""

from __future__ import annotations

import json
import sys
from pathlib import Path

FIELDS = ("device", "description", "vendor", "adapter_type", "backend_type")


def probe() -> dict:
    try:
        import wgpu

        infos = []
        for adapter in wgpu.gpu.enumerate_adapters_sync():
            info = dict(adapter.info)
            infos.append({k: info.get(k, "") for k in FIELDS})
        return {"ok": True, "adapters": infos}
    except ImportError:
        return {"ok": False, "error": "wgpu not installed"}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(probe()), encoding="utf-8")
