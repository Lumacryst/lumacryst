"""GPU setup, including safe mode (Q04).

Must run before the first renderer is created.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_state = {"configured": False, "safe_mode": False}


def adapter_supports(feature: str) -> bool:
    import wgpu

    try:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    except Exception as e:  # no adapter at all
        log.warning("No GPU adapter available: %s", e)
        return False
    return feature in adapter.features


def configure(safe_mode: bool = False) -> bool:
    """Prepare pygfx for this machine. Returns True if safe mode is active.

    Safe mode drops GPU features that software renderers (Mesa llvmpipe,
    WARP, CI machines) don't provide. It is enabled automatically when the
    adapter lacks them, or explicitly with ``--safe-mode``.
    """
    if _state["configured"]:
        return _state["safe_mode"]
    import pygfx as gfx

    if not safe_mode and not adapter_supports("float32-filterable"):
        log.info("GPU lacks float32-filterable; enabling safe mode")
        safe_mode = True
    if safe_mode:
        gfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")
    _state.update(configured=True, safe_mode=safe_mode)
    return safe_mode


def is_safe_mode() -> bool:
    return _state["safe_mode"]
