"""LumaCryst plugin: TEM and STEM image simulation with abTEM (feature H11).

GPL-3.0-or-later, because abTEM is. It is a separate package on purpose: LumaCryst
itself is BSD-3-Clause and never depends on GPL software.
"""

from __future__ import annotations

from lumacryst.api import Command, PluginInfo

__version__ = "0.1.0"
_windows: dict[int, object] = {}


def show(window):
    """Open the TEM / STEM Image window (one per main window)."""
    from lumacryst_abtem.window import TemWindow

    tem = _windows.get(id(window))
    if tem is None:
        tem = _windows[id(window)] = TemWindow(window)
    tem.show()
    tem.raise_()
    return tem


def register(api) -> None:
    api.add_command(
        Command("plugin.abtem.image", "TEM / STEM Image", "Analyze", "Experiments", "aperture",
                None, "Simulate an HRTEM image, a diffraction pattern or a STEM image of the "
                "open structure by the multislice method, with abTEM (H11, GPL plugin)"),
        show,
    )  # fmt: skip


LUMACRYST_PLUGIN = PluginInfo(
    name="TEM / STEM simulation (abTEM)",
    version=__version__,
    api="1.1",
    register=register,
    description="Multislice HRTEM, diffraction and STEM images of the open structure.",
    url="https://github.com/abTEM/abTEM",
)
