"""LumaCryst plugin: Boltzmann transport with BoltzTraP2 (feature L02).

GPL-3.0-or-later, because BoltzTraP2 is. It is a separate package on purpose:
LumaCryst itself is BSD-3-Clause and never depends on GPL software.
"""

from __future__ import annotations

from lumacryst.api import Command, PluginInfo

__version__ = "0.1.0"
_windows: dict[int, object] = {}


def show(window):
    """Open the Transport window (one per main window)."""
    from lumacryst_boltztrap.window import TransportWindow

    transport = _windows.get(id(window))
    if transport is None:
        transport = _windows[id(window)] = TransportWindow(window)
    transport.show()
    transport.raise_()
    return transport


def register(api) -> None:
    api.add_command(
        Command("plugin.boltztrap.transport", "Transport", "Electronic", "Properties",
                "thermometer", None, "Seebeck coefficient, conductivity and electronic thermal "
                "conductivity against the chemical potential, from a VASP run on a uniform "
                "k-mesh, with BoltzTraP2 (L02, GPL plugin)"),
        show,
    )  # fmt: skip


LUMACRYST_PLUGIN = PluginInfo(
    name="Boltzmann transport (BoltzTraP2)",
    version=__version__,
    api="1.1",
    register=register,
    description="Thermoelectric transport coefficients in the constant-τ approximation.",
    url="https://gitlab.com/sousaw/BoltzTraP2",
)
