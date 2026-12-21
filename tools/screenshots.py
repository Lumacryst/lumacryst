"""Take the screenshots of the user guide from the running program.

    python tools/screenshots.py

Writes PNG files into ``src/lumacryst/help/images``. Run it by hand after a change
to the window's look; the pictures are committed. It uses a throw-away settings
folder and the software adapter, so it works without a graphics card and gives the
same pictures everywhere.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "lumacryst" / "help" / "images"


def main() -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["LUMACRYST_CONFIG_DIR"] = tempfile.mkdtemp(prefix="lumacryst-shots-")
    os.environ["LUMACRYST_LANGUAGE"] = "en"
    os.environ["LUMACRYST_SHOWCASE"] = "0"
    import pygfx

    pygfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")
    from lumacryst.gui.app import create_window

    app, window = create_window()
    window.confirm_discard = False
    window.resize(1360, 820)
    window.show()

    def settle(rounds: int = 30) -> None:
        for _ in range(rounds):
            app.processEvents()

    def shoot(name: str) -> None:
        settle()
        path = OUT / f"{name}.png"
        window.grab().save(str(path))
        print(f"wrote {path.name} ({path.stat().st_size // 1024} kB)")

    OUT.mkdir(parents=True, exist_ok=True)
    settle()

    # the window: an adsorbate on a slab, on the Home tab
    window.open_example("co_pt")
    window.set_style(projection="orthographic")
    window.ribbon.select_tab("Home")
    shoot("window")

    # styles: a perovskite as polyhedra
    window.open_example("perovskite")
    window.actions["view.style.polyhedral"].trigger()
    window.set_style(repeat=(2, 2, 2))
    window.ribbon.select_tab("View")
    shoot("polyhedra")

    # the pipeline: steps behind a structure
    from lumacryst.pipeline.steps import DeleteAtoms, Supercell

    window.open_example("nacl")
    window.actions["view.style.ball-and-stick"].trigger()
    window.apply_step(Supercell((2, 2, 2)))
    window.apply_step(DeleteAtoms((0,)))
    window.actions["view.pipeline"].trigger()
    window.ribbon.select_tab("Build")
    shoot("pipeline")
    window.actions["view.pipeline"].trigger()

    # adsorption sites on a slab
    window.open_example("pt111")
    window.actions["view.style.ball-and-stick"].trigger()
    window.show_adsorption_panel()
    window.ribbon.select_tab("Surface")
    shoot("adsorption")

    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
