"""Take the showcase pictures for the README and the website's front page.

    python tools/gallery.py            # every picture
    python tools/gallery.py grains     # only the ones named

Writes PNG files into ``src/lumacryst/help/images/gallery``. Every picture is the
program at work on a structure it built itself, computed here (EMT where a
potential is needed), with the software adapter, so it can be taken again on any
machine. Run by hand after a visible change; the pictures are committed.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "lumacryst" / "help" / "images" / "gallery"
WIDTH = 1200  # pictures are scaled to this width, to keep the package small


def main(names: list[str]) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["LUMACRYST_CONFIG_DIR"] = tempfile.mkdtemp(prefix="lumacryst-gallery-")
    os.environ["LUMACRYST_DATA_DIR"] = tempfile.mkdtemp(prefix="lumacryst-gallery-data-")
    os.environ["LUMACRYST_LANGUAGE"] = "en"
    import pygfx

    pygfx.renderers.wgpu.enable_wgpu_features("!float32-filterable")
    from PySide6.QtCore import Qt

    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.gui.app import create_window
    from lumacryst.pipeline.document import Document

    app, window = create_window()
    window.confirm_discard = False
    window.resize(1360, 820)
    window.show()
    # this machine's software adapter is in safe mode; that is not worth showing
    from PySide6.QtWidgets import QLabel

    for label in window.statusBar().findChildren(QLabel):
        if label.text() == "Safe mode":
            label.hide()
    OUT.mkdir(parents=True, exist_ok=True)

    def settle(rounds: int = 40) -> None:
        for _ in range(rounds):
            app.processEvents()

    def save(widget, name: str) -> None:
        settle()
        pixmap = widget.grab()
        if pixmap.width() > WIDTH:
            pixmap = pixmap.scaledToWidth(WIDTH, Qt.TransformationMode.SmoothTransformation)
        path = OUT / f"{name}.png"
        pixmap.save(str(path))
        print(f"wrote {path.name} ({path.stat().st_size // 1024} kB)")

    def open_atoms(atoms, title: str) -> None:
        data = DataCollection(structure=Structure.from_ase(atoms), source=title)
        window.activate(Document.from_data(data, title), title)
        settle()

    def wanted(name: str) -> bool:
        return not names or name in names

    if wanted("grains"):
        from ase.build import bulk

        from lumacryst.builders.polycrystal import polycrystal

        built = polycrystal(Structure.from_ase(bulk("Cu", "fcc", a=3.61, cubic=True)),
                            size=60.0, grains=10, seed=4)  # fmt: skip
        atoms = built[0] if isinstance(built, tuple) else built
        open_atoms(atoms.to_ase() if hasattr(atoms, "to_ase") else atoms, "Cu polycrystal")
        grains = window.show_grains()
        grains.compute()
        grains.colour()
        grains.close()
        window.ribbon.select_tab("Analyze")
        save(window, "grains")

    if wanted("palette"):
        from lumacryst.gui.palette import CommandPalette

        window.open_example("cluster")
        window.ribbon.select_tab("Home")
        palette = CommandPalette(window)
        palette.show()
        palette.query.setText("slab")
        settle()
        palette.move(window.geometry().center() - palette.rect().center())
        settle()
        shot = window.grab()
        from PySide6.QtGui import QPainter

        painter = QPainter(shot)
        painter.drawPixmap(palette.geometry().topLeft() - window.geometry().topLeft(),
                           palette.grab())  # fmt: skip
        painter.end()
        palette.close()
        if shot.width() > WIDTH:
            shot = shot.scaledToWidth(WIDTH, Qt.TransformationMode.SmoothTransformation)
        shot.save(str(OUT / "find_tool.png"))
        print("wrote find_tool.png")

    if wanted("faults"):
        from ase.build import bulk

        open_atoms(bulk("Cu", "fcc", a=3.61, cubic=True), "Cu")
        w = window.show_stacking_faults()
        w.points.setValue(25)
        w.compute_now()
        w.resize(1200, 640)
        save(w, "stacking_faults")
        w.close()

    if wanted("steps"):
        from lumacryst.builders.stepped import build_stepped, stepped_miller

        slab = build_stepped("Pt", stepped_miller("111x100", 5), thickness=8, repeat=(3, 1))
        open_atoms(slab, "Pt step")
        w = window.show_step_paths()
        w.images.setValue(5)
        w.compute()
        w.wait() if hasattr(w, "wait") else None
        w.resize(1200, 640)
        save(w, "step_paths")
        w.close()

    if wanted("phonons"):
        from ase.build import bulk

        open_atoms(bulk("Cu", "fcc", a=3.61), "Cu")
        w = window.show_phonons()
        w.compute_here()
        w.resize(1200, 640)
        save(w, "phonons")
        w.close()

    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
