"""Structures in a Jupyter notebook (O06).

    from lumacryst.jupyter import view
    view(atoms)                      # an ASE Atoms, a pymatgen Structure, or a file
    view("POSCAR", mode="space-filling", repeat=(2, 2, 1), height=500)

The cell shows the structure, to turn with the mouse and zoom with the wheel. It is
the same self-contained page as Home → Web Page (G18), put in a frame: no widget
extension to install, nothing fetched from the network, and it still turns in a
notebook saved as HTML or opened on another machine. It is a view only: selecting
and editing happen in the app (``lumacryst file``) or in Python.

``view(...)`` returns a :class:`StructureView`; ``.save("page.html")`` writes the
page, ``.html`` is the page as text and ``.data`` what was drawn.
"""

from __future__ import annotations

import html as _html
from dataclasses import fields
from pathlib import Path

__all__ = ["StructureView", "view"]


class StructureView:
    """One structure as an interactive picture for a notebook cell."""

    def __init__(self, data, style, title: str, caption: str, width, height: int):
        self.data = data
        self.style = style
        self.title = title
        self.caption = caption
        self.width = width
        self.height = int(height)
        self._page: str | None = None

    @property
    def html(self) -> str:
        """The whole page, self-contained."""
        if self._page is None:
            from lumacryst.render.export.web import page
            from lumacryst.visual.build import build_scene

            scene = build_scene(self.data, self.style)
            self._page = page(scene, self.title or "Structure", self.caption)[0]
        return self._page

    def save(self, path) -> Path:
        path = Path(path)
        path.write_text(self.html, encoding="utf-8")
        return path

    def _frame(self) -> str:
        width = f"{self.width}px" if isinstance(self.width, int | float) else str(self.width)
        return (f'<iframe srcdoc="{_html.escape(self.html, quote=True)}" '
                f'style="width:{_html.escape(width)};height:{self.height}px;border:0" '
                f'title="{_html.escape(self.title or "Structure", quote=True)}" '
                'sandbox="allow-scripts"></iframe>')  # fmt: skip

    def _repr_html_(self) -> str:
        try:
            return self._frame()
        except Exception as e:  # a notebook cell should say what went wrong, not a traceback
            return f"<pre>{_html.escape(str(e))}</pre>"

    def __repr__(self) -> str:
        s = self.data.structure
        return f"<StructureView of {s.formula if hasattr(s, 'formula') else len(s)} atoms>"


def _data(obj):
    from lumacryst.core.data import DataCollection, Structure

    if isinstance(obj, str | Path):
        from lumacryst.io.readers import read_structure

        return read_structure(obj)
    if isinstance(obj, DataCollection):
        data = obj
    elif hasattr(obj, "data") and isinstance(getattr(obj, "data", None), DataCollection):
        data = obj.data  # a Document
    else:
        if isinstance(obj, Structure):
            atoms = obj.to_ase()
        elif hasattr(obj, "get_positions"):  # ase.Atoms
            atoms = obj
        elif hasattr(obj, "lattice") and hasattr(obj, "species"):  # pymatgen Structure
            atoms = Structure.from_pymatgen(obj).to_ase()
        elif hasattr(obj, "cart_coords") and hasattr(obj, "species"):  # pymatgen Molecule
            from ase import Atoms

            atoms = Atoms([str(sp.symbol) for sp in obj.species], positions=obj.cart_coords)
        else:
            raise TypeError(f"cannot show a {type(obj).__name__}: give an ASE Atoms, a "
                            "pymatgen structure, or the path of a file")  # fmt: skip
        from lumacryst.analysis.bonding import detect_bonds

        structure = Structure.from_ase(atoms)
        data = DataCollection(structure=structure, bonds=detect_bonds(structure))
    if data.structure is None:
        raise ValueError("there is no structure in that")
    return data


def view(obj, style=None, *, width="100%", height: int = 420, title: str = "",
         caption: str = "", **settings) -> StructureView:  # fmt: skip
    """Show ``obj`` in the notebook. ``settings`` are fields of the drawing style, the
    ones the app's View tab sets: ``mode`` ("ball-and-stick", "space-filling", "stick",
    "wireframe", "polyhedral"), ``color_scheme``, ``repeat``, ``show_cell``,
    ``show_bonds``, ``background`` and so on."""
    from dataclasses import replace

    from lumacryst.visual.build import Style

    data = _data(obj)
    style = style or Style()
    if settings:
        known = {f.name for f in fields(Style)}
        unknown = sorted(set(settings) - known)
        if unknown:
            import difflib

            near = difflib.get_close_matches(unknown[0], known, 1)
            hint = f" (did you mean {near[0]!r}?)" if near else ""
            raise TypeError(f"{unknown[0]!r} is not a drawing setting{hint}")
        style = replace(style, **settings)
    return StructureView(data, style, title, caption, width, height)
