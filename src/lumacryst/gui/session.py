"""One document tab (A08): everything the main window shows for one structure.

The main window keeps the active tab's state in its own attributes (``document``,
``style_``, ``selection`` …), so the rest of the GUI code works on "the current
structure" as before; switching tabs stores those attributes into the old
``Session`` and loads them from the new one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lumacryst.pipeline.document import Document
from lumacryst.visual.build import Style


@dataclass(eq=False)
class Session:
    document: Document | None
    title: str
    style: Style = field(default_factory=Style)
    project_path: Path | None = None
    selection: set[int] = field(default_factory=set)
    #: The user closed the Identify panel on this tab: it stays closed when the tab
    #: comes back (owner, 21 Dec), until Identify is chosen again.
    identify_closed: bool = False
    selection_order: list[int] = field(default_factory=list)
    hidden: set[int] = field(default_factory=set)
    clean: tuple | None = None  # (pipeline state, style) when last saved or opened
    camera: dict[str, Any] | None = None
    ribbon_tab: str | None = None
    layout: str = "single"  # one, two or four views (G09): each tab has its own
    #: The style this tab would have had, when it was opened space-filling for its size.
    solid_from: str | None = None
    #: (camera state, projection) of each pane of a split view, and the active pane
    panes: list = field(default_factory=list)
    active_pane: int = 0
    used: set[str] = field(default_factory=set)  # features used, for citations (O08)
    #: Named states of this tab (O09). Per tab, because a snapshot of one
    #: structure means nothing in another.
    snapshots: Any = None

    @property
    def is_modified(self) -> bool:
        if self.document is None:
            return False
        return self.clean != (self.document.state, self.style)

    @property
    def name(self) -> str:
        return self.project_path.name if self.project_path else self.title
