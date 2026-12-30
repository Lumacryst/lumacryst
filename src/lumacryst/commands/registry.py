"""Command registry (architecture §7).

Every user action is a :class:`Command`. Menus, the ribbon toolbar, keyboard
shortcuts and (later) the command palette and scripting all use the same
registry, so each action is implemented once. Commands are plain data and
importable without Qt; the GUI binds handlers to them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from lumacryst.commands.context import Context

#: Ribbon tabs, in display order.
TABS = ("Home", "View", "Build", "Surface", "Analyze", "Electronic", "Dynamics", "Render")

#: A requirement returns ``None`` when satisfied, otherwise the reason shown to the user.
Requirement = Callable[[Context], str | None]


@dataclass
class Command:
    id: str
    title: str
    tab: str
    group: str
    icon: str | None = None
    shortcut: str | None = None
    tooltip: str = ""
    requires: tuple[Requirement, ...] = ()
    checkable: bool = False
    #: Commands in the same exclusive group behave like radio buttons.
    exclusive: str | None = None
    #: Feature ID from the inventory when the command is not implemented yet.
    planned: str | None = None
    #: "large" (big icon) or "small" (stacked three per column in the ribbon).
    size: str = "large"
    handler: Callable[..., object] | None = field(default=None, repr=False)

    def availability(self, ctx: Context) -> tuple[bool, str]:
        """(enabled, reason). The reason explains a disabled command.

        A tool that is not built yet stays visible in its place — so the ribbon shows
        where it will be — but is disabled, with the feature it belongs to in the
        reason. Clicking a tool should always do something, so nothing that cannot
        act is left clickable.
        """
        if self.handler is None:
            if self.planned:
                return False, f"Coming in a future version (feature {self.planned})."
            return False, "Not available."
        for req in self.requires:
            reason = req(ctx)
            if reason:
                return False, reason
        return True, ""


#: Tools added by plugins (O04): (command, handler). The window registers and binds
#: them after the standard catalogue, so a plugin's tool behaves like any other —
#: same context rules, same palette, same shortcut handling.
PLUGIN_COMMANDS: list[tuple] = []
#: Dock panels added by plugins: name -> make(window) -> QDockWidget.
PLUGIN_PANELS: dict[str, object] = {}


class CommandRegistry:
    def __init__(self):
        self._commands: dict[str, Command] = {}

    def register(self, cmd: Command) -> Command:
        if cmd.id in self._commands:
            raise ValueError(f"duplicate command id {cmd.id!r}")
        if cmd.tab not in TABS:
            raise ValueError(f"unknown tab {cmd.tab!r} for {cmd.id!r}")
        self._commands[cmd.id] = cmd
        return cmd

    def bind(self, command_id: str, handler: Callable[..., object]) -> Command:
        cmd = self[command_id]
        cmd.handler = handler
        cmd.planned = None
        return cmd

    def __getitem__(self, command_id: str) -> Command:
        return self._commands[command_id]

    def __contains__(self, command_id: str) -> bool:
        return command_id in self._commands

    def __iter__(self):
        return iter(self._commands.values())

    def __len__(self) -> int:
        return len(self._commands)

    def layout(self, include_planned: bool = True) -> dict[str, dict[str, list[Command]]]:
        """{tab: {group: [commands]}} in registration order, tabs in TABS order."""
        out: dict[str, dict[str, list[Command]]] = {t: {} for t in TABS}
        for cmd in self._commands.values():
            if cmd.planned and not include_planned:
                continue
            out[cmd.tab].setdefault(cmd.group, []).append(cmd)
        return {t: groups for t, groups in out.items() if groups}

    def availability(self, ctx: Context) -> dict[str, tuple[bool, str]]:
        return {cid: cmd.availability(ctx) for cid, cmd in self._commands.items()}


# --- requirement helpers ---------------------------------------------------------


def needs_structure(ctx: Context) -> str | None:
    return None if ctx.has_structure else "Open or build a structure first."


def needs_cell(ctx: Context) -> str | None:
    return needs_structure(ctx) or (None if ctx.has_cell else "Needs a unit cell.")


def needs_kind(*kinds: str) -> Requirement:
    names = " or ".join(kinds)

    def req(ctx: Context) -> str | None:
        if not ctx.has_structure:
            return f"Open or build a {names} first."
        if ctx.kind in kinds:
            return None
        return f"Needs a {names}; the current structure looks like a {ctx.kind}."

    return req


def needs_trajectory(ctx: Context) -> str | None:
    return None if ctx.n_frames > 1 else "Open a trajectory (more than one frame) first."


def needs_disorder(ctx: Context) -> str | None:
    return None if ctx.has_disorder else "This structure has no partly occupied or mixed sites."


def needs_volumetric(ctx: Context) -> str | None:
    return None if ctx.has_volumetric else "Open volumetric data (CHGCAR, LOCPOT, cube, ...) first."


def needs_electronic(ctx: Context) -> str | None:
    return None if ctx.has_electronic else "Open DFT output (vasprun.xml, DOSCAR, ...) first."


def needs_magnetism(ctx: Context) -> str | None:
    return (
        None
        if ctx.has_magnetism
        else ("Open a spin-polarised OUTCAR (or a vasprun.xml with its OUTCAR) first.")
    )


def at_most_atoms(limit: int, what: str) -> Requirement:
    """For what takes one object an atom and would hold up the window past ``limit``."""

    def req(ctx: Context) -> str | None:
        if ctx.n_atoms <= limit:
            return None
        return f"{what}: up to {limit:,} atoms."

    return req


def needs_selection(n: int = 1) -> Requirement:
    def req(ctx: Context) -> str | None:
        if ctx.n_selected >= n:
            return None
        return f"Select at least {n} atom{'s' if n > 1 else ''} first."

    return req
