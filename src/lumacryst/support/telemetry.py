"""Opt-in anonymous crash reporting (Q06).

**Off by default, and off means nothing is sent, nothing is initialised and the
dependency is not even imported.** That is the whole design. A crash reporter that
is on unless you find the switch is not opt-in, whatever the dialog says.

When it is turned on, what leaves the machine is the exception, the traceback, the
versions of LumaCryst and its libraries, and the operating system — the same facts
the bug reporter (Q01) already shows you before you press send. What does not leave
is anything about the structure you were working on: no file names, no paths, no
compositions. A crystal structure before publication is somebody's unpublished
work, and a crash reporter is no place for it.

The local crash handler (Q02) is unaffected either way: the report written to disk
is always there, and this only decides whether a copy also goes to a server.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

#: The settings key. Absent means off, as does anything but True.
SETTING = "crash_reporting"
#: Where reports go when it is on. Empty here on purpose: this is a placeholder for
#: the project's own endpoint, and with no DSN nothing is ever sent, which is the
#: right behaviour for a build that has not been configured.
DSN = ""
#: Keys of the report that may be sent. Anything else is dropped rather than
#: filtered, so a field added later is not sent by accident.
ALLOWED = (
    "exception",
    "traceback",
    "lumacryst_version",
    "python_version",
    "platform",
    "libraries",
    "gpu",
)
#: Patterns scrubbed from anything that does go, in case a path reached a message.
#:
#: A home-rooted path goes in full, not just its user name: a directory can be as
#: telling as a file ("Grex/MoS2_vacancy_paper/run.py" names an unpublished
#: compound, a machine and a collaboration). Frames from site-packages and the
#: standard library are left alone, because those are the useful ones in a
#: traceback and carry nothing of the user's.
_USER_PATH = re.compile(
    r"(?:/home/|/Users/|[A-Za-z]:\\Users\\)[^\s'\"<>|]*",
    re.IGNORECASE,
)
_FILE = re.compile(r"\b[\w.-]+\.(cif|poscar|vasp|xyz|extxyz|traj|lumacryst|chgcar)\b", re.I)


@dataclass
class Consent:
    """Whether reports may be sent, and what that means."""

    enabled: bool = False
    configured: bool = False  # whether this build has anywhere to send to
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        if not self.enabled:
            return (
                "Crash reporting is off. Nothing is sent, and the reporting library "
                "is not even loaded. Crashes are still written to a local file, which "
                "Help → Report a Bug shows you before anything is shared."
            )
        if not self.configured:
            return (
                "Crash reporting is on, but this build has no address to send to, so "
                "nothing leaves this machine."
            )
        return (
            "Crash reporting is on. What is sent: the error, the traceback, and "
            "version and platform information. What is never sent: your structures, "
            "file names or paths."
        )


def enabled() -> bool:
    """Whether the user has turned it on. Absent means no."""
    from lumacryst.core import settings

    return settings.get(SETTING, False) is True


def set_enabled(on: bool) -> None:
    """Turn it on or off. Off takes effect for anything sent afterwards."""
    from lumacryst.core import settings

    settings.set(SETTING, bool(on))
    log.info("crash reporting %s", "enabled" if on else "disabled")


def consent() -> Consent:
    return Consent(enabled=enabled(), configured=bool(DSN))


def scrub(text: str) -> str:
    """Take the user out of a string: whole home-rooted paths, and structure names.

    What is kept is what a traceback is read for — the line numbers, the exception,
    and the frames inside installed libraries. What goes is every path under the
    user's home, in one piece, because the directories on the way to a file name
    the project as surely as the file does.
    """
    cleaned = _USER_PATH.sub("<user path>", str(text))
    return _FILE.sub("<file>", cleaned)


def prepare(report: dict) -> dict:
    """What may be sent, from a crash report: an allow-list, scrubbed.

    An allow-list rather than a deny-list, so a field someone adds to the crash
    report later is not sent until it is named here.
    """
    out = {}
    for key in ALLOWED:
        if key in report and report[key] is not None:
            value = report[key]
            out[key] = scrub(value) if isinstance(value, str) else value
    return out


def send(report: dict) -> bool:
    """Send one report, if the user said so and this build has somewhere to send.

    Returns whether anything was sent. Every refusal is silent in the log rather
    than a dialog: a crash is already a bad moment to interrupt.
    """
    if not enabled():
        return False
    if not DSN:
        log.debug("crash reporting is on but this build has no endpoint")
        return False
    try:
        import sentry_sdk
    except ImportError:
        log.info("crash reporting is on but sentry-sdk is not installed")
        return False
    try:
        sentry_sdk.init(dsn=DSN, send_default_pii=False, traces_sample_rate=0.0)
        sentry_sdk.capture_event({"message": "crash", "extra": prepare(report)})
        return True
    except Exception as e:
        log.warning("the crash report could not be sent: %s", e)
        return False
