"""Checking for a newer release (O12), only when asked.

Two rules shape this module, and both come from the project's own conventions:

* **LumaCryst makes no network call the user did not ask for.** There is no check at
  startup, no timer, no "check daily" setting. :func:`check` runs when a person
  clicks Check for Updates, and that is the only caller.
* **Nothing is ever installed.** This reports a version and offers to open the
  release page in a browser. How the app was installed — pip, conda, an MSI, a
  distribution package — decides how it is updated, and guessing wrong would be worse
  than not helping.

The check asks GitHub's public releases API for the latest tag. No identifying
information is sent beyond what any HTTP request carries; nothing about the machine,
the structure or the session is included, which is the same promise the bug reporter
makes.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)

#: Where the releases are. The API is public and needs no key.
RELEASES_API = "https://api.github.com/repos/Lumacryst/lumacryst/releases/latest"
#: The page a person is sent to, which is also the fallback when the check fails.
RELEASES_PAGE = "https://github.com/Lumacryst/lumacryst/releases"
#: Seconds to wait before giving up. Short: this is a button, not a background task.
TIMEOUT = 6.0
#: Sent so GitHub can see what is asking, as its API asks of callers.
USER_AGENT = "LumaCryst update check"

_NUMBER = re.compile(r"\d+")


@dataclass(frozen=True)
class Release:
    """What the check found."""

    version: str
    url: str = RELEASES_PAGE
    notes: str = ""
    #: Empty when the check worked; otherwise why it did not.
    problem: str = ""

    @property
    def ok(self) -> bool:
        return not self.problem


def current_version() -> str:
    """The version of this LumaCryst."""
    import lumacryst

    return str(lumacryst.__version__)


def parse(version: str) -> tuple[int, ...]:
    """A version as numbers for comparing: "v0.4.1-beta" → (0, 4, 1).

    Anything that is not a number is ignored rather than guessed at, so a tag with a
    prefix or a suffix still compares sensibly against a plain one.
    """
    return tuple(int(n) for n in _NUMBER.findall(str(version))[:4])


def newer(found: str, than: str) -> bool:
    """Whether ``found`` is a later version than ``than``.

    Versions of different lengths compare by what they have: 0.4 is not newer than
    0.4.1, and 0.4.1 is newer than 0.4.
    """
    a, b = parse(found), parse(than)
    if not a or not b:
        return False
    width = max(len(a), len(b))
    a += (0,) * (width - len(a))
    b += (0,) * (width - len(b))
    return a > b


def fetch(url: str = RELEASES_API, timeout: float = TIMEOUT) -> dict:
    """Ask GitHub for the latest release. Raises on any network or decoding problem."""
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=timeout) as answer:
        return json.loads(answer.read().decode("utf-8"))


def check(get=None, timeout: float = TIMEOUT) -> Release:
    """Look for a newer release. **Only call this when a person asked for it.**

    ``get`` is for the tests: it stands in for :func:`fetch`, so nothing in the test
    suite touches the network.
    """
    getter = get or (lambda: fetch(timeout=timeout))
    try:
        payload = getter()
    except HTTPError as error:
        return Release(current_version(), problem=f"GitHub answered {error.code}")
    except URLError as error:
        return Release(current_version(), problem=f"could not reach GitHub ({error.reason})")
    except (TimeoutError, OSError) as error:
        return Release(current_version(), problem=f"could not reach GitHub ({error})")
    except (ValueError, json.JSONDecodeError) as error:
        return Release(current_version(), problem=f"could not read the answer ({error})")
    if not isinstance(payload, dict):
        return Release(current_version(), problem="GitHub sent something unexpected")
    tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
    if not tag:
        return Release(current_version(), problem="no release has been published yet")
    return Release(
        version=tag,
        url=str(payload.get("html_url") or RELEASES_PAGE),
        notes=str(payload.get("body") or "")[:2000],
    )


def describe(found: Release) -> str:
    """One sentence for the dialog, whichever way the check went."""
    now = current_version()
    if not found.ok:
        return f"The check did not get through: {found.problem}. You are running {now}."
    if newer(found.version, now):
        return f"{found.version} is out; you are running {now}."
    return f"You are running {now}, which is the latest release."
