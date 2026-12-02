"""Build pre-filled GitHub bug reports.

LumaCryst never sends anything itself: we build a URL to the repository's
issue form, the user reviews it in their browser and decides whether to submit.
Field names must match the ``id`` values in ``.github/ISSUE_TEMPLATE/bug_report.yml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlencode

from lumacryst.core.paths import redact_home

REPO_URL = "https://github.com/Lumacryst/lumacryst"
TEMPLATE = "bug_report.yml"

#: Browsers and GitHub reject very long URLs; stay well below common limits.
MAX_URL_LENGTH = 7500

FIELD_DESCRIPTION = "description"
FIELD_STEPS = "steps"
FIELD_SYSTEM_INFO = "system-info"
FIELD_LOGS = "logs"

_TRUNCATION_NOTE = "\n…(truncated; the full text was copied to your clipboard)"


@dataclass
class BugReport:
    url: str
    #: Text that did not fit in the URL; the GUI copies it to the clipboard.
    overflow: str | None = None


def build_bug_report(
    title: str = "",
    description: str = "",
    steps: str = "",
    system_info: str = "",
    logs: str = "",
    repo_url: str = REPO_URL,
    max_length: int = MAX_URL_LENGTH,
) -> BugReport:
    """Return the issue-form URL, moving content that does not fit into ``overflow``."""
    system_info = redact_home(system_info)
    logs = redact_home(logs)

    def make(fields: dict[str, str]) -> str:
        params = {"template": TEMPLATE, "labels": "bug"}
        if title:
            params["title"] = title
        params.update({k: v for k, v in fields.items() if v})
        return f"{repo_url}/issues/new?{urlencode(params)}"

    fields = {
        FIELD_DESCRIPTION: description,
        FIELD_STEPS: steps,
        FIELD_SYSTEM_INFO: system_info,
        FIELD_LOGS: logs,
    }
    url = make(fields)
    if len(url) <= max_length:
        return BugReport(url)

    # 1) Drop logs from the URL; the user pastes them from the clipboard.
    overflow_parts = []
    if logs:
        overflow_parts.append(f"### Logs\n\n```\n{logs}\n```")
        fields[FIELD_LOGS] = "(Logs were copied to your clipboard. Please paste them here.)"
    url = make(fields)

    # 2) Still too long: truncate the largest remaining fields line by line.
    for key in (FIELD_SYSTEM_INFO, FIELD_STEPS, FIELD_DESCRIPTION):
        if len(url) <= max_length:
            break
        original = fields[key]
        if not original:
            continue
        lines = original.splitlines()
        while lines and len(url) > max_length:
            lines.pop()
            fields[key] = "\n".join(lines) + _TRUNCATION_NOTE
            url = make(fields)
        overflow_parts.insert(0, f"### {key}\n\n{original}")

    return BugReport(url, "\n\n".join(overflow_parts) or None)
