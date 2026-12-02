from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

from lumacryst.support import bug_report as br

ROOT = Path(__file__).resolve().parents[1]


def _query(url: str) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def test_short_report_fits_in_url():
    r = br.build_bug_report(title="Crash", description="It broke", system_info="- OS: X")
    q = _query(r.url)
    assert r.url.startswith(br.REPO_URL + "/issues/new?")
    assert q["template"] == br.TEMPLATE
    assert q["title"] == "Crash"
    assert q[br.FIELD_DESCRIPTION] == "It broke"
    assert q[br.FIELD_SYSTEM_INFO] == "- OS: X"
    assert r.overflow is None


def test_long_logs_move_to_overflow():
    logs = "\n".join(f"line {i} " + "x" * 80 for i in range(400))
    r = br.build_bug_report(system_info="- OS: X", logs=logs)
    assert len(r.url) <= br.MAX_URL_LENGTH
    assert "clipboard" in _query(r.url)[br.FIELD_LOGS]
    assert r.overflow is not None and "line 399" in r.overflow


def test_everything_huge_is_truncated_but_kept_in_overflow():
    big = "\n".join("y" * 120 for _ in range(500))
    r = br.build_bug_report(description=big, steps=big, system_info=big, logs=big)
    assert len(r.url) <= br.MAX_URL_LENGTH
    assert r.overflow is not None
    assert r.overflow.count("y" * 120) >= 4 * 500  # nothing is lost


def test_home_directory_is_redacted():
    home = str(Path.home())
    r = br.build_bug_report(system_info=f"config at {home}/x", logs=f"{home}/y.log")
    q = _query(r.url)
    assert home not in q[br.FIELD_SYSTEM_INFO]
    assert "~/x" in q[br.FIELD_SYSTEM_INFO]


def test_url_fields_match_issue_form_ids():
    """The URL builder and .github/ISSUE_TEMPLATE/bug_report.yml must agree."""
    form = yaml.safe_load((ROOT / ".github" / "ISSUE_TEMPLATE" / br.TEMPLATE).read_text())
    ids = {item.get("id") for item in form["body"] if "id" in item}
    for field in (br.FIELD_DESCRIPTION, br.FIELD_STEPS, br.FIELD_SYSTEM_INFO, br.FIELD_LOGS):
        assert field in ids
