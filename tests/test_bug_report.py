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


def test_feature_request_fields_match_the_form():
    """Q05: the feature-request URL and feature_request.yml must agree."""
    form = yaml.safe_load((ROOT / ".github" / "ISSUE_TEMPLATE" / br.FEATURE_TEMPLATE).read_text())
    ids = {item.get("id") for item in form["body"] if "id" in item}
    for field in (br.FIELD_PROBLEM, br.FIELD_PROPOSAL, br.FIELD_REFERENCES, br.FIELD_CONTACT):
        assert field in ids


def test_feature_request_is_prefilled_and_carries_nothing_private():
    r = br.build_feature_request(
        title="[Feature]: Nanowires",
        problem="Cut a wire along [110] from /home/someone/work/cu.cif",
        proposal="A dialog with a cross-section",
        references="OVITO does this",
    )
    q = _query(r.url)
    assert q["template"] == br.FEATURE_TEMPLATE and q["labels"] == "enhancement"
    assert q[br.FIELD_PROPOSAL].startswith("A dialog")
    assert "/home/someone" not in r.url  # the home folder is redacted, as in a bug report
    assert r.overflow is None
    assert "system" not in q and "logs" not in q  # nothing about the machine goes along


def test_a_very_long_request_still_fits_the_url():
    r = br.build_feature_request(problem="p" * 4000, proposal="q" * 4000, references="r" * 4000)
    assert len(r.url) <= br.MAX_URL_LENGTH
    # what did not fit is carried out for the clipboard, longest field last
    assert r.overflow and "q" * 100 in r.overflow and "r" * 100 in r.overflow
