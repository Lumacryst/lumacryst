import json

from lumacryst.core import diagnostics as d


def test_package_versions_reports_missing_as_none():
    v = d.package_versions(("numpy", "definitely-not-a-real-package-xyz"))
    assert v["numpy"]
    assert v["definitely-not-a-real-package-xyz"] is None


def test_collect_without_gpu_and_format():
    info = d.collect(include_gpu=False)
    text = d.format_markdown(info)
    assert info.lumacryst_version in text
    assert "- Python:" in text
    assert "not probed" in text
    json.dumps(info.to_dict())  # serializable


def test_gpu_probe_never_raises():
    result = d.probe_gpu(timeout=60)
    assert isinstance(result, dict) and "ok" in result
    if result["ok"]:
        assert isinstance(result["adapters"], list)


def test_gpu_probe_timeout_is_reported():
    assert "timed out" in d.probe_gpu(timeout=0.001)["error"]


def test_hard_exit_returns_the_code():
    import subprocess
    import sys

    code = "from lumacryst.core.exit import hard_exit; print('bye', flush=True); hard_exit(7)"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 7 and p.stdout.strip() == "bye"
