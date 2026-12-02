import json
import logging

import numpy as np
import pytest

import lumacryst
from lumacryst.cli import main as cli_main
from lumacryst.cli.main import main
from lumacryst.core import logging as lc_logging


@pytest.fixture(autouse=True)
def _isolated_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(lc_logging, "log_dir", lambda: tmp_path)
    yield
    logger = logging.getLogger("lumacryst")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert lumacryst.__version__ in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv, files, safe",
    [
        ([], [], False),
        (["a.cif", "b.vasp"], ["a.cif", "b.vasp"], False),
        (["--safe-mode"], [], True),
    ],
)
def test_default_command_is_gui(monkeypatch, argv, files, safe):
    seen = {}

    def fake_gui(args):
        seen.update(files=args.files, safe=args.safe_mode)
        return 0

    monkeypatch.setattr(cli_main, "_cmd_gui", fake_gui)
    assert main(argv) == 0
    assert seen == {"files": files, "safe": safe}


def test_render_command(tmp_path, capsys):
    pytest.importorskip("pygfx")
    from ase.build import molecule
    from ase.io import write

    src = tmp_path / "ch4.xyz"
    write(src, molecule("CH4"))
    out = tmp_path / "ch4.png"
    try:
        code = main(["render", str(src), "-o", str(out), "--size", "320x240"])
    except Exception as e:  # no GPU adapter on this machine
        pytest.skip(f"rendering unavailable: {e}")
    assert code == 0 and out.stat().st_size > 1000


def test_render_pathtrace(tmp_path, capsys):
    pytest.importorskip("pygfx")
    if not _mitsuba_installed():
        pytest.skip("Mitsuba not installed")
    from ase.build import molecule
    from ase.io import write
    from PIL import Image

    src = tmp_path / "h2o.xyz"
    write(src, molecule("H2O"))
    out = tmp_path / "h2o.png"
    argv = ["render", str(src), "-o", str(out), "--size", "64x48", "--pathtrace", "--spp", "4"]
    assert main([*argv, "--transparent", "--lighting", "soft", "--material", "matte"]) == 0
    assert "4 spp" in capsys.readouterr().out
    img = np.asarray(Image.open(out))
    assert img.shape == (48, 64, 4) and img[0, 0, 3] == 0 and img[..., 3].max() == 255


def test_render_pathtrace_rejects_unknown_preset():
    with pytest.raises(SystemExit):
        main(["render", "x.cif", "--pathtrace", "--lighting", "disco"])


def test_render_isosurfaces(tmp_path, capsys):
    pytest.importorskip("pygfx")
    from ase.build import bulk
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.vasp.outputs import VolumetricData

    atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
    f = np.arange(16) / 16
    x, y, _z = np.meshgrid(f, f, f, indexing="ij")
    rho = 1 + np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    src = tmp_path / "CHGCAR"
    s = AseAtomsAdaptor.get_structure(atoms)
    VolumetricData(s, {"total": rho * atoms.get_volume()}).write_file(str(src))
    assert main(["render", str(src), "-o", str(tmp_path / "x.png"), "--iso-channel", "spin"]) == 1
    assert "choose from density" in capsys.readouterr().err
    out = tmp_path / "iso.png"
    try:
        code = main(["render", str(src), "-o", str(out), "--size", "160x120", "--iso-level", "1.5"])
    except Exception as e:  # no GPU adapter on this machine
        pytest.skip(f"rendering unavailable: {e}")
    assert code == 0 and out.stat().st_size > 1000


def test_render_rejects_bad_size(capsys):
    with pytest.raises(SystemExit):
        main(["render", "x.cif", "--size", "big"])


def test_info_json(capsys):
    assert main(["info", "--json", "--no-gpu"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["lumacryst_version"] == lumacryst.__version__


def test_report_bug_prints_link(capsys):
    assert main(["report-bug", "--no-gpu", "--no-open", "--title", "Test"]) == 0
    out = capsys.readouterr().out
    assert "https://github.com/Lumacryst/lumacryst/issues/new?" in out


def test_logs_are_written(tmp_path):
    path = lc_logging.setup_logging()
    logging.getLogger("lumacryst.test").info("hello log")
    for h in logging.getLogger("lumacryst").handlers:
        h.flush()
    assert path.parent == tmp_path
    assert any("hello log" in line for line in lc_logging.recent_log_lines())


def _mitsuba_installed() -> bool:
    """Checked without importing it: tests must not load Dr.Jit in-process."""
    import importlib.util

    return importlib.util.find_spec("mitsuba") is not None
