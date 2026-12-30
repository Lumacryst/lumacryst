"""Files on a network drive (A05, A09): read once, off the window's thread, and kept
as a copy on this computer (owner, 29 Dec: a grain boundary opened from the network
stuttered; the same file on the desktop opened in under a second)."""

import os
import time

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from lumacryst.core import storage
from lumacryst.io import local_copy
from lumacryst.io import trajectory as tr


@pytest.fixture
def share(tmp_path, monkeypatch):
    """A folder that counts as a network drive, and an empty cache of copies."""
    folder = tmp_path / "share"
    folder.mkdir()
    monkeypatch.setenv("LUMACRYST_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(storage, "is_remote", lambda p: str(p).startswith(str(folder)))
    monkeypatch.setattr(local_copy, "SMALLEST", 1)
    return folder


def run_of(folder, frames=6, n=4, name="run.xyz"):
    atoms = bulk("Cu", cubic=True) * (n, n, n)
    images = []
    for k in range(frames):
        image = atoms.copy()
        image.positions += 0.01 * k
        images.append(image)
    path = folder / name
    write(path, images, format="extxyz")
    return path, images


def test_what_counts_as_a_network_drive():
    mounts = storage.parse_proc_mounts(
        "/dev/sda1 / ext4 rw 0 0\nme@hpc:/home /mnt/my\\040hpc fuse.sshfs rw 0 0\n"
        "nas:/x /data nfs4 rw 0 0\n/dev/sdb1 /data/scratch xfs rw 0 0\n"
        "lustre@o2ib:/l /lustre lustre rw 0 0\n/dev/sdc1 /usb fuseblk rw 0 0\n"
    )

    def far(path):
        return storage.is_remote_type(storage.type_at(path, mounts))

    assert far("/mnt/my hpc/gb.xyz") and far("/data/a/gb.xyz")
    assert not far("/home/me/gb.xyz") and not far("/data/scratch/gb.xyz")
    assert not far("/database/gb.xyz")  # not inside /data
    assert not far("/lustre/gb.xyz") and not far("/usb/gb.xyz")
    mac = storage.parse_mount("//me@nas/x on /Volumes/x (smbfs, nodev)\n/dev/d1 on / (apfs)\n")
    assert mac == [("/Volumes/x", "smbfs"), ("/", "apfs")]


def test_a_local_file_is_not_copied(tmp_path, monkeypatch):
    monkeypatch.setenv("LUMACRYST_CACHE_DIR", str(tmp_path / "cache"))
    path, _ = run_of(tmp_path)
    reader = tr.TrajectoryReader(path)
    assert reader.source == path and not local_copy.root().exists()


@pytest.mark.parametrize("background", [False, True])
def test_a_run_on_the_network_is_read_once_then_from_its_copy(share, background):
    path, images = run_of(share)
    reader = tr.TrajectoryReader(path, background=background)
    assert reader.wait_indexed(20)
    assert reader.source != path and reader.source.read_bytes() == path.read_bytes()
    assert not reader.slow
    for k, image in enumerate(images):
        assert np.allclose(reader[k].positions, image.positions, atol=1e-6)
    reader.close()
    assert local_copy.find(path) is not None  # kept for the next time
    again = tr.TrajectoryReader(path)
    assert again.source == local_copy.find(path) and len(again) == len(images)


def test_a_changed_file_is_read_again(share):
    path, _ = run_of(share)
    tr.TrajectoryReader(path).close()
    run_of(share, frames=3)
    os.utime(path, (time.time() + 5, time.time() + 5))
    assert local_copy.find(path) is None
    assert len(tr.TrajectoryReader(path)) == 3


def test_a_copy_cleared_away_falls_back_to_the_file(share):
    path, images = run_of(share)
    reader = tr.TrajectoryReader(path)
    reader._kept, reader._kept_end = [], 0
    reader.source.unlink()
    assert np.allclose(reader[4].positions, images[4].positions, atol=1e-6)


def test_frames_come_from_the_copy_while_it_is_written(share):
    path = share / "a.xyz"
    path.write_bytes(bytes(range(256)) * 8)
    spool = local_copy.Spool.start(path)
    assert spool.write(0, path.read_bytes()[:1000])
    assert spool.read(10, 20) == path.read_bytes()[10:20]
    assert spool.read(990, 1010) is None  # not all there yet
    assert spool.write(500, path.read_bytes()[500:1200]) and spool.end == 1200  # seen twice
    assert not spool.write(1500, b"x")  # a gap
    assert spool.finish() is None  # not whole: not kept
    spool.drop()
    assert local_copy.find(path) is None and not spool.part.exists()


def test_copies_can_be_switched_off_and_old_ones_go(share, monkeypatch):
    path, _ = run_of(share)
    tr.TrajectoryReader(path).close()
    folder = local_copy.find(path).parent
    monkeypatch.setattr(local_copy, "_in_use", set())
    old = time.time() - (local_copy.KEEP_DAYS + 1) * 86400
    os.utime(folder / "copy.json", (old, old))
    local_copy.prune()
    assert not folder.exists()
    monkeypatch.setattr(local_copy, "enabled", lambda: False)
    reader = tr.TrajectoryReader(path)
    assert reader.source == path and len(reader) == 6


def test_the_first_blocks_are_small_and_none_is_lost(tmp_path):
    from lumacryst.io.prefetch import Prefetcher

    data = np.random.default_rng(1).bytes(10_000)
    path = tmp_path / "x"
    path.write_bytes(data)
    with Prefetcher(path, chunk=3000, first=700, adaptive=False) as reader:
        at, sizes, seen = 0, [], b""
        while block := reader.block_at(at):
            at += len(block)
            sizes.append(len(block))
            seen += block
    assert seen == data and sizes[:4] == [700] * 4 and max(sizes) == 3000


def test_the_window_leaves_network_files_to_a_worker(share, monkeypatch):
    pytest.importorskip("PySide6")
    from lumacryst.core import recent
    from lumacryst.gui import loader
    from lumacryst.io import recovery
    from lumacryst.pipeline.document import Document

    path, _ = run_of(share)
    assert not loader.is_small(path)
    assert recent._exists(share / "not-looked-for.xyz")
    # the recovery copy points at the file instead of reading it all again
    saved = {}

    def save(target, *_args, embed):
        target.write_text("x")
        saved["e"] = embed

    monkeypatch.setattr("lumacryst.io.project.save", save)
    keeper = recovery.Autosave(share.parent / "recovery")
    keeper.save("1", Document.open(path).state, {}, "run")
    assert saved == {"e": False}
    keeper.close()


def test_labels_are_for_structures_they_can_be_drawn_on():
    from dataclasses import replace

    from lumacryst.commands.catalog import build_registry
    from lumacryst.commands.context import context_for
    from lumacryst.core.data import DataCollection, Structure
    from lumacryst.visual.build import Style, build_scene
    from lumacryst.visual.scene import LABEL_LIMIT

    small = DataCollection(structure=Structure.from_ase(bulk("Fe", cubic=True) * (3, 3, 3)))
    large = DataCollection(structure=Structure.from_ase(bulk("Fe", cubic=True) * (9, 9, 9)))
    assert len(large.structure) > LABEL_LIMIT
    command = build_registry()["view.labels"]
    command = replace(command, handler=lambda *_: None, planned=None)
    assert command.availability(context_for(small))[0]
    ok, why = command.availability(context_for(large))
    assert not ok and "1,000" in why
    # carried over from another tab, or ticked in Display Options: said, not drawn
    style = Style(show_labels=True, boundary=False)
    assert build_scene(small, style).labels
    scene = build_scene(large, style)
    assert not scene.labels and any("Labels" in w for w in scene.warnings)
