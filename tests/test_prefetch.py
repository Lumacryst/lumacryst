"""Reading a large file from far-away storage (A05, A09).

There is no HPC mount in CI, so latency is simulated: a stand-in for ``os.pread``
that sleeps before answering is a faithful model of the thing that actually makes a
network filesystem slow, which is waiting rather than bandwidth. What the tests check
is that the reads overlap when waiting dominates and that nothing is spent when it
does not.
"""

from __future__ import annotations

import os
import time

import pytest

from lumacryst.io import prefetch


@pytest.fixture
def big(tmp_path):
    path = tmp_path / "run.bin"
    path.write_bytes(bytes(range(256)) * (1 << 14))  # 4 MiB, repeatable content
    return path


def _slow(path, delay: float):
    """A reader that waits before answering, like a mount a round trip away.

    It opens its own descriptor per call rather than using the one it is handed,
    which keeps it both thread-safe and portable: Windows has no ``pread``, so a
    shared descriptor would have to be seeked, and several threads seeking one
    descriptor read each other's bytes.
    """

    def read(_fd, size, offset):
        time.sleep(delay)
        return _read_block(path, size, offset)

    return read


def _read_block(path, size: int, offset: int) -> bytes:
    """One block, read the way the platform allows (Windows has no pread)."""
    fd = os.open(path, prefetch.BINARY)
    try:
        if prefetch.HAS_PREAD:
            return os.pread(fd, size, offset)
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, size)
    finally:
        os.close(fd)


def _read_all(reader) -> bytes:
    out = []
    offset = 0
    while True:
        block = reader.block_at(offset)
        if not block:
            return b"".join(out)
        out.append(block)
        offset += len(block)


# ------------------------------------------------------------------ correctness
def test_the_bytes_are_the_file(big) -> None:
    for workers in (1, 4):
        with prefetch.Prefetcher(big, chunk=1 << 16, workers=workers) as reader:
            assert _read_all(reader) == big.read_bytes(), workers


def test_tiny_blocks_and_odd_sizes_still_add_up(big) -> None:
    with prefetch.Prefetcher(big, chunk=1000, workers=3) as reader:
        assert _read_all(reader) == big.read_bytes()


def test_reading_past_the_end_gives_nothing(big) -> None:
    with prefetch.Prefetcher(big, chunk=1 << 16, workers=2) as reader:
        assert reader.block_at(big.stat().st_size) == b""
        assert reader.block_at(big.stat().st_size + 10_000) == b""


def test_jumping_about_is_allowed(big) -> None:
    """The indexer reads in order, but a skipped frame must not break the guessing."""
    with prefetch.Prefetcher(big, chunk=1 << 16, workers=4) as reader:
        first = reader.block_at(0)
        far = reader.block_at(1 << 20)
        back = reader.block_at(0)
        assert first == back
        assert far == _read_block(big, 1 << 16, 1 << 20)


def test_blocks_helper_walks_the_whole_file(big) -> None:
    pieces = list(prefetch.blocks(big, chunk=1 << 16, workers=4))
    assert b"".join(block for _, block in pieces) == big.read_bytes()
    assert [offset for offset, _ in pieces] == [k << 16 for k in range(len(pieces))]


# ------------------------------------------------------------------ the overlap
def test_waiting_is_overlapped_when_it_dominates(big) -> None:
    delay = 0.03  # well above Windows' 15.6 ms sleep granularity
    chunk = 1 << 18  # 16 blocks
    serial = prefetch.Prefetcher(big, chunk=chunk, workers=1, reader=_slow(big, delay))
    serial.open()
    start = time.perf_counter()
    _read_all(serial)
    one = time.perf_counter() - start
    serial.close()

    parallel = prefetch.Prefetcher(
        big, chunk=chunk, workers=4, reader=_slow(big, delay), adaptive=False
    )
    parallel.open()
    start = time.perf_counter()
    _read_all(parallel)
    many = time.perf_counter() - start
    hits = parallel.hits
    parallel.close()

    assert many < one / 2, f"four threads took {many:.3f}s against {one:.3f}s"
    assert hits > 0, "nothing was fetched ahead"


def test_most_blocks_are_ready_when_asked_for(big) -> None:
    reader = prefetch.Prefetcher(
        big, chunk=1 << 18, workers=4, reader=_slow(big, 0.005), adaptive=False
    )
    reader.open()
    _read_all(reader)
    total = reader.hits + reader.misses
    reader.close()
    assert reader.hits / total > 0.5


# ------------------------------------------------------------------ the decision
def test_the_decision_is_made_on_the_measurement(big) -> None:
    """The rule itself, with the numbers fed in: how fast a CI disk happens to be is
    not something to assert on."""
    quick = prefetch.Prefetcher(big, chunk=1 << 16, workers=4)
    quick.open()
    quick._decide(read=100 << 20, seconds=0.1)  # 1000 MB/s
    assert quick.rate is not None and quick.rate > prefetch.SLOW_READ
    assert not quick.parallel, "fast storage must not pay for threads"
    quick.close()

    slow = prefetch.Prefetcher(big, chunk=1 << 16, workers=4)
    slow.open()
    slow._decide(read=1 << 20, seconds=1.0)  # ~1 MB/s, an HPC mount
    assert slow.parallel, "slow storage must spread the reads out"
    slow.close()


def test_a_measurement_is_always_taken(big) -> None:
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=4)
    reader.open()
    _read_all(reader)
    assert reader.rate is not None, "the first block was never timed"
    assert not reader.adaptive, "the decision should have been made and settled"
    reader.close()


def test_slow_storage_turns_the_threads_on(big) -> None:
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=4, reader=_slow(big, 0.02))
    reader.open()
    _read_all(reader)
    assert reader.parallel, "a slow first block should have switched them on"
    assert reader.rate is not None and reader.rate < prefetch.SLOW_READ
    assert "threads" in reader.report()
    reader.close()


def test_the_first_block_is_not_wasted_on_the_measurement(big) -> None:
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=4, reader=_slow(big, 0.02))
    reader.open()
    first = reader.block_at(0)
    reader.close()
    assert first == big.read_bytes()[: 1 << 16]


def test_one_worker_means_no_pool_at_all(big) -> None:
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=1)
    reader.open()
    _read_all(reader)
    assert not reader.parallel
    assert reader.hits == 0
    reader.close()


def test_closing_twice_and_without_opening_is_safe(big) -> None:
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=4)
    reader.close()
    reader.open()
    reader.close()
    reader.close()


def test_small_files_are_not_worth_it() -> None:
    assert not prefetch.worth_prefetching(1 << 10)
    assert not prefetch.worth_prefetching(prefetch.MIN_SIZE, workers=1)
    assert prefetch.worth_prefetching(prefetch.MIN_SIZE + 1, workers=4)


# ------------------------------------------------------------------ measuring
def test_a_survey_reports_a_row_per_combination(big) -> None:
    rows = prefetch.survey(big, blocks=(1 << 16, 1 << 18), workers=(1, 2), limit=1 << 20)
    assert len(rows) == 4
    for row in rows:
        assert row["bytes"] > 0
        assert row["mb_per_s"] > 0
        assert set(row) == {"chunk", "workers", "bytes", "seconds", "mb_per_s", "ready"}
    assert prefetch.best(rows) in rows
    assert prefetch.best([]) is None


def test_a_measurement_uses_the_threads_it_was_given(big) -> None:
    """Otherwise the survey would measure the adaptive decision, not the storage."""
    row = prefetch.measure(big, chunk=1 << 16, workers=4, limit=1 << 20)
    assert row["workers"] == 4
    assert row["ready"].endswith("%")


# ------------------------------------------------------------------ in the reader
def test_a_trajectory_reads_the_same_either_way(tmp_path) -> None:
    from ase.build import bulk
    from ase.io import write

    from lumacryst.io.trajectory import TrajectoryReader

    frames = []
    for k in range(5):
        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        atoms.positions += 0.02 * k
        frames.append(atoms)
    path = tmp_path / "run.extxyz"
    write(path, frames, format="extxyz")

    reader = TrajectoryReader(path)
    try:
        assert len(reader) == 5
        plain = [reader[k].get_positions().copy() for k in range(5)]
    finally:
        reader.close()

    # again with the prefetcher forced on, tiny blocks: the frames must be identical
    from lumacryst.io import prefetch as pf

    was = pf.MIN_SIZE
    pf.MIN_SIZE = 0
    try:
        again = TrajectoryReader(path)
        try:
            assert len(again) == 5
            for k in range(5):
                assert (again[k].get_positions() == plain[k]).all()
        finally:
            again.close()
    finally:
        pf.MIN_SIZE = was


def test_the_line_table_agrees_with_a_readline_loop(tmp_path) -> None:
    from lumacryst.io.trajectory import _line_table

    path = tmp_path / "lines.txt"
    path.write_text("one\ntwo\n\nfour\nno trailing newline")
    with open(path, "rb") as f:
        plain = _line_table(f)
    with prefetch.Prefetcher(path, chunk=3) as reader, open(path, "rb") as f:
        chunked = _line_table(f, reader)
    assert chunked == plain
    assert b"".join(text for _, text in plain) == path.read_bytes()


def test_the_worker_setting_is_read_and_bounded() -> None:
    from lumacryst.core import settings
    from lumacryst.io.trajectory import READ_WORKERS_SETTING, read_workers

    assert read_workers() == prefetch.WORKERS
    settings.set(READ_WORKERS_SETTING, 12)
    assert read_workers() == 12
    settings.set(READ_WORKERS_SETTING, 0)
    assert read_workers() == 1, "one read at a time is the floor, not none"
    settings.set(READ_WORKERS_SETTING, 9999)
    assert read_workers() == 32, "and there is a ceiling"
    settings.set(READ_WORKERS_SETTING, "lots")
    assert read_workers() == prefetch.WORKERS, "rubbish falls back to the default"


# ------------------------------------------------------------------ portability
def test_the_windows_path_reads_the_same_bytes(big, monkeypatch) -> None:
    """Windows has no os.pread, so each thread seeks in a handle of its own."""
    monkeypatch.setattr(prefetch, "HAS_PREAD", False)
    with prefetch.Prefetcher(big, chunk=1 << 16, workers=4, adaptive=False) as reader:
        assert _read_all(reader) == big.read_bytes()


def test_per_thread_handles_are_closed(big, monkeypatch) -> None:
    monkeypatch.setattr(prefetch, "HAS_PREAD", False)
    reader = prefetch.Prefetcher(big, chunk=1 << 16, workers=3, adaptive=False)
    reader.open()
    _read_all(reader)
    opened = list(reader._extra_fds)
    assert opened, "no extra handles were opened"
    reader.close()
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_a_short_read_is_finished_not_mistaken_for_the_end(big) -> None:
    """Network filesystems answer short all the time; a shrunken block would look
    like the end of the file to the indexer."""

    def dribble(_fd, size, offset):
        return _read_block(big, min(size, 97), offset)  # never a whole block

    reader = prefetch.Prefetcher(big, chunk=1 << 13, workers=1, reader=dribble)
    reader.open()
    blocks = []
    offset = 0
    while True:
        block = reader.block_at(offset)
        if not block:
            break
        blocks.append(block)
        offset += len(block)
    reader.close()
    assert b"".join(blocks) == big.read_bytes()
    assert len(blocks[0]) == 1 << 13, "the first block was not completed"
