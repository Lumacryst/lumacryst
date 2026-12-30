"""Reading a large file from slow, far-away storage (A05, A09).

A 2.6 GB trajectory on an HPC mount read at about 2.9 MB/s, where OVITO managed
about 130 MB/s from the same directory. Locally the same code indexes 2.8 GB in
1.3 s, so the parser was never the problem: the difference is **round trips**.

A read from a network filesystem costs one request and one wait. Asking for 8 MiB at
a time and waiting for each answer before asking for the next means the link is idle
for most of the time — throughput is then the block size divided by the latency,
whatever the bandwidth is. On a mount 40 ms away, 8 MiB per round trip comes out near
200 MB/s in theory, but a filesystem that splits a request into many smaller ones
(NFS ``rsize``, sshfs's default 128 KiB) turns one wait into dozens, and a few
megabytes a second is exactly what that looks like.

The fix is to have several reads outstanding at once. On Unix ``os.pread`` reads at
an absolute offset without moving the file position and releases the interpreter lock
while it waits, so a handful of threads can keep the link busy. Windows has no
``pread``, so each thread gets a handle of its own and seeks in it — the same effect,
one more file descriptor per worker. Nothing else about the indexer changes: it still
asks for one block at a time, in order, and this class has usually fetched the next
few already.

On local storage this costs nothing measurable — the kernel's own readahead is
already doing the same job — so there is no need to detect what kind of filesystem a
file is on, which cannot be done portably anyway.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor

log = logging.getLogger(__name__)

#: Whether this platform can read at an offset without moving the file position.
#: Windows cannot, and gets a handle per thread instead.
HAS_PREAD = hasattr(os, "pread")
#: Windows opens a descriptor in text mode unless told otherwise, which translates
#: line endings and stops at the first 0x1a byte — it would quietly truncate any
#: binary file. ``O_BINARY`` does not exist elsewhere, where there is nothing to turn
#: off. (This cost a CI run to find: a file of 0..255 came back ending at 0x19.)
BINARY = os.O_RDONLY | getattr(os, "O_BINARY", 0)

#: Blocks to keep in flight ahead of the one being read. Four is enough to hide a
#: round trip on the mounts this was measured on; more costs memory for no gain.
WORKERS = 4
#: How many blocks may be held in memory at once (fetched but not yet consumed).
QUEUE = 8
#: Files smaller than this are read in one go, where prefetching cannot help.
MIN_SIZE = 16 << 20
#: Storage that delivers the first block faster than this (MB/s) is reading from a
#: disk or from the page cache, where threads only add overhead — measured: a cached
#: file reads at thousands of MB/s single-threaded and *slower* with four threads.
#: Below it, the time is going into waiting, which is what threads are for.
SLOW_READ = 60.0


class Prefetcher:
    """Blocks of a file, with the next few already on their way.

    Use it as a context manager, and ask for blocks at increasing offsets::

        with Prefetcher(path, chunk=8 << 20) as reader:
            block = reader.block_at(0)
            block = reader.block_at(len(block))

    Asking for an offset that was not predicted is not an error: the block is read
    straight away and the predictions start again from there.
    """

    def __init__(self, path, chunk: int, workers: int = WORKERS, queue: int = QUEUE,
                 reader=None, adaptive: bool = True, first: int | None = None) -> None:  # fmt: skip
        self.path = os.fspath(path)
        self.chunk = int(chunk)
        #: Size of the blocks within the first ``chunk`` bytes, when smaller blocks are
        #: wanted there: what waits for the start of the file then waits less.
        self.first = min(int(first), self.chunk) if first else self.chunk
        self.workers = max(1, int(workers))
        #: Start with one read at a time and only spread out if the first block comes
        #: back slowly. The first block is wanted anyway, so the measurement is free.
        self.adaptive = bool(adaptive) and self.workers > 1
        self.rate: float | None = None  # MB/s of the first block, once measured
        self.queue = max(1, int(queue))
        #: Only for the tests: a stand-in for :func:`os.pread`.
        self._read_at = reader
        self._fd: int | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._pending: dict[int, Future] = {}
        self._lock = threading.Lock()
        #: One handle per worker thread where there is no ``pread`` (Windows), since
        #: seeking in a shared handle from several threads would read the wrong bytes.
        self._local = threading.local()
        self._extra_fds: list[int] = []
        self.size = 0
        #: How many blocks were ready when they were asked for, and how many were not.
        self.hits = 0
        self.misses = 0

    # ------------------------------------------------------------------ lifetime
    def __enter__(self) -> Prefetcher:
        self.open()
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def open(self) -> None:
        if self._fd is not None:
            return
        self._fd = os.open(self.path, BINARY)
        self.size = os.fstat(self._fd).st_size
        if self.workers > 1 and not self.adaptive:
            self._start_pool()

    def _start_pool(self) -> None:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="lumacryst-read"
            )

    def _decide(self, read: int, seconds: float) -> None:
        """Measure the first block and spread the reads out only if it was slow."""
        self.adaptive = False
        self.rate = (read / 1e6 / seconds) if seconds > 0 else float("inf")
        if self.rate < SLOW_READ:
            log.info(
                "%s: first block at %.1f MB/s; reading with %d threads from here (A09)",
                os.path.basename(self.path), self.rate, self.workers,
            )  # fmt: skip
            self._start_pool()

    def _thread_fd(self) -> int:
        """A file descriptor this thread may seek in."""
        fd = getattr(self._local, "fd", None)
        if fd is None:
            fd = os.open(self.path, BINARY)
            self._local.fd = fd
            with self._lock:
                self._extra_fds.append(fd)
        return fd

    def close(self) -> None:
        pool, self._pool = self._pool, None
        with self._lock:
            pending, self._pending = self._pending, {}
        for future in pending.values():
            future.cancel()
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        with self._lock:
            extra, self._extra_fds = self._extra_fds, []
        for fd in extra:
            with contextlib.suppress(OSError):  # already gone
                os.close(fd)
        self._local = threading.local()

    # ------------------------------------------------------------------ reading
    def _size_at(self, offset: int) -> int:
        """How long the block beginning at ``offset`` is."""
        return self.first if offset < self.chunk else self.chunk

    def _read(self, offset: int) -> bytes:
        """One whole block, read now, on whichever thread asks.

        A read may come back short — on a network filesystem it often does — so this
        asks again until it has the block or reaches the end of the file. Without that
        a block would silently shrink and the indexer would mistake it for the end.
        """
        out = bytearray()
        chunk = self._size_at(offset)
        while len(out) < chunk:
            want = chunk - len(out)
            at = offset + len(out)
            if at >= self.size:
                break
            got = self._read_once(at, want)
            if not got:
                break
            out += got
        return bytes(out)

    def _read_once(self, offset: int, size: int) -> bytes:
        if self._read_at is not None:  # the tests' stand-in for the real read
            return self._read_at(self._fd, size, offset)
        if HAS_PREAD:
            return os.pread(self._fd, size, offset)
        fd = self._thread_fd()  # Windows: this thread's own handle, so seeking is safe
        os.lseek(fd, offset, os.SEEK_SET)
        return os.read(fd, size)

    def block_at(self, offset: int) -> bytes:
        """The block beginning at ``offset``; empty at or past the end of the file."""
        if self._fd is None:
            self.open()
        offset = int(offset)
        if offset >= self.size:
            return b""
        with self._lock:
            future = self._pending.pop(offset, None)
        if future is None:
            self.misses += 1
            if self.adaptive:
                import time

                start = time.perf_counter()
                block = self._read(offset)
                self._decide(len(block), time.perf_counter() - start)
                self._ask_ahead(offset + max(len(block), 1))
                return block
            block = self._read(offset)
        else:
            self.hits += 1
            block = future.result()
        self._ask_ahead(offset + max(len(block), 1))
        return block

    def _ask_ahead(self, offset: int) -> None:
        """Start reading the blocks that will probably be wanted next."""
        if self._pool is None:
            return
        with self._lock:
            # anything behind us will not be asked for again
            for at in [a for a in self._pending if a < offset]:
                self._pending.pop(at).cancel()
            room = self.queue - len(self._pending)
            wanted = []
            at = offset
            while len(wanted) < room and at < self.size:
                if at not in self._pending:
                    wanted.append(at)
                at += self._size_at(at)
            for at in wanted:
                self._pending[at] = self._pool.submit(self._read, at)

    @property
    def parallel(self) -> bool:
        """Whether reads are actually being spread over threads."""
        return self._pool is not None

    def report(self) -> str:
        """How well the guessing went, for the log."""
        total = self.hits + self.misses
        share = 100.0 * self.hits / total if total else 0.0
        measured = f", first block {self.rate:.0f} MB/s" if self.rate is not None else ""
        threads = f"{self.workers} threads" if self.parallel else "one read at a time"
        return f"{total} blocks, {share:.0f}% ready when asked for ({threads}{measured})"


def blocks(path, chunk: int, workers: int = WORKERS):
    """Every block of a file in order, with reads overlapped. For whole-file passes."""
    with Prefetcher(path, chunk=chunk, workers=workers) as reader:
        offset = 0
        while True:
            block = reader.block_at(offset)
            if not block:
                return
            yield offset, block
            offset += len(block)


def worth_prefetching(size: int, workers: int = WORKERS) -> bool:
    """Whether a file of this size is worth reading with several threads."""
    return bool(workers > 1 and size >= MIN_SIZE)


# --------------------------------------------------------------------- measuring
#: Block sizes and thread counts a measurement tries, unless told otherwise.
TRY_BLOCKS = (1 << 20, 4 << 20, 8 << 20, 16 << 20)
TRY_WORKERS = (1, 2, 4, 8, 16)
#: How much of the file each measurement reads, at most.
SAMPLE = 256 << 20


def measure(path, chunk: int, workers: int, limit: int = SAMPLE) -> dict:
    """Read up to ``limit`` bytes of a file and report how fast it went.

    The thread count is used as given — a measurement that decided for itself would
    measure the decision, not the storage.
    """
    import time

    read = 0
    with Prefetcher(path, chunk=chunk, workers=workers, adaptive=False) as reader:
        start = time.perf_counter()
        offset = 0
        while read < limit:
            block = reader.block_at(offset)
            if not block:
                break
            read += len(block)
            offset += len(block)
        spent = time.perf_counter() - start
        ready = reader.hits
        asked = reader.hits + reader.misses
    return {
        "chunk": int(chunk),
        "workers": int(workers),
        "bytes": int(read),
        "seconds": float(spent),
        "mb_per_s": (read / 1e6 / spent) if spent > 0 else 0.0,
        "ready": f"{100.0 * ready / asked:.0f}%" if asked else "-",
    }


def survey(path, blocks=TRY_BLOCKS, workers=TRY_WORKERS, limit: int = SAMPLE) -> list[dict]:
    """Measure a file over a grid of block sizes and thread counts (A09).

    What this answers is whether the storage a file sits on rewards having several
    reads in flight. Local disks do not care; a far-away mount can be ten times
    faster. Each run reads the beginning of the file again, so the page cache
    flatters later rows — the numbers to trust are the *relative* ones within one run,
    and a cold first row.
    """
    out = []
    for chunk in blocks:
        for n in workers:
            out.append(measure(path, chunk, n, limit))
    return out


def best(rows: list[dict]) -> dict | None:
    """The fastest row of a survey."""
    return max(rows, key=lambda r: r["mb_per_s"]) if rows else None
