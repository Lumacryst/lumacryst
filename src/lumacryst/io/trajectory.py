"""Trajectories with random access to frames (A05).

Text trajectories are scanned once for the byte offset of every frame; a frame is then
read by seeking to it and parsing only that block with ASE, so a 10 GB file opens in
the time one pass over it takes and frame k costs the same as frame 0:

* XYZ / extended XYZ (``*.xyz``, ``*.extxyz``): an atom-count line starts each frame;
* VASP XDATCAR, constant or variable cell (the header is reused or read per frame);
* LAMMPS text dumps (``*.lammpstrj``, ``*.dump``, ``dump.*``): ``ITEM: TIMESTEP``.

ASE ``.traj`` files have random access already. Other multi-frame files ASE can read
are read whole once and kept in memory.

Recently used frames are cached. :meth:`TrajectoryReader.positions` reads a range of
frames into one array for analysis (RDF, MSD).
"""

from __future__ import annotations

import atexit
import contextlib
import importlib
import io
import logging
import re
import threading
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

from lumacryst.core.cancel import Cancelled

log = logging.getLogger(__name__)

TEXT_FORMATS = ("extxyz", "vasp-xdatcar", "lammps-dump-text")


#: How much of a file the indexers read at a time (bytes).
INDEX_CHUNK = 8 << 20
#: ... and at the start of a file on a network drive, where the first frame waits for it.
FIRST_CHUNK = 1 << 20
#: Setting: how many reads to keep in flight when indexing a large file (A05, A09).
#: 1 reads one block at a time, which is right for local storage and ruinous on a
#: far-away mount; see :mod:`lumacryst.io.prefetch`.
READ_WORKERS_SETTING = "read_workers"


def read_workers() -> int:
    """How many reads to keep in flight, from the settings file."""
    from lumacryst.core import settings
    from lumacryst.io.prefetch import WORKERS

    try:
        value = int(settings.get(READ_WORKERS_SETTING, WORKERS))
    except (TypeError, ValueError):
        return WORKERS
    return max(1, min(value, 32))


#: Files up to this size keep the bytes the index pass read, so the frames are parsed
#: from memory instead of being read a second time. On a local disk the second read
#: is free (the page cache has it); on a far-away mount it costs the file again, which
#: is what made a 9 MB structure take three times its own transfer to open.
KEEP_SMALL = 64 << 20
#: On storage measured as slow, this much of the *start* of a larger file is kept, so
#: the first frames of a run can be stepped through while the rest is still arriving.
KEEP_SLOW = 256 << 20
KEEP_SLOW_SETTING = "trajectory/keep_bytes"
#: MB/s of the first block below which the storage counts as slow (as in prefetch).
SLOW_SOURCE = 60.0


def keep_budget() -> int:
    """Bytes of a slow file's start to hold in memory, from the settings file."""
    from lumacryst.core import settings

    try:
        return max(0, int(settings.get(KEEP_SLOW_SETTING, KEEP_SLOW)))
    except (TypeError, ValueError):
        return KEEP_SLOW


#: Compressed trajectories, by file suffix. A frame index is byte offsets into the
#: file, which a compressed stream cannot seek to without decompressing everything
#: before it, so the file is written out once and the offsets are into that copy.
COMPRESSION = {".gz": "gzip", ".bz2": "bz2", ".xz": "lzma", ".lzma": "lzma"}

#: How large the decompressed copy of a trajectory may be (bytes). Past this the file
#: is refused with the reason, rather than filling the disk it is unpacked onto.
DECOMPRESS_LIMIT = 16 << 30
DECOMPRESS_LIMIT_SETTING = "trajectory/decompress_limit"
#: Disk kept free beside the copy (bytes).
DISK_MARGIN = 1 << 30


#: Copies this session has unpacked, deleted when it ends in case a reader is still
#: alive then (``__del__`` is not guaranteed to run at interpreter shutdown).
_UNPACKED: set[Path] = set()


def _forget_unpacked() -> None:
    for path in list(_UNPACKED):
        with contextlib.suppress(OSError):
            path.unlink()
    _UNPACKED.clear()


atexit.register(_forget_unpacked)


def decompress_limit() -> int:
    """How large a decompressed trajectory may be, from the settings."""
    try:
        from lumacryst.core.settings import get

        return int(get(DECOMPRESS_LIMIT_SETTING, DECOMPRESS_LIMIT))
    except Exception:  # pragma: no cover - settings are optional
        return DECOMPRESS_LIMIT


class TrajectoryError(Exception):
    pass


class TrajectoryTooLarge(TrajectoryError):
    """A compressed trajectory that would not fit if it were unpacked. Reading it as
    one structure instead would need the same memory, so this is reported, not
    worked around."""


def trajectory_format(path: Path) -> str | None:
    """Format if the file is a kind that can hold several frames, else None.

    The file's own first bytes decide wherever they can, because the name often
    cannot: LAMMPS writes XYZ frames to ``dump.xyz`` as readily as it writes its own
    text format to ``dump.lammpstrj``, and a name rule that reads ``dump.`` as the
    latter finds no frames at all in the former -- which, on a file too large to read
    whole, came back to the user as "check the file, or split it first" about a file
    that was perfectly good. The name is the fallback, for a path that is not there to
    be read (a Save dialog asking about a name) or whose first bytes settle nothing.

    A compression suffix is ignored: ``md.extxyz.gz`` off a cluster is a trajectory.
    """
    named = _format_from_name(path)
    sniffed = _format_from_content(path)
    if sniffed is not None and sniffed != named:
        log.debug("%s: read as %s, not %s: its contents say so", path.name, sniffed, named)
    return sniffed or named


def _format_from_name(path: Path) -> str | None:
    """What the file is called suggests. Only a suggestion: see above."""
    name = path.name
    if path.suffix.lower() in COMPRESSION:
        name = name[: -len(path.suffix)]
    low = name.lower()
    if name.upper().startswith("XDATCAR"):
        return "vasp-xdatcar"
    if low.endswith((".xyz", ".extxyz")):
        return "extxyz"
    if low.endswith((".lammpstrj", ".dump")) or low.startswith("dump."):
        return "lammps-dump-text"
    if low.endswith(".traj"):
        return None if path.suffix.lower() in COMPRESSION else "traj"
    return None


def _format_from_content(path: Path) -> str | None:
    """What the first lines of the file actually are, or None if they settle nothing.

    Cheap on any size: one small read, and a compressed file gives up its first block
    without the rest being unpacked. A file that cannot be opened settles nothing.
    """
    try:
        head = _first_bytes(path, 4096)
    except OSError:
        return None
    lines = [line.strip() for line in head.splitlines()[:12]]
    lines = [line for line in lines if line]
    if not lines:
        return None
    if any(line.startswith(b"ITEM:") for line in lines[:2]):
        return "lammps-dump-text"
    if any(line.lower().startswith((b"direct configuration", b"cartesian configuration"))
           for line in lines):  # fmt: skip
        return "vasp-xdatcar"
    if lines[0].isdigit():  # an XYZ frame opens with its atom count, alone on the line
        return "extxyz"
    return None


def _first_bytes(path: Path, count: int) -> bytes:
    """The first ``count`` bytes, through any compression the suffix names."""
    kind = COMPRESSION.get(path.suffix.lower())
    if kind is None:
        with open(path, "rb") as f:
            return f.read(count)
    module = importlib.import_module(kind)
    with module.open(path, "rb") as f:
        return f.read(count)


#: The column kinds of the extended-XYZ specification (real, integer, string,
#: logical). Anything else in a Properties line is left to ASE.
_COLUMN_KINDS = ("R", "I", "S", "L")
_TRUE = (b"T", b"True", b"TRUE", b"true")
_FALSE = (b"F", b"False", b"FALSE", b"false")
_DEFAULT_PROPERTIES = "species:S:1:pos:R:3"

_SPACE, _PLUS, _MINUS, _POINT, _ZERO, _NINE, _BREAK = 0x20, 0x2B, 0x2D, 0x2E, 0x30, 0x39, 0x0A
#: Digits a decimal field may hold and still convert exactly: the integer it spells
#: has to be a whole number a float64 can hold (2**53), and so does the power of ten
#: it is divided by, which makes the result the same bits strtod would give.
_MAX_DIGITS = 15
#: How large a frame the token-by-token reader will take on (bytes). It makes a
#: Python object per value, which costs several times the bytes it reads, so a frame
#: past this is left to ASE rather than filling the machine's memory here.
TOKEN_LIMIT = 128 << 20
#: Rows converted at a time. Reading digits as float64 costs eight bytes per byte of
#: the file, so a frame of millions of atoms is converted in slices.
_ROW_BLOCK = 1 << 19

_UNSET = object()
_HELPERS: object = _UNSET


def _extxyz_helpers():
    """ASE's own extended-XYZ header reader, or None if this ASE does not have it.

    The fast path replaces only the part that costs per *atom* — the table of columns.
    The comment line, the property name map and the post-processing that decides what
    becomes an array, a constraint or a calculator result are ASE's own functions, so
    a frame read here carries exactly what ASE would have given it and there is one
    convention to go wrong rather than two.
    """
    global _HELPERS
    if _HELPERS is _UNSET:
        try:
            from ase.io.extxyz import (
                REV_PROPERTY_NAME_MAP,
                key_val_str_to_dict,
                set_calc_and_arrays,
            )

            _HELPERS = (key_val_str_to_dict, REV_PROPERTY_NAME_MAP, set_calc_and_arrays)
        except ImportError:  # pragma: no cover - a much older or newer ASE
            _HELPERS = None
    return _HELPERS


# --------------------------------------------------------------- aligned columns
def _spans(rows: np.ndarray) -> list[tuple[int, int]]:
    """Byte range of every field of a table whose columns line up.

    A column of the block that is blank in every row separates two fields; a run of
    columns that is not is one field.
    """
    gap = rows.max(axis=0) <= _SPACE
    out: list[tuple[int, int]] = []
    width = rows.shape[1]
    at = 0
    while at < width:
        if gap[at]:
            at += 1
            continue
        end = at
        while end < width and not gap[end]:
            end += 1
        out.append((at, end))
        at = end
    return out


def _padded(field: np.ndarray) -> bool:
    """Whether every row of a field is a right-aligned number: blanks and a sign,
    then digits. ``12 34`` or ``1-2`` are not, and are left to ASE."""
    pad = (field <= _SPACE) | (field == _MINUS) | (field == _PLUS)
    return not bool(np.any(pad[:, 1:] & ~pad[:, :-1]))


def _whole(field: np.ndarray, digits: np.ndarray) -> np.ndarray:
    """The integer each row of a digit field spells, as an exact float64.

    Blanks count as leading zeros, which is what a right-aligned field means.
    """
    return digits @ (10.0 ** np.arange(field.shape[1] - 1, -1, -1))


def _digits(field: np.ndarray) -> np.ndarray:
    """A field's bytes as digit values, with blanks and signs as zero."""
    return np.maximum(field.astype(np.float64) - _ZERO, 0.0)


def _fixed_floats(field: np.ndarray) -> np.ndarray | None:
    """A column of decimal numbers in one fixed format, or None for anything else
    (an exponent, a moving decimal point, more digits than float64 holds exactly)."""
    at = np.flatnonzero(field[0] == _POINT)
    if len(at) != 1 or not np.all(field[:, at[0]] == _POINT):
        return None
    cut = int(at[0])
    places = field.shape[1] - cut - 1
    if cut < 1 or places < 1 or cut + places > _MAX_DIGITS:
        return None
    scale = float(10**places)
    out = np.empty(len(field), np.float64)
    for lo in range(0, len(field), _ROW_BLOCK):
        part = field[lo : lo + _ROW_BLOCK]
        head, tail = part[:, :cut], part[:, cut + 1 :]
        if np.any(part > _NINE) or np.any(tail < _ZERO) or not _padded(head):
            return None
        if np.any((head < _ZERO) & (head > _SPACE) & (head != _MINUS) & (head != _PLUS)):
            return None
        digits = _digits(part)
        value = (_whole(head, digits[:, :cut]) * scale + _whole(tail, digits[:, cut + 1 :])) / scale
        out[lo : lo + _ROW_BLOCK] = np.where((head == _MINUS).any(axis=1), -value, value)
    return out


def _fixed_ints(field: np.ndarray) -> np.ndarray | None:
    """A column of whole numbers in one fixed format, or None for anything else."""
    if field.shape[1] > _MAX_DIGITS:
        return None
    out = np.empty(len(field), np.int64)
    for lo in range(0, len(field), _ROW_BLOCK):
        part = field[lo : lo + _ROW_BLOCK]
        if np.any(part > _NINE) or not _padded(part):
            return None
        if np.any((part < _ZERO) & (part > _SPACE) & (part != _MINUS) & (part != _PLUS)):
            return None
        value = _whole(part, _digits(part))
        out[lo : lo + _ROW_BLOCK] = np.where((part == _MINUS).any(axis=1), -value, value)
    if out.min() < np.iinfo(np.int32).min or out.max() > np.iinfo(np.int32).max:
        return None  # ASE reads these columns as 32-bit: let it say so
    return out.astype(np.int32)


def _text(field: np.ndarray) -> np.ndarray:
    """A column of text as the bytes of each row, without its padding."""
    width = field.shape[1]
    view = np.ascontiguousarray(field).view(f"S{width}").reshape(len(field))
    return np.char.strip(view)


def _fixed_logicals(field: np.ndarray) -> np.ndarray | None:
    text = _text(field)
    true = np.isin(text, _TRUE)
    if not np.all(true | np.isin(text, _FALSE)):
        return None
    return true


def _aligned_table(body: bytes, count: int, columns: list[tuple[str, str, int]]):
    """The columns of a table whose fields line up, or None if they do not.

    Simulation codes write one format string per atom, so every row of a frame is the
    same width and each field sits in the same bytes of it. That turns reading the
    frame into arithmetic on whole columns of digits, which NumPy does at several
    hundred megabytes a second — where converting one token at a time, as ASE and the
    generic path below both do, manages about fifty.
    """
    raw = np.frombuffer(body, np.uint8)
    width = len(raw) // count if count else 0
    if width < 2 or width * count != len(raw):
        return None  # rows of different lengths: nothing lines up
    rows = raw.reshape(count, width)
    if not np.all(rows[:, -1] == _BREAK):
        return None
    spans = _spans(rows)
    if len(spans) != sum(size for _n, _k, size in columns):
        return None  # a field has run into its neighbour, or is missing
    out: dict[str, np.ndarray] = {}
    at = 0
    for name, kind, size in columns:
        parts = []
        for start, end in spans[at : at + size]:
            field = rows[:, start:end]
            if kind == "R":
                values = _fixed_floats(field)
            elif kind == "I":
                values = _fixed_ints(field)
            elif kind == "L":
                values = _fixed_logicals(field)
            else:
                values = _text(field)
            if values is None:
                return None
            parts.append(values)
        at += size
        out[name] = parts[0] if size == 1 else np.column_stack(parts)
    return out


# ------------------------------------------------------------------ token columns
def _token_column(part: np.ndarray, kind: str) -> np.ndarray | None:
    """One property column converted from its tokens, or None if it does not."""
    try:
        if kind == "R":
            return part.astype(np.float64)
        if kind == "I":
            return part.astype(np.int32)
        if kind == "S":
            return part
        true = np.isin(part, _TRUE)
        if not np.all(true | np.isin(part, _FALSE)):
            return None  # a logical column that is not T or F: ASE knows better
        return true
    except (ValueError, UnicodeDecodeError, TypeError):
        return None


def _token_table(body: bytes, count: int, columns: list[tuple[str, str, int]]):
    """The columns of a table read token by token, for a frame that does not line up
    (a trajectory written with ``%g``, or by hand)."""
    if len(body) > TOKEN_LIMIT:
        return None  # one Python object per value would need more memory than the file
    tokens = body.split()
    total = sum(size for _n, _k, size in columns)
    if total == 0 or len(tokens) != count * total or _rows(body) != count:
        return None  # not a plain table (blank lines, wrapped rows): ASE knows better
    table = np.array(tokens).reshape(count, total)
    out: dict[str, np.ndarray] = {}
    at = 0
    for name, kind, size in columns:
        values = _token_column(table[:, at : at + size], kind)
        at += size
        if values is None:
            return None
        out[name] = values[:, 0] if size == 1 else values
    return out


def _rows(body: bytes) -> int:
    """How many lines the atom table has, ignoring blank lines after it.

    A body whose token count fits but whose line count does not is not a table — a
    wrapped row, or a blank line in the middle — and ASE reads it (and reports it).
    """
    end = len(body)
    while end and body[end - 1] in b"\n\r\t ":
        end -= 1
    return body.count(b"\n", 0, end) + 1 if end else 0


def _atomic_numbers(symbols: np.ndarray) -> np.ndarray | None:
    """Atomic numbers for a column of chemical symbols, or None if one is not a
    symbol. The symbols of a frame come from a handful of elements, so the lookup is
    done once per element rather than once per atom."""
    from ase.data import atomic_numbers

    kinds, index = np.unique(symbols, return_inverse=True)
    out = np.empty(len(kinds), np.int32)
    for k, kind in enumerate(kinds):
        name = kind.decode("utf-8", "replace") if isinstance(kind, bytes) else str(kind)
        number = atomic_numbers.get(name.strip().capitalize())
        if number is None:
            return None
        out[k] = number
    return out[index.reshape(-1)]


def _fast_xyz_frame(block: bytes):
    """One extended-XYZ frame, parsed with NumPy, or None to let ASE do it.

    ASE's reader converts every value of every atom on its own in Python, which runs
    at about fifty megabytes a second — minutes for a large trajectory, and a visible
    wait for a frame of a hundred thousand atoms. Reading whole columns with NumPy
    gives the same frame, to the bit, several times faster. Every column kind of the
    specification is handled, so the frames an HPC run writes (forces, per-atom
    energies, LAMMPS ids, the move_mask of a constrained slab) are read here too;
    anything the specification does not describe — a column that is not a number
    where it says it is, a body that is not a plain table, a frame cut short —
    returns None, and ASE reads that frame as before, so no file is read less
    carefully than it was.
    """
    from ase import Atoms

    helpers = _extxyz_helpers()
    if helpers is None:  # pragma: no cover - ASE without its extxyz internals
        return None
    read_comment, names, set_calc_and_arrays = helpers
    try:
        first = block.index(b"\n")
        count = int(block[:first].split()[0])
        second = block.index(b"\n", first + 1)
    except (ValueError, IndexError):
        return None
    if count < 1:
        return None

    comment = block[first + 1 : second].decode("utf-8", "replace").strip()
    try:
        info = read_comment(comment) if comment else {}
    except Exception:
        return None  # an info value we do not understand: ASE reports it

    spec = str(info.pop("Properties", _DEFAULT_PROPERTIES)).split(":")
    if not spec or len(spec) % 3 != 0:
        return None
    columns: list[tuple[str, str, int]] = []
    for name, kind, size in zip(spec[0::3], spec[1::3], spec[2::3], strict=True):
        if kind not in _COLUMN_KINDS or not name:
            return None
        try:
            size = int(size)
        except ValueError:
            return None
        if size < 1:
            return None
        columns.append((names.get(name, name), kind, size))

    body = block[second + 1 :]
    arrays = _aligned_table(body, count, columns)
    if arrays is None:
        arrays = _token_table(body, count, columns)
    if arrays is None:
        return None

    pbc = info.pop("pbc", None)
    cell = info.pop("Lattice", None)
    if cell is not None:
        try:
            # an extended-XYZ lattice is the transpose of an ASE cell
            cell = np.array(cell, float).reshape(3, 3).T
        except (ValueError, TypeError):
            return None
        if pbc is None:
            pbc = [True, True, True]

    numbers = arrays.pop("numbers", None)
    symbols = arrays.pop("symbols", None)
    if numbers is None and symbols is not None:
        numbers = _atomic_numbers(symbols)
    if numbers is None or "positions" not in arrays:
        return None
    for name, values in list(arrays.items()):
        if values.dtype.kind == "S":  # the text columns ASE keeps as python strings
            arrays[name] = np.char.decode(values).astype(object)
    try:
        atoms = Atoms(numbers=numbers, positions=arrays.pop("positions"),
                      charges=arrays.pop("initial_charges", None),
                      cell=cell, pbc=pbc, info=info)  # fmt: skip
    except Exception:
        return None

    mask = arrays.pop("move_mask", None)
    if mask is not None and not _constrain(atoms, np.asarray(mask, bool), count):
        return None
    try:
        set_calc_and_arrays(atoms, arrays)
    except Exception:
        return None
    return atoms


def _constrain(atoms, mask: np.ndarray, count: int) -> bool:
    """Apply an extended-XYZ ``move_mask`` as ASE's reader does. False to let ASE."""
    from ase.constraints import FixAtoms, FixCartesian

    if mask.ndim == 1:
        atoms.set_constraint(FixAtoms(mask=~mask))
    elif mask.ndim == 2 and mask.shape[1] == 3:
        atoms.set_constraint([FixCartesian(a, mask=~mask[a, :]) for a in range(count)])
    else:
        return False
    return True


def _byte_at(data: bytes, index: int, base: int) -> int:
    """The byte at ``index`` of a block, or 0x0A when it is before the block."""
    return data[index] if 0 <= index < len(data) else 0x0A


def _line_table(f, reader=None, tap=None) -> list[tuple[int, bytes]]:
    """Every line of a file with its offset.

    A ``for line in f`` loop is one small read after another, which is fine on a disk
    and ruinous on a mount a round trip away (A09), so when a prefetcher is given the
    file is taken in large blocks and split here instead.
    """
    import time

    lines: list[tuple[int, bytes]] = []
    offset = 0
    tail = b""
    tail_at = 0
    while True:
        started = time.perf_counter()
        block = reader.block_at(offset) if reader is not None else f.read(INDEX_CHUNK)
        if not block:
            break
        if tap is not None:
            tap(offset, block, time.perf_counter() - started)
        data = tail + block
        base = tail_at if tail else offset
        start = 0
        while (found := data.find(b"\n", start)) >= 0:
            lines.append((base + start, data[start : found + 1]))
            start = found + 1
        tail = data[start:]
        tail_at = base + start
        offset += len(block)
    if tail:
        lines.append((tail_at, tail))
    return lines


class _LineScanner:
    """Where the line breaks are in a file, found a block at a time.

    The trajectory indexers need to skip a known number of lines and read the
    occasional header line. Both come down to locating line breaks, which NumPy does
    at memory speed; reading the lines themselves (as a readline loop does) is what
    made a multi-gigabyte file take minutes.
    """

    def __init__(self, f, name: str, progress=None, chunk: int | None = None, reader=None,
                 tap=None):  # fmt: skip
        #: Called with (offset, block, seconds) for every block read, in order, so the
        #: owner can time the storage and keep the bytes (see ``TrajectoryReader._tap``).
        self._tap = tap
        self._f = f
        self._name = name
        self._progress = progress
        self._chunk = int(chunk or INDEX_CHUNK)
        #: A :class:`~lumacryst.io.prefetch.Prefetcher` when the file is big enough to
        #: be worth reading with several threads (A05, A09); None reads it here.
        self._reader = reader
        self._size = _file_size(f)
        self._base = -1  # byte offset of the block in the file
        self._at = f.tell()  # where the file is now, so we only seek when we must
        self._block = b""
        self._breaks: np.ndarray = np.empty(0, np.int64)  # offsets of "\n" in the file

    def _load(self, offset: int) -> bool:
        """Make sure the block holding ``offset`` is in memory."""
        if self._base >= 0 and self._base <= offset < self._base + len(self._block):
            return True
        if offset >= self._size:
            return False
        import time

        started = time.perf_counter()
        if self._reader is not None:
            # several reads are in flight at once, which is what a far-away mount needs
            self._block = self._reader.block_at(offset)
        else:
            if offset != self._at:  # a network filesystem reads ahead for a file being
                self._f.seek(offset)  # read straight through; seeking anyway can stop it
            self._block = self._f.read(self._chunk)
        if self._tap is not None and self._block:
            self._tap(offset, self._block, time.perf_counter() - started)
        self._at = offset + len(self._block)
        self._base = offset
        if not self._block:
            return False
        raw = np.frombuffer(self._block, np.uint8)
        self._breaks = np.flatnonzero(raw == 0x0A).astype(np.int64) + self._base
        if self._progress is not None:
            self._progress(min(offset + len(self._block), self._size), self._size)
        return True

    def next_break(self, offset: int) -> int | None:
        """Offset of the first line break at or after ``offset``."""
        while True:
            if not self._load(offset):
                return None
            index = int(np.searchsorted(self._breaks, offset, side="left"))
            if index < len(self._breaks):
                return int(self._breaks[index])
            # no break left in this block: carry on from just past it
            offset = self._base + len(self._block)
            if offset >= self._size:
                return None

    def skip(self, offset: int, count: int) -> int | None:
        """Offset just past ``count`` lines starting at ``offset``."""
        position = offset
        while count > 0:
            if not self._load(position):
                return None
            index = int(np.searchsorted(self._breaks, position, side="left"))
            available = len(self._breaks) - index
            if available == 0:
                position = self._base + len(self._block)
                if position >= self._size:
                    return self._size if count <= 1 else None
                continue
            take = min(count, available)
            position = int(self._breaks[index + take - 1]) + 1
            count -= take
        return position

    def line_at(self, offset: int) -> bytes | None:
        """The line that starts at ``offset`` (without its line break)."""
        end = self.next_break(offset)
        if end is None:
            if not self._load(offset):
                return None
            return self._block[offset - self._base :]
        while not (self._base <= offset and end <= self._base + len(self._block)):
            # a line that straddles two blocks: read it directly, it is one line
            self._f.seek(offset)
            line = self._f.read(end - offset)
            self._at = offset + len(line)
            return line
        return self._block[offset - self._base : end - self._base]

    def skip_blank(self, offset: int) -> int | None:
        """The next offset that starts a non-blank line, or None at the end."""
        position = offset
        while position < self._size:
            line = self.line_at(position)
            if line is None:
                return None
            if line.strip():
                return position
            nxt = self.skip(position, 1)
            if nxt is None or nxt <= position:
                return None
            position = nxt
        return None


def _file_size(f) -> int:
    here = f.tell()
    f.seek(0, 2)
    size = f.tell()
    f.seek(here)
    return size


# ------------------------------------------------- LAMMPS dumps with types only
#: The settings key that remembers, per dump file, which element each type is.
SPECIES_KEY = "dump_species"
#: How many files' choices are kept.
SPECIES_LIMIT = 50


def _open_text(path: Path):
    import bz2
    import gzip
    import lzma

    path = Path(path)
    opener = {".gz": gzip.open, ".bz2": bz2.open, ".xz": lzma.open}.get(path.suffix.lower())
    if opener is not None:
        return opener(path, "rt", errors="replace")
    return open(path, errors="replace")


def dump_types(path, max_lines: int = 2_000_000) -> list[int] | None:
    """The atom types of a LAMMPS text dump that names no elements, else None.

    A dump written with ``id type x y z`` says nothing about which element each type
    is, and reading it as it stands would make type 1 hydrogen, type 2 helium and so
    on. Only the first frame is looked at."""
    path = Path(path)
    if trajectory_format(path) != "lammps-dump-text":
        return None
    try:
        with _open_text(path) as f:
            n_atoms = None
            for _ in range(200):
                line = f.readline()
                if not line:
                    return None
                if line.startswith("ITEM: NUMBER OF ATOMS"):
                    n_atoms = int(f.readline().split()[0])
                elif line.startswith("ITEM: ATOMS"):
                    columns = line.split()[2:]
                    break
            else:
                return None
            if "element" in columns or "type" not in columns or n_atoms is None:
                return None
            k = columns.index("type")
            types = set()
            for _ in range(min(n_atoms, max_lines)):
                parts = f.readline().split()
                if len(parts) > k:
                    types.add(int(float(parts[k])))
    except (OSError, ValueError, IndexError):
        return None
    return sorted(types) or None


def remembered_species(path) -> dict[int, str] | None:
    """The elements chosen earlier for the types of this dump file, if any."""
    from lumacryst.core import settings

    table = settings.get(SPECIES_KEY, {}) or {}
    entry = table.get(str(Path(path).resolve())) if isinstance(table, dict) else None
    if not isinstance(entry, dict):
        return None
    try:
        return {int(t): str(s) for t, s in entry.items()}
    except (TypeError, ValueError):
        return None


def remember_species(path, species: dict[int, str]) -> None:
    """Keep the elements chosen for a dump's types, so it opens the same way again."""
    from lumacryst.core import settings

    table = settings.get(SPECIES_KEY, {}) or {}
    if not isinstance(table, dict):
        table = {}
    key = str(Path(path).resolve())
    table.pop(key, None)
    table[key] = {str(int(t)): str(s) for t, s in species.items()}
    while len(table) > SPECIES_LIMIT:
        table.pop(next(iter(table)))
    settings.set(SPECIES_KEY, table)


def check_species(species: dict[int, str], types) -> dict[int, str]:
    """``species`` with every type given a real element; raises TrajectoryError."""
    from ase.data import atomic_numbers

    out = {}
    for t in types:
        symbol = str(species.get(int(t), "")).strip()
        symbol = symbol[:1].upper() + symbol[1:].lower()
        if symbol not in atomic_numbers or symbol == "X":
            raise TrajectoryError(f"type {t}: {symbol or 'no element'} is not an element")
        out[int(t)] = symbol
    return out


def apply_species(atoms, species: dict[int, str] | None):
    """Name the elements of a frame read from a types-only dump (numbers are types)."""
    if not species:
        return atoms
    from ase.data import atomic_masses, atomic_numbers

    types = np.asarray(atoms.numbers)
    table = np.zeros(max(int(types.max()), max(species)) + 1, int)
    for t, symbol in species.items():
        table[int(t)] = atomic_numbers[symbol]
    numbers = table[types]
    if np.any(numbers == 0):  # a type nobody was asked about: leave the frame alone
        return atoms
    atoms.numbers = numbers
    atoms.set_masses(atomic_masses[numbers])  # masses read as hydrogen's go too
    return atoms


def guess_species(path, types) -> dict[int, str]:
    """Elements for a dump's types from the LAMMPS files beside it, where they say.

    Two places are read: a ``pair_coeff * * file El1 El2 ...`` line in an input
    script (the usual way the type order is fixed), and the commented ``Masses``
    section of a data file (``1 55.845 # Fe``, as ASE and many tools write it).
    Anything not found is left out, to be typed."""
    folder = Path(path).resolve().parent
    found: dict[int, str] = {}
    try:
        candidates = sorted(folder.iterdir(), key=lambda p: p.name)[:400]
    except OSError:
        return found
    from ase.data import atomic_numbers

    pair = re.compile(r"^\s*pair_coeff\s+\*\s+\*\s+(.+)$")
    mass = re.compile(r"^\s*(\d+)\s+[-+0-9.eE]+\s*#\s*([A-Z][a-z]?)\b")
    for p in candidates:
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        name = p.name.lower()
        script = name.startswith("in.") or name.endswith((".in", ".lmp", ".lammps"))
        data = "data" in name
        if not (script or data):
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.split("#", 1)[0] if script else line
            m = pair.match(line) if script else None
            if m:  # the element names are the words at the end of the line
                names: list[str] = []
                for word in reversed(m.group(1).split()):
                    if word not in atomic_numbers and word != "NULL":
                        break
                    names.insert(0, word)
                if len(names) >= len(types):
                    for t in types:
                        if t - 1 < len(names) and names[t - 1] != "NULL":
                            found.setdefault(int(t), names[t - 1])
            m = mass.match(line) if data else None
            if m and int(m.group(1)) in types and m.group(2) in atomic_numbers:
                found.setdefault(int(m.group(1)), m.group(2))
    return found


def _copy(atoms):
    """A copy of a frame that keeps what the calculation attached to it.

    ``Atoms.copy()`` drops the calculator, and with it the forces, the energy and the
    stress a relaxation step or an MD frame carries — the very things a trajectory
    off a cluster is read for. The results are copied onto the new atoms instead.
    """
    from ase.calculators.singlepoint import SinglePointCalculator

    made = atoms.copy()
    results = getattr(getattr(atoms, "calc", None), "results", None)
    if results:
        made.calc = SinglePointCalculator(made, **results)
    return made


class TrajectoryReader:
    """Frames of a trajectory file. ``reader[k]`` is an ASE Atoms (a copy)."""

    def __init__(self, path: str | Path, format: str | None = None, cache: int = 64,
                 progress=None, background: bool = False, species=None):  # fmt: skip
        self.path = Path(path)
        #: Called with (bytes read, bytes in total) while indexing, so a long file can
        #: show progress and be cancelled (raise from the callback to stop).
        self._progress = progress
        self.format = format or trajectory_format(self.path)
        if self.format is None:
            raise TrajectoryError(f"{self.path.name} is not a trajectory format")
        #: Element of each atom type, for a LAMMPS dump that gives types only.
        self.species: dict[int, str] | None = species
        if species is None and self.format == "lammps-dump-text":
            self.species = remembered_species(self.path)
        #: Guards the published frame table while a background scan appends to it.
        self._lock = threading.RLock()
        #: Notified whenever a frame is published or the scan ends, so a caller can
        #: wait for as many frames as it needs rather than for all of them.
        self._grew = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._cache: OrderedDict[int, object] = OrderedDict()
        self._cache_size = cache
        self._frames: list | None = None  # all frames, for formats read whole
        self._size_hint = 0
        self._offsets: list[int] = []  # byte offset of each frame
        self._ends: list[int] = []
        self._headers: list[tuple[int, int]] = []  # XDATCAR: (start, end) of the header
        self._traj = None
        #: The start of the file as the index pass read it: (offset, block) in order,
        #: contiguous from 0, up to a budget. Frames inside it are parsed from here.
        self._kept: list[tuple[int, bytes]] = []
        self._kept_end = 0
        self._keeping = True
        #: MB/s of the first block read while indexing; None until measured.
        self.rate: float | None = None
        self._unpacked: Path | None = None  # our decompressed copy, to delete after
        #: The file the offsets are into: the trajectory itself, or a copy of it.
        self.source = self.path
        #: On a network drive: the copy being written as the index pass goes by.
        self._spool = None
        self._remote = False
        if self.format in TEXT_FORMATS:
            if self.path.suffix.lower() in COMPRESSION:
                self.source = self._decompress()
            else:
                self._use_local_copy()
            if background:
                self._index_in_background()
            else:
                self._index()
                self._done.set()
        elif self.format == "traj":
            from ase.io.trajectory import Trajectory

            self._traj = Trajectory(str(self.path))
        else:
            from ase.io import read

            self._frames = read(self.path, index=":", format=self.format)
        if len(self) == 0 and self._done.is_set():
            raise TrajectoryError(f"{self.path.name} contains no frames")

    def _use_local_copy(self) -> None:
        """A file on a network drive is read once: from the copy an earlier opening
        left, or from the drive with a copy made on the way."""
        from lumacryst.core import storage
        from lumacryst.io import local_copy

        self._remote = storage.is_remote(self.path)
        if not self._remote:
            return
        copy = local_copy.find(self.path)
        if copy is not None:
            log.info("%s: opened from its copy on this computer", self.path.name)
            self.source, self._remote = copy, False
        else:
            self._spool = local_copy.Spool.start(self.path)

    # -------------------------------------------------------------- decompressing
    def _decompress(self) -> Path:
        """Write the trajectory out uncompressed, and return where.

        Reading frame k of a gzip means decompressing the k frames before it, so
        scrubbing a long trajectory would decompress it once per frame. Unpacking it
        once costs the disk the file needs and makes every frame cost the same as it
        does for a plain file. The copy is deleted when the reader is dropped.
        """
        import bz2
        import gzip
        import lzma
        import os
        import shutil
        import tempfile

        openers = {
            "gzip": lambda f: gzip.GzipFile(fileobj=f),  # its first argument is a name
            "bz2": bz2.BZ2File,
            "lzma": lzma.LZMAFile,
        }
        opener = openers[COMPRESSION[self.path.suffix.lower()]]
        packed = self.path.stat().st_size
        limit = decompress_limit()
        room = shutil.disk_usage(tempfile.gettempdir()).free - DISK_MARGIN
        inner = self.path.with_suffix("").name
        handle, name = tempfile.mkstemp(prefix="lumacryst-", suffix=f"-{inner}")
        copy = Path(name)
        written = 0
        try:
            with (
                open(self.path, "rb") as raw,
                os.fdopen(handle, "wb") as out,
                opener(raw) as stream,
            ):
                while chunk := stream.read(INDEX_CHUNK):
                    written += len(chunk)
                    if written > limit or written > room:
                        why = (
                            "is larger than the limit for unpacking a compressed "
                            f"trajectory ({limit / 1e9:.0f} GB)"
                            if written > limit
                            else "does not fit on the disk this machine unpacks to"
                        )
                        raise TrajectoryTooLarge(
                            f"{self.path.name} unpacks to more than "
                            f"{written / 1e9:.1f} GB, which {why}. Decompress it "
                            "yourself to read it frame by frame, or open a frame of it "
                            "with another tool."
                        )  # fmt: skip
                    out.write(chunk)
                    if self._progress is not None:
                        self._progress(min(raw.tell(), packed), packed)
        except BaseException:
            copy.unlink(missing_ok=True)
            raise
        self._unpacked = copy
        _UNPACKED.add(copy)
        return copy

    def close(self) -> None:
        """Stop any background scan and delete the decompressed copy, if we made one.

        The copy cannot go while a thread is still reading it, so the scan is asked to
        stop and waited for first.
        """
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=30)
        self._done.set()
        with self._grew:
            self._grew.notify_all()
        with self._lock:  # the bytes held from the index pass go with the reader
            self._kept, self._kept_end, self._keeping = [], 0, False
            spool, self._spool = self._spool, None
        if spool is not None:
            spool.drop()
        if self._unpacked is not None:
            with contextlib.suppress(OSError):
                self._unpacked.unlink()
            _UNPACKED.discard(self._unpacked)
            self._unpacked = None

    def __del__(self) -> None:  # best effort: the copy is in the temporary directory
        with contextlib.suppress(Exception):
            self.close()

    # ------------------------------------------------------------------ indexing
    # --------------------------------------------- indexing in the background
    def _index_in_background(self) -> None:
        """Scan the file on a thread, publishing frames as they are found.

        The caller gets its first frame as soon as the first frame boundary is known
        -- a few milliseconds into a file of any size -- and can draw it while the
        rest of the scan goes on. ``frames_known`` grows as it does.
        """

        def run() -> None:
            try:
                self._index()
            except BaseException as e:
                self._error = e
            finally:
                self._done.set()
                with self._grew:
                    self._grew.notify_all()  # unblock waiters even if nothing was found

        self._thread = threading.Thread(target=run, name=f"index {self.path.name}", daemon=True)
        self._thread.start()
        self.wait_for_first_frame()

    def wait_for_frames(self, count: int = 1, timeout: float | None = None) -> bool:
        """Block until ``count`` frames can be read, the scan ends, or ``timeout``.

        True if that many frames are there. An error on the scanning thread is raised
        here, so a background scan reports a bad file exactly as a blocking one does.

        Waiting for two is how a caller tells a trajectory from a single structure
        without waiting for the whole scan: it costs the first frames, not the file.
        """

        def enough() -> bool:
            return len(self._offsets) >= count or self._done.is_set()

        with self._grew:
            self._grew.wait_for(enough, timeout)
        if self._error is not None:
            raise self._error
        return len(self) >= count

    def wait_for_first_frame(self, timeout: float | None = None) -> bool:
        """Block until there is a frame to read. See :meth:`wait_for_frames`."""
        return self.wait_for_frames(1, timeout)

    def wait_indexed(self, timeout: float | None = None) -> bool:
        """Block until every frame has been found. True if the scan finished.

        Anything that needs the whole trajectory -- an MSD over all of it, writing it
        out -- waits here first, rather than quietly using the part scanned so far.
        """
        self._done.wait(timeout)
        if self._error is not None:
            raise self._error
        return self._done.is_set()

    @property
    def indexing(self) -> bool:
        """Whether frames are still being found."""
        return not self._done.is_set()

    @property
    def frames_known(self) -> int:
        """Frames published so far; the total once :attr:`indexing` is False."""
        return len(self)

    @property
    def slow(self) -> bool:
        """Whether the storage answered slowly enough that re-reading costs real time."""
        return self.rate is not None and self.rate < SLOW_SOURCE

    def _tap(self, offset: int, block: bytes, seconds: float) -> None:
        """Every block of the index pass comes through here, in order."""
        if self.rate is None:
            self.rate = (len(block) / 1e6 / seconds) if seconds > 0 else float("inf")
        spool = self._spool
        if spool is not None and not spool.write(offset, block):
            self._spool = None
            spool.drop()
        if not self._keeping:
            return
        with self._lock:
            if offset != self._kept_end:  # not the next block: the run of bytes is broken
                self._keeping = False
                return
            size = self._size_hint
            limit = max(KEEP_SMALL if size <= KEEP_SMALL else 0,
                        keep_budget() if self.slow and self._spool is None else 0)  # fmt: skip
            if self._kept_end + len(block) > limit:
                self._keeping = False
                return
            self._kept.append((offset, block))
            self._kept_end = offset + len(block)

    def _kept_bytes(self, start: int, end: int) -> bytes | None:
        """Bytes [start, end) of the file from memory, or None when not all held."""
        with self._lock:
            held = start >= 0 and end <= self._kept_end
            blocks = self._kept
        if not held:
            spool = self._spool
            return spool.read(start, end) if spool is not None else None
        import bisect

        first = bisect.bisect_right(blocks, start, key=lambda item: item[0]) - 1
        parts = []
        at = start
        for offset, block in blocks[max(first, 0) :]:
            if offset >= end:
                break
            parts.append(block[at - offset : end - offset])
            at = offset + len(block)
        return b"".join(parts)

    def in_memory(self, k: int) -> bool:
        """Whether frame ``k`` can be shown without going back to the storage."""
        if self._frames is not None or self._traj is not None:
            return True
        with self._lock:
            if k in self._cache:
                return True
            if not 0 <= k < len(self._offsets):
                return False
            spool = self._spool
            return self._ends[k] <= max(self._kept_end, spool.end if spool is not None else 0)

    def quick(self, k: int) -> bool:
        """Whether reading frame ``k`` now would be quick: it is in memory, or the
        storage is fast. False means: fetch it off the thread that draws."""
        return self.in_memory(k) or not self.slow

    def _open_source(self):
        """The file the offsets are into; the original if its copy was cleared away."""
        try:
            return open(self.source, "rb")
        except FileNotFoundError:
            if self.source == self.path or self._unpacked is not None:
                raise
            self.source, self.rate = self.path, None
            return open(self.source, "rb")

    def _publish(self, start: int, end: int) -> None:
        """Make one more frame readable, and wake whoever is waiting for it."""
        with self._grew:
            self._offsets.append(start)
            self._ends.append(end)
            self._grew.notify_all()

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise Cancelled(f"{self.path.name}: indexing stopped")

    def _index(self) -> None:
        import time

        started = time.perf_counter()
        self._scan()
        self._keep_copy()
        size = self.source.stat().st_size
        spent = time.perf_counter() - started
        log.info(
            "%s: indexed %d frames of %.2f GB in %.1f s (%.0f MB/s)",
            self.path.name, len(self._offsets), size / 1e9, spent,
            size / 1e6 / spent if spent else 0.0,
        )  # fmt: skip

    def _keep_copy(self) -> None:
        """The whole file has been past: from here on it is read from its copy."""
        spool = self._spool
        if spool is None:
            return
        copy = spool.finish()
        if copy is not None:
            self.source, self.rate, self._remote = copy, float("inf"), False
        self._spool = None
        if copy is None:
            spool.drop()

    def _scan(self) -> None:
        from lumacryst.io import prefetch

        workers = read_workers()
        size = self.source.stat().st_size
        self._size_hint = size
        use = prefetch.worth_prefetching(size, workers)
        if self._remote:  # small blocks at first, so the first frame is not kept waiting
            use = size > FIRST_CHUNK
        reader = prefetch.Prefetcher(self.source, INDEX_CHUNK, workers,
                                     first=FIRST_CHUNK if self._remote else None,
                                     ) if use else None  # fmt: skip
        try:
            if reader is not None:
                reader.open()
            with open(self.source, "rb") as f:
                if self.format == "extxyz":
                    self._index_xyz(f, reader)
                elif self.format == "lammps-dump-text":
                    self._index_marker(f, b"ITEM: TIMESTEP", reader)
                else:
                    self._index_xdatcar(f, reader)
        finally:
            if reader is not None:
                log.debug("%s: %s", self.path.name, reader.report())
                reader.close()

    def _index_xyz(self, f, reader=None) -> None:
        """Byte range of every frame, from the line breaks alone.

        An XYZ frame is an atom count, a comment and that many atom lines, so the
        index only needs to know where the line breaks are — never what is on the
        lines. Finding them with NumPy over large blocks reads a 2.6 GB file in a
        few seconds, where a readline loop took minutes.
        """
        lines = _LineScanner(f, self.path.name, self._progress, reader=reader, tap=self._tap)
        offset = 0
        while True:
            start = lines.skip_blank(offset)
            if start is None:
                break
            header = lines.line_at(start)
            if header is None:
                break
            text = header.strip()
            try:
                n = int(text.split()[0])
            except (ValueError, IndexError) as e:
                raise TrajectoryError(f"{self.path.name}: expected an atom count at byte "
                                      f"{start}, found {text[:40]!r}") from e  # fmt: skip
            offset = lines.skip(start, n + 2)  # count line, comment line, atoms
            if offset is None:
                raise TrajectoryError(f"{self.path.name}: the last frame is cut short")
            self._publish(start, offset)
            self._check_stop()

    def _index_marker(self, f, marker: bytes, reader=None) -> None:
        """Frames that begin with a marker line (LAMMPS dumps), found by scanning for
        the marker in large blocks rather than line by line."""
        import time

        size = self.source.stat().st_size
        chunk = INDEX_CHUNK
        tail = b""
        position = 0
        # A frame runs to the start of the next one, so each is published once its
        # successor is found, and the last one when the file ends.
        pending: int | None = None
        f.seek(0)
        while True:
            began = time.perf_counter()
            block = reader.block_at(position) if reader is not None else f.read(chunk)
            if not block:
                break
            self._tap(position, block, time.perf_counter() - began)
            data = tail + block
            base = position - len(tail)
            index = 0
            while True:
                found = data.find(marker, index)
                if found < 0:
                    break
                at = base + found
                # a marker only starts a frame at the beginning of a line
                if at == 0 or _byte_at(data, found - 1, base) == 0x0A:
                    if pending is not None:
                        self._publish(pending, at)
                    pending = at
                index = found + 1
            keep = max(0, len(data) - len(marker))
            tail = data[keep:]
            position += len(block)
            if self._progress is not None:
                self._progress(min(position, size), size)
            self._check_stop()
        if pending is not None:
            self._publish(pending, size)

    def _index_xdatcar(self, f, reader=None) -> None:
        # (offset, text) per line; XDATCAR lines are short
        lines = _line_table(f, reader, tap=self._tap)
        end_of_file = lines[-1][0] + len(lines[-1][1]) if lines else 0
        config = re.compile(rb"^\s*(Direct|Cartesian)\s+configuration", re.IGNORECASE)
        idx = [k for k, (_o, text) in enumerate(lines) if config.match(text)]
        if not idx:
            raise TrajectoryError(f"{self.path.name}: no 'Direct configuration' lines")
        header = (0, lines[idx[0]][0])
        for n, k in enumerate(idx):
            # a variable-cell XDATCAR repeats the 7-line header before a configuration
            if (
                n > 0
                and k >= 7
                and not config.match(lines[k - 7][1])
                and _looks_like_header(lines[k - 7 : k])
            ):
                header = (lines[k - 7][0], lines[k][0])
            start = lines[k][0]
            end = lines[idx[n + 1] - 7][0] if n + 1 < len(idx) and \
                _looks_like_header(lines[idx[n + 1] - 7 : idx[n + 1]]) else (
                lines[idx[n + 1]][0] if n + 1 < len(idx) else end_of_file)  # fmt: skip
            with self._lock:
                self._headers.append(header)
            self._publish(start, end)

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        if self._frames is not None:
            return len(self._frames)
        if self._traj is not None:
            return len(self._traj)
        with self._lock:
            return len(self._offsets)

    def __getitem__(self, k: int):
        n = len(self)
        if k < 0:
            k += n
        if not 0 <= k < n:
            raise IndexError(f"frame {k} of {n}")
        with self._lock:  # a frame may be fetched on a worker while the window reads
            if k in self._cache:
                self._cache.move_to_end(k)
                return _copy(self._cache[k])
        atoms = apply_species(self._read(k), self.species)
        with self._lock:
            self._cache[k] = atoms
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return _copy(atoms)

    def _read(self, k: int):
        from ase.io import read

        if self._frames is not None:
            return self._frames[k]
        if self._traj is not None:
            return self._traj[k]
        # The frame's byte range is taken once, under the lock, because a background
        # scan may be appending to the table while this reads.
        with self._lock:
            start, end = self._offsets[k], self._ends[k]
            header = self._headers[k] if self.format == "vasp-xdatcar" else None
        body = self._kept_bytes(start, end)
        head = self._kept_bytes(*header) if header is not None else b""
        if body is None or head is None:  # not held: back to the storage for it
            with self._open_source() as f:
                if header is not None and head is None:
                    h0, h1 = header
                    f.seek(h0)
                    head = f.read(h1 - h0)
                if body is None:
                    f.seek(start)
                    body = f.read(end - start)
        block = (head or b"") + body
        if self.format == "extxyz":
            atoms = _fast_xyz_frame(block)
            if atoms is not None:
                return atoms
        text = io.StringIO(block.decode("utf-8", errors="replace"))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                atoms = read(text, index=0, format=self.format)
        except Exception as e:
            raise TrajectoryError(f"{self.path.name}, frame {k}: {e}") from e
        return atoms

    def positions(self, start: int = 0, stop: int | None = None, step: int = 1):
        """(positions (F, N, 3), cells (F, 3, 3), frame numbers) of a range of frames."""
        frames = range(*slice(start, stop, step).indices(len(self)))
        if len(frames) == 0:
            raise TrajectoryError("no frames in that range")
        first = self[frames[0]]
        n = len(first)
        pos = np.empty((len(frames), n, 3))
        cells = np.empty((len(frames), 3, 3))
        for i, k in enumerate(frames):
            atoms = first if i == 0 else self[k]
            if len(atoms) != n:
                raise TrajectoryError(f"frame {k} has {len(atoms)} atoms, frame "
                                      f"{frames[0]} has {n}")  # fmt: skip
            pos[i] = atoms.positions
            cells[i] = atoms.cell[:]
        return pos, cells, np.array(frames)

    @property
    def timestep_fs(self) -> float | None:
        """Time between frames if the file says so (extended XYZ ``time=`` in fs)."""
        if len(self) < 2:
            return None
        t = [self[k].info.get("time") for k in (0, 1)]
        if all(isinstance(x, int | float) for x in t) and t[1] != t[0]:
            return float(t[1] - t[0])
        return None


def _looks_like_header(lines) -> bool:
    """The 7 lines before a configuration form a header: name, scale, 3 lattice rows,
    species, counts."""
    if len(lines) != 7:
        return False
    try:
        float(lines[1][1].split()[0])
        for _o, row in lines[2:5]:
            if len([float(x) for x in row.split()[:3]]) != 3:
                return False
        [int(x) for x in lines[6][1].split()]
    except (ValueError, IndexError):
        return False
    return True


def frame_data(data, k: int):
    """The DataCollection of frame ``k`` of the trajectory ``data`` belongs to (bonds
    detected again: they change during a simulation)."""
    from lumacryst.analysis.bonding import detect_bonds
    from lumacryst.core.data import Structure

    reader = data.trajectory
    if reader is None:
        raise TrajectoryError("not a trajectory")
    n = len(reader)
    k = int(k) + (n if k < 0 else 0)
    if not 0 <= k < n:
        raise TrajectoryError(f"frame {k} is outside 0 … {n - 1}")
    s = Structure.from_ase(reader[k])
    bonds = detect_bonds(s) if data.bonds is not None else None
    return data.replace(structure=s, bonds=bonds, metadata={**data.metadata, "frame": k})
