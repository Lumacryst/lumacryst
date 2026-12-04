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

import io
import re
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np

TEXT_FORMATS = ("extxyz", "vasp-xdatcar", "lammps-dump-text")


#: How much of a file the indexers read at a time (bytes).
INDEX_CHUNK = 8 << 20


class TrajectoryError(Exception):
    pass


def trajectory_format(path: Path) -> str | None:
    """Format if the file is a kind that can hold several frames, else None."""
    name = path.name
    low = name.lower()
    if name.upper().startswith("XDATCAR"):
        return "vasp-xdatcar"
    if low.endswith((".lammpstrj", ".dump")) or low.startswith("dump."):
        return "lammps-dump-text"
    if low.endswith((".xyz", ".extxyz")):
        return "extxyz"
    if low.endswith(".traj"):
        return "traj"
    return None


#: Columns the fast XYZ parser knows how to read, as extxyz's Properties names them.
_FAST_COLUMNS = {
    "species": ("symbols", 1),
    "pos": ("positions", 3),
    "forces": ("forces", 3),
    "momenta": ("momenta", 3),
    "velocities": ("velocities", 3),
    "charge": ("initial_charges", 1),
    "initial_charges": ("initial_charges", 1),
    "magmom": ("initial_magmoms", 1),
    "magmoms": ("initial_magmoms", 1),
    "initial_magmoms": ("initial_magmoms", 1),
    "tags": ("tags", 1),
    "masses": ("masses", 1),
}
_PROPERTIES = re.compile(rb'Properties=("[^"]*"|\S+)')
_LATTICE = re.compile(rb'Lattice="([^"]*)"')
_PBC = re.compile(rb'pbc="([^"]*)"')


def _fast_xyz_frame(block: bytes):
    """One extended-XYZ frame, parsed with NumPy, or None to let ASE do it.

    ASE's reader builds the frame line by line in Python, which costs about a third of
    a second per twenty thousand atoms — minutes for a large trajectory. Splitting the
    block into tokens and converting the columns with NumPy does the same work about
    twenty times faster. Anything unusual in the header (an unknown column, a per-atom
    string property, a quoted value we do not recognise) returns None, and ASE reads
    that frame as before, so no file is read less carefully than it was.
    """
    from ase import Atoms

    try:
        first = block.index(b"\n")
        count = int(block[:first].split()[0])
        second = block.index(b"\n", first + 1)
    except (ValueError, IndexError):
        return None
    comment = block[first + 1 : second]
    properties = _PROPERTIES.search(comment)
    names: list[tuple[str, int]] = [("symbols", 1), ("positions", 3)]
    if properties is not None:
        spec = properties.group(1).strip(b'"').decode("utf-8", "replace").split(":")
        if len(spec) % 3 != 0:
            return None
        names = []
        for name, kind, width in zip(spec[0::3], spec[1::3], spec[2::3], strict=True):
            known = _FAST_COLUMNS.get(name)
            if known is None or kind not in ("S", "R", "I") or int(width) != known[1]:
                return None  # something we do not handle: let ASE read it
            names.append((known[0], int(width)))
    columns = sum(width for _n, width in names)

    tokens = block[second + 1 :].split()
    if len(tokens) != count * columns:
        return None  # not a plain table (blank lines, wrapped rows): ASE knows better
    table = np.array(tokens).reshape(count, columns)
    fields: dict[str, np.ndarray] = {}
    at = 0
    for name, width in names:
        part = table[:, at : at + width]
        at += width
        if name == "symbols":
            fields[name] = np.char.decode(part[:, 0].astype("S8"))
        else:
            try:
                values = part.astype(np.float64)
            except ValueError:
                return None
            fields[name] = values[:, 0] if width == 1 else values
    if "symbols" not in fields or "positions" not in fields:
        return None

    cell = None
    lattice = _LATTICE.search(comment)
    if lattice is not None:
        try:
            cell = np.array(lattice.group(1).split(), float).reshape(3, 3)
        except ValueError:
            return None
    pbc = cell is not None
    found = _PBC.search(comment)
    if found is not None:
        pbc = [v.upper().startswith(b"T") for v in found.group(1).split()]
        if len(pbc) != 3:
            return None
    try:
        atoms = Atoms(symbols=list(fields["symbols"]), positions=fields["positions"],
                      cell=cell, pbc=pbc)  # fmt: skip
    except (ValueError, KeyError):
        return None
    atoms.info.update(_comment_info(comment))
    for name, values in fields.items():
        if name in ("symbols", "positions"):
            continue
        if name in ("forces", "velocities"):
            continue  # calculator results, not arrays: ASE's reader attaches those
        if name == "tags":
            atoms.set_tags(values.astype(int))
        elif name == "masses":
            atoms.set_masses(values)
        else:
            atoms.set_array(name, values)
    return atoms


def _comment_info(comment: bytes) -> dict:
    """The ``key=value`` pairs of an extended-XYZ comment line, as ASE keeps them in
    ``atoms.info`` — the frame time of an MD run lives here."""
    import shlex

    out: dict[str, object] = {}
    try:
        parts = shlex.split(comment.decode("utf-8", "replace"))
    except ValueError:
        return out
    for part in parts:
        if "=" not in part:
            continue
        key, _, raw = part.partition("=")
        if key in ("Lattice", "Properties", "pbc") or not key:
            continue
        out[key] = _value(raw)
    return out


def _value(raw: str):
    """A comment value as a number, a boolean or the string itself."""
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    if raw in ("T", "F"):
        return raw == "T"
    return raw


def _byte_at(data: bytes, index: int, base: int) -> int:
    """The byte at ``index`` of a block, or 0x0A when it is before the block."""
    return data[index] if 0 <= index < len(data) else 0x0A


class _LineScanner:
    """Where the line breaks are in a file, found a block at a time.

    The trajectory indexers need to skip a known number of lines and read the
    occasional header line. Both come down to locating line breaks, which NumPy does
    at memory speed; reading the lines themselves (as a readline loop does) is what
    made a multi-gigabyte file take minutes.
    """

    def __init__(self, f, name: str, progress=None, chunk: int = INDEX_CHUNK):
        self._f = f
        self._name = name
        self._progress = progress
        self._chunk = int(chunk)
        self._size = _file_size(f)
        self._base = -1  # byte offset of the block in the file
        self._block = b""
        self._breaks: np.ndarray = np.empty(0, np.int64)  # offsets of "\n" in the file

    def _load(self, offset: int) -> bool:
        """Make sure the block holding ``offset`` is in memory."""
        if self._base >= 0 and self._base <= offset < self._base + len(self._block):
            return True
        if offset >= self._size:
            return False
        self._f.seek(offset)
        self._block = self._f.read(self._chunk)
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
            return self._f.read(end - offset)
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


class TrajectoryReader:
    """Frames of a trajectory file. ``reader[k]`` is an ASE Atoms (a copy)."""

    def __init__(self, path: str | Path, format: str | None = None, cache: int = 64,
                 progress=None):  # fmt: skip
        self.path = Path(path)
        #: Called with (bytes read, bytes in total) while indexing, so a long file can
        #: show progress and be cancelled (raise from the callback to stop).
        self._progress = progress
        self.format = format or trajectory_format(self.path)
        if self.format is None:
            raise TrajectoryError(f"{self.path.name} is not a trajectory format")
        self._cache: OrderedDict[int, object] = OrderedDict()
        self._cache_size = cache
        self._frames: list | None = None  # all frames, for formats read whole
        self._offsets: list[int] = []  # byte offset of each frame
        self._ends: list[int] = []
        self._headers: list[tuple[int, int]] = []  # XDATCAR: (start, end) of the header
        self._traj = None
        if self.format in TEXT_FORMATS:
            self._index()
        elif self.format == "traj":
            from ase.io.trajectory import Trajectory

            self._traj = Trajectory(str(self.path))
        else:
            from ase.io import read

            self._frames = read(self.path, index=":", format=self.format)
        if len(self) == 0:
            raise TrajectoryError(f"{self.path.name} contains no frames")

    # ------------------------------------------------------------------ indexing
    def _index(self) -> None:
        with open(self.path, "rb") as f:
            if self.format == "extxyz":
                self._index_xyz(f)
            elif self.format == "lammps-dump-text":
                self._index_marker(f, b"ITEM: TIMESTEP")
            else:
                self._index_xdatcar(f)

    def _index_xyz(self, f) -> None:
        """Byte range of every frame, from the line breaks alone.

        An XYZ frame is an atom count, a comment and that many atom lines, so the
        index only needs to know where the line breaks are — never what is on the
        lines. Finding them with NumPy over large blocks reads a 2.6 GB file in a
        few seconds, where a readline loop took minutes.
        """
        lines = _LineScanner(f, self.path.name, self._progress)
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
            self._offsets.append(start)
            self._ends.append(offset)

    def _index_marker(self, f, marker: bytes) -> None:
        """Frames that begin with a marker line (LAMMPS dumps), found by scanning for
        the marker in large blocks rather than line by line."""
        starts: list[int] = []
        size = self.path.stat().st_size
        chunk = INDEX_CHUNK
        tail = b""
        position = 0
        f.seek(0)
        while True:
            block = f.read(chunk)
            if not block:
                break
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
                    starts.append(at)
                index = found + 1
            keep = max(0, len(data) - len(marker))
            tail = data[keep:]
            position += len(block)
            if self._progress is not None:
                self._progress(min(position, size), size)
        self._offsets = starts
        self._ends = [*starts[1:], size]

    def _index_xdatcar(self, f) -> None:
        lines = []  # (offset, text) of each line; XDATCAR frames are short
        offset = 0
        for line in f:
            lines.append((offset, line))
            offset += len(line)
        end_of_file = offset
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
            self._headers.append(header)
            self._offsets.append(start)
            self._ends.append(end)

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        if self._frames is not None:
            return len(self._frames)
        if self._traj is not None:
            return len(self._traj)
        return len(self._offsets)

    def __getitem__(self, k: int):
        n = len(self)
        if k < 0:
            k += n
        if not 0 <= k < n:
            raise IndexError(f"frame {k} of {n}")
        if k in self._cache:
            self._cache.move_to_end(k)
            return self._cache[k].copy()
        atoms = self._read(k)
        self._cache[k] = atoms
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return atoms.copy()

    def _read(self, k: int):
        from ase.io import read

        if self._frames is not None:
            return self._frames[k]
        if self._traj is not None:
            return self._traj[k]
        with open(self.path, "rb") as f:
            if self.format == "vasp-xdatcar":
                h0, h1 = self._headers[k]
                f.seek(h0)
                head = f.read(h1 - h0)
            else:
                head = b""
            f.seek(self._offsets[k])
            block = head + f.read(self._ends[k] - self._offsets[k])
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
