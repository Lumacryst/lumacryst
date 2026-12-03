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


class TrajectoryReader:
    """Frames of a trajectory file. ``reader[k]`` is an ASE Atoms (a copy)."""

    def __init__(self, path: str | Path, format: str | None = None, cache: int = 64):
        self.path = Path(path)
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
        offset = 0
        while True:
            start = offset
            line = f.readline()
            if not line:
                break
            offset += len(line)
            text = line.strip()
            if not text:
                continue
            try:
                n = int(text.split()[0])
            except ValueError as e:
                raise TrajectoryError(f"{self.path.name}: expected an atom count at byte "
                                      f"{start}, found {text[:40]!r}") from e  # fmt: skip
            for _ in range(n + 1):  # comment line and atoms
                line = f.readline()
                if not line:
                    raise TrajectoryError(f"{self.path.name}: the last frame is cut short")
                offset += len(line)
            self._offsets.append(start)
            self._ends.append(offset)

    def _index_marker(self, f, marker: bytes) -> None:
        offset = 0
        starts = []
        for line in f:
            if line.startswith(marker):
                starts.append(offset)
            offset += len(line)
        self._offsets = starts
        self._ends = [*starts[1:], offset]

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
