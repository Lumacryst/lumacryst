"""Is a file on this computer, or a network away? (A05, A09)

On a network drive every file operation is a question and a wait, so work that is free
on a local disk (looking whether a file exists, reading a header, reading it again)
stalls whoever asks. The window asks here first, and leaves such files to a worker.

The answer comes from the system's own table of what is mounted where; nothing is read
from the file and no request goes over the network, apart from one look for symbolic
links the first time a folder is seen.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

#: File systems served by another computer. Cluster file systems mounted natively
#: (Lustre, GPFS, BeeGFS) are left out: they are as quick as a disk.
REMOTE_TYPES = {
    "nfs", "nfs3", "nfs4", "cifs", "smb", "smb2", "smb3", "smbfs", "afs", "afpfs", "9p",
    "davfs", "webdav", "ncpfs", "ceph", "macfuse", "osxfuse",
}  # fmt: skip
_REMOTE_FUSE = re.compile(r"sshfs|gvfs|rclone|s3|dav|smb|gluster|goofys|gdrive|onedrive|curlftp")
#: How long the table of mounts is trusted where reading it starts a program (macOS).
_TABLE_FOR = 30.0

_real: dict[str, str] = {}
_table: tuple[float, list[tuple[str, str]]] | None = None


def is_remote_type(name: str) -> bool:
    name = name.lower()
    if name in REMOTE_TYPES:
        return True
    return name.startswith(("fuse.", "fuse")) and bool(_REMOTE_FUSE.search(name))


def parse_proc_mounts(text: str) -> list[tuple[str, str]]:
    """(mount point, type) from Linux's /proc/self/mounts."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            point = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), parts[1])
            out.append((point, parts[2]))
    return out


def parse_mount(text: str) -> list[tuple[str, str]]:
    """(mount point, type) from the output of macOS's ``mount``."""
    found = (re.match(r".+? on (.+) \(([^,)]+)", line) for line in text.splitlines())
    return [(m.group(1), m.group(2)) for m in found if m]


def _mounts() -> list[tuple[str, str]]:
    global _table
    if sys.platform.startswith("linux"):
        try:
            return parse_proc_mounts(Path("/proc/self/mounts").read_text(errors="replace"))
        except OSError:
            return []
    if sys.platform == "darwin":
        if _table is None or time.monotonic() - _table[0] > _TABLE_FOR:
            try:
                text = subprocess.run(["/sbin/mount"], capture_output=True, text=True,
                                      timeout=2).stdout  # fmt: skip
            except (OSError, subprocess.SubprocessError):
                text = ""
            _table = (time.monotonic(), parse_mount(text))
        return _table[1]
    return []


def type_at(path: str, mounts: list[tuple[str, str]]) -> str:
    """The type of the file system ``path`` is on: the deepest mount that holds it."""
    best, kind = -1, ""
    for point, name in mounts:
        inside = path == point or path.startswith(point.rstrip("/") + "/")
        if inside and len(point) >= best:  # a later mount covers an earlier one
            best, kind = len(point), name
    return kind


def is_remote(path) -> bool:
    """Whether ``path`` is on a drive served by another computer. False when unsure."""
    try:
        path = Path(path).expanduser().absolute()
        if sys.platform == "win32":
            import ctypes

            drive = path.drive
            if drive.startswith("\\\\"):
                return True
            return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4  # DRIVE_REMOTE
        mounts = _mounts()
        if not any(is_remote_type(kind) for _point, kind in mounts):
            return False
        folder = str(path.parent)
        if folder not in _real:
            _real[folder] = os.path.realpath(folder)
        return is_remote_type(type_at(_real[folder], mounts))
    except (OSError, ValueError, AttributeError):
        return False
