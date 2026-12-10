"""One running LumaCryst per user.

Starting the program while it is already running used to open a second, separate
copy. Now the second start hands the files it was given to the copy that is running,
which comes to the front and opens them, and then exits.

The two talk over a *local* socket (a named pipe on Windows, a Unix socket elsewhere)
that only the same user can open. Nothing here touches the network.
"""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket

#: Set to 1 to let a second copy start anyway (development, and the test suite).
ALLOW_ENV = "LUMACRYST_ALLOW_SECOND"
#: How long a second copy waits for the running one to acknowledge its message.
ACK_TIMEOUT_MS = 3000
#: The longest message taken from a second copy (a list of file paths).
MAX_MESSAGE = 1 << 20


def server_name() -> str:
    try:
        user = getpass.getuser()
    except Exception:  # no user name in the environment (some containers)
        user = "user"
    safe = "".join(c if c.isalnum() else "_" for c in user)
    return f"lumacryst-{safe}"


def allowed_second() -> bool:
    return os.environ.get(ALLOW_ENV, "").strip() not in ("", "0")


def hand_over(files=(), timeout_ms: int = 400) -> bool:
    """Give ``files`` to a copy that is already running. True if there was one."""
    socket = QLocalSocket()
    socket.connectToServer(server_name())
    if not socket.waitForConnected(timeout_ms):
        return False
    paths = [str(Path(f).expanduser().resolve()) for f in files]
    socket.write(json.dumps({"open": paths}).encode("utf-8") + b"\n")
    socket.flush()
    socket.waitForBytesWritten(timeout_ms)
    # Stay connected until the running copy says it has the message. On Windows a
    # named pipe closed straight after writing lost it (the first CI run on Windows
    # connected and the listener never saw a line).
    socket.waitForReadyRead(ACK_TIMEOUT_MS)
    socket.disconnectFromServer()
    return True


class Listener(QObject):
    """Waits for a second copy and passes on what it was asked to open."""

    asked = Signal(list)  # file paths (possibly none: just come to the front)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._sockets: list = []
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self._connected)
        self.listening = self.server.listen(server_name())
        if not self.listening:
            # a socket left behind by a copy that crashed: nobody answered on it
            # (hand_over was tried first), so it is safe to take its place
            QLocalServer.removeServer(server_name())
            self.listening = self.server.listen(server_name())

    # Slots are bound methods and the sockets are kept in a list: a lambda holding a
    # socket crashed the interpreter when the listener was destroyed (a test found it).
    def _connected(self) -> None:
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            self._sockets.append(socket)
            socket.readyRead.connect(self._ready)
            socket.disconnected.connect(self._ready)
        self._ready()

    def _ready(self) -> None:
        for socket in list(self._sockets):
            if socket.bytesAvailable() > MAX_MESSAGE:
                socket.abort()
            elif socket.canReadLine():
                message = parse(bytes(socket.readLine().data()))
                socket.write(b"ok\n")  # the second copy waits for this before it leaves
                socket.flush()
                self.asked.emit(message)
            if socket.state() == QLocalSocket.LocalSocketState.UnconnectedState:
                self._sockets.remove(socket)
                socket.deleteLater()

    def close(self) -> None:
        for socket in self._sockets:
            socket.abort()
            socket.deleteLater()
        self._sockets.clear()
        self.server.close()


def parse(message: bytes) -> list[str]:
    """The files named in a message; anything that is not a list of text is nothing."""
    try:
        data = json.loads(message.decode("utf-8"))
        paths = data.get("open", []) if isinstance(data, dict) else []
    except (ValueError, UnicodeDecodeError):
        return []
    return [p for p in paths if isinstance(p, str)][:64] if isinstance(paths, list) else []
