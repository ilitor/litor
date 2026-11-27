from __future__ import annotations

import errno
import os
import socket
import stat
import sys
from pathlib import Path

MAX_MESSAGE = 64 * 1024

WINDOWS = sys.platform == "win32"

class TransportError(OSError):
    pass

def address_for(runtime_dir: Path, name: str) -> str:
    if WINDOWS:

        return f"tcp:127.0.0.1:0"
    import hashlib
    digest = hashlib.sha256(f"{runtime_dir}\0{name}".encode()).hexdigest()[:16]
    candidate = runtime_dir / f"{digest}.sock"
    if len(str(candidate).encode()) <= 90:
        return str(candidate)
    return f"/tmp/litor-{os.getuid()}-{digest}.sock"

class Listener:

    def __init__(self, address: str, *, timeout: float = 1.0) -> None:
        self.requested = address
        self.address = address
        self._sock: socket.socket | None = None
        self._timeout = timeout
        self._bound = False

    def bind(self) -> str:
        if WINDOWS:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

            sock.bind(("127.0.0.1", 0))
            self.address = f"tcp:127.0.0.1:{sock.getsockname()[1]}"
        else:
            path = Path(self.requested)
            if path.exists():

                path.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(path))
            os.chmod(path, 0o600)
        sock.listen(5)
        sock.settimeout(self._timeout)
        self._sock = sock
        self._bound = True
        return self.address

    def accept(self) -> socket.socket | None:
        if self._sock is None:
            raise TransportError("the listener is not bound")
        try:
            conn, _ = self._sock.accept()
        except socket.timeout:
            return None
        except OSError as e:
            if e.errno in (errno.EINTR, errno.EAGAIN):
                return None
            raise
        return conn

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
        if not WINDOWS and self._bound:

            try:
                Path(self.requested).unlink()
            except OSError:
                pass
        self._bound = False

    def __enter__(self) -> "Listener":
        self.bind()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

def connect(address: str, *, timeout: float = 5.0) -> socket.socket:
    sock = socket.socket(socket.AF_INET if WINDOWS else socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        if WINDOWS:
            _, host, port = address.split(":", 2)
            sock.connect((host, int(port)))
        else:
            sock.connect(address)
    except OSError:
        sock.close()
        raise
    return sock

def check_state_file(path: Path) -> None:
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise TransportError("the runtime state file is a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise TransportError("the runtime state file is not a regular file")
    if st.st_size > 16 * 1024:
        raise TransportError("the runtime state file is implausibly large")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise TransportError("the runtime state file is owned by another user")
    if WINDOWS:

        from litor_ctl.private_files import is_private
        if not is_private(path):
            raise TransportError("the runtime state file is readable by other users")
    elif st.st_mode & 0o077:
        raise TransportError("the runtime state file is readable by other users")
