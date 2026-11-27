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
