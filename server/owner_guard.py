from __future__ import annotations

import os
import signal
import stat
import threading
import time

def _stop_gracefully() -> None:
    import _thread
    _thread.interrupt_main()

def start(fd: int, on_loss=None, grace: float = 60.0) -> None:
    if os.name == "nt":
        if fd < 0 or not stat.S_ISFIFO(os.fstat(fd).st_mode):
            raise ValueError("--owner-fd must be an inherited pipe")

        def watch_windows() -> None:
            try:
                while os.read(fd, 1):
                    pass
            except OSError:
                pass
            (on_loss or _stop_gracefully)()

        threading.Thread(target=watch_windows, name="litor-owner-guard", daemon=True).start()
        return
    if os.name != "posix" or fd < 0 or os.getpgrp() != os.getpid():
        raise ValueError("--owner-fd requires a dedicated POSIX server process group")
    if not stat.S_ISFIFO(os.fstat(fd).st_mode):
        raise ValueError("--owner-fd must be an inherited pipe")

    def watch() -> None:
        try:
            while os.read(fd, 1):
                pass
        except OSError:
            pass
        finally:
            os.close(fd)

        pgid = os.getpgrp()
        try:
            os.killpg(pgid, signal.SIGTERM)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                time.sleep(0.5)
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass

    threading.Thread(target=watch, name="litor-owner-guard", daemon=True).start()
