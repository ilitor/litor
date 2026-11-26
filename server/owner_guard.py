from __future__ import annotations

import os
import signal
import stat
import threading
def _stop_gracefully() -> None:
    import _thread
    _thread.interrupt_main()

