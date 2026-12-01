from __future__ import annotations

import collections
import contextlib
import sys
import threading

class NonBlockingOut:
    def __init__(self, real, max_bytes: int = 1 << 20, max_chunks: int = 4000):
        self._real = real
        self.max_bytes, self.max_chunks = max_bytes, max_chunks
        self._q: collections.deque[str] = collections.deque()
        self._bytes = 0
        self._cv = threading.Condition()
        self._closing = False
        self._idle = True
        self.dropped_chunks = 0
        self.dropped_bytes = 0
        self._thread = threading.Thread(target=self._run, name="litor-console", daemon=True)
        self._thread.start()

    def write(self, text) -> int:
        if not isinstance(text, str):
            text = str(text)
        if not text:
            return 0
        with self._cv:
            if self._closing:
                return len(text)
            self._q.append(text)
            self._bytes += len(text)
            while self._q and (self._bytes > self.max_bytes or len(self._q) > self.max_chunks):
                old = self._q.popleft()
                self._bytes -= len(old)
                self.dropped_chunks += 1
                self.dropped_bytes += len(old)
            self._cv.notify()
        return len(text)

    def flush(self) -> None:
        return None

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        try:
            return bool(self._real.isatty())
        except (OSError, ValueError, AttributeError):
            return False

    def __getattr__(self, name):
        return getattr(self._real, name)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._q and not self._closing:
                    self._idle = True
                    self._cv.notify_all()
                    self._cv.wait()
                if not self._q:
                    self._idle = True
                    self._cv.notify_all()
                    return
                self._idle = False
                text = self._q.popleft()
                self._bytes -= len(text)
            try:
                self._real.write(text)
                self._real.flush()
            except (OSError, ValueError, UnicodeError):
                pass

    def drain(self, timeout: float = 2.0) -> bool:
        import time
        end = time.monotonic() + timeout
        with self._cv:
            while (self._q or not self._idle) and time.monotonic() < end:
                self._cv.wait(timeout=max(0.01, end - time.monotonic()))
            return not self._q and self._idle

    def close(self, timeout: float = 2.0) -> None:
        self.drain(timeout)
        with self._cv:
            self._closing = True
            self._cv.notify_all()

@contextlib.contextmanager
def decoupled_console():
    installed = []
    for name in ("stdout", "stderr"):
        cur = getattr(sys, name, None)
        if cur is not None and cur is getattr(sys, "__" + name + "__", None):
            wrapper = NonBlockingOut(cur)
            setattr(sys, name, wrapper)
            installed.append((name, cur, wrapper))
    try:
        yield [w for _, _, w in installed]
    finally:
        for name, orig, wrapper in installed:
            wrapper.close()
            if getattr(sys, name, None) is wrapper:
                setattr(sys, name, orig)
