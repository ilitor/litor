from __future__ import annotations

import collections
import contextlib
import sys
import threading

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
