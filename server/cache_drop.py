from __future__ import annotations

import os
from pathlib import Path

def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return os.name != "nt" and env.get("LITOR_DROP_CACHE_ON_EXIT", "").strip().lower() in ("1", "true", "yes", "on")

def model_files(paths) -> list[str]:
    out: list[str] = []
    for p in paths:
        if not p:
            continue
        q = Path(p)
        try:
            if q.is_file():
                out.append(str(q))
            elif q.is_dir():
                out.extend(str(f) for f in sorted(q.rglob("*")) if f.is_file())
        except OSError:
            continue
    return out

def drop(paths, advise=None) -> int:
    advise = advise or getattr(os, "posix_fadvise", None)
    if advise is None:
        return 0
    n = 0
    for f in model_files(paths):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            advise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
            n += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return n

def drop_after_exit(engine, env=None, advise=None) -> int:
    if not enabled(env):
        return 0
    proc = getattr(engine, "proc", None)
    if proc is not None and proc.poll() is None:
        return 0
    spawn = getattr(engine, "spawn", None)
    args = list(spawn[1]) if spawn else []
    wanted = {"--native", "--pack", "--mmproj", "--model"}
    paths = [v for k, v in zip(args, args[1:]) if k in wanted]
    n = drop(paths or [getattr(engine, "model_path", None)], advise)
    print(f"[litor] LITOR_DROP_CACHE_ON_EXIT: released the page cache of {n} model files", flush=True)
    return n
