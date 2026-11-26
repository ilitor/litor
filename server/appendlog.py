from __future__ import annotations

import os

def open_append(path, encoding: str = "utf-8"):
    if os.name != "nt":
        return open(path, "a", encoding=encoding)
    try:
        return _open_append_windows(os.fspath(path), encoding)
    except OSError:
        return open(path, "a", encoding=encoding)

def _open_append_windows(path: str, encoding: str):
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                     wintypes.DWORD, wintypes.HANDLE]
    FILE_APPEND_DATA, FILE_READ_ATTRIBUTES, SYNCHRONIZE = 0x0004, 0x0080, 0x00100000
    SHARE_ALL, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL = 0x7, 4, 0x80
    handle = kernel32.CreateFileW(path, FILE_APPEND_DATA | FILE_READ_ATTRIBUTES | SYNCHRONIZE, SHARE_ALL, None,
                                  OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_APPEND | os.O_WRONLY)
    except OSError:
        kernel32.CloseHandle(handle)
        raise
    return os.fdopen(fd, "a", encoding=encoding)
