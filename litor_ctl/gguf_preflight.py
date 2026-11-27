from __future__ import annotations

import os
import stat
import struct
from pathlib import Path

from litor_ctl.profiles import ProfileError
from tools.gguf_reader import BLOCK_GEOMETRY, GGML_TYPES

MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_METADATA_KEYS = 4096
MAX_STRING_BYTES = 1024 * 1024
MAX_ARRAY_ITEMS = 500_000
MAX_TENSORS = 100_000
SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}
CAPTURE_STRINGS = {"general.architecture", "tokenizer.ggml.model", "clip.projector_type"}
PRESENCE_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}

class _Reader:
    def __init__(self, stream, size: int):
        self.stream, self.size, self.used = stream, size, 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.used + count > min(self.size, MAX_HEADER_BYTES):
            raise ProfileError("GGUF metadata exceeds the bounded inspection limit", 5)
        data = self.stream.read(count)
        if len(data) != count:
            raise ProfileError("GGUF metadata is truncated", 5)
        self.used += count
        return data

    def skip(self, count: int) -> None:
        if count < 0 or self.used + count > min(self.size, MAX_HEADER_BYTES):
            raise ProfileError("GGUF metadata exceeds the bounded inspection limit", 5)
        self.stream.seek(count, os.SEEK_CUR)
        self.used += count

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self, *, capture: bool = False) -> str | None:
        size = self.u64()
        if size > MAX_STRING_BYTES:
            raise ProfileError("GGUF metadata string is too large to inspect", 5)
        if not capture:
            self.skip(size)
            return None
        try:
            return self.take(size).decode("utf-8")
        except UnicodeError:
            raise ProfileError("GGUF metadata has invalid UTF-8", 5) from None

    def value(self, kind: int, *, capture: bool = False) -> object:
        if kind == 8:
            return self.string(capture=capture)
        if kind == 9:
            element_type, count = self.u32(), self.u64()
            if count > MAX_ARRAY_ITEMS:
                raise ProfileError("GGUF metadata array exceeds the inspection limit", 5)
            if element_type == 8:
                for _ in range(count):
                    self.string()
            elif element_type in SCALAR_BYTES:
                self.skip(count * SCALAR_BYTES[element_type])
            else:
                raise ProfileError("GGUF metadata has an unsupported array type", 5)
            return element_type, count
        if kind not in SCALAR_BYTES:
            raise ProfileError("GGUF metadata has an unsupported value type", 5)
        if capture and kind in (4, 10):
            return struct.unpack("<I" if kind == 4 else "<Q", self.take(SCALAR_BYTES[kind]))[0]
        self.skip(SCALAR_BYTES[kind])
        return None

_RESULT_TYPES = {"architecture": (str, type(None)), "projector_type": (str, type(None)), "tokenizer_model": (str, type(None)),
                 "tokenizer_tokens_present": bool, "tokenizer_merges_present": bool, "tensor_count_reported": int,
                 "tensor_count_scanned": int, "tensor_types": dict, "expert_tensor_types": dict, "header_bytes_scanned": int,
                 "payload_bytes_required": int, "payload_extent_valid": bool}

def _valid_result(value: object) -> bool:
    if not isinstance(value, dict) or set(value) != set(_RESULT_TYPES):
        return False
    for key, kinds in _RESULT_TYPES.items():
        item = value[key]
        if not isinstance(item, kinds) or (kinds is int and type(item) is bool):
            return False
        if kinds is int and item < 0:
            return False
    for key in ("tensor_types", "expert_tensor_types"):
        if not all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in value[key].items()):
            return False
    return value["tensor_count_scanned"] == value["tensor_count_reported"] and value["payload_extent_valid"] is True

