from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from pathlib import Path

ALG = "ed25519"
BUILTIN_KEYS = Path(__file__).with_name("update_keys.json")

class SignatureError(ValueError):
    pass

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)

def _inv(x: int) -> int:
    return pow(x, _P - 2, _P)

def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    xx = (y * y - 1) * _inv(_D * y * y + 1) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = x * _I % _P
    if (x * x - xx) % _P != 0:
        return None
    if x == 0 and sign:
        return None
    if x & 1 != sign:
        x = _P - x
    return x

_GY = 4 * _inv(5) % _P
_GX = _recover_x(_GY, 0)
_G = (_GX, _GY, 1, _GX * _GY % _P)

def _add(a, b):
    a1 = (a[1] - a[0]) * (b[1] - b[0]) % _P
    b1 = (a[1] + a[0]) * (b[1] + b[0]) % _P
    c1 = 2 * a[3] * b[3] * _D % _P
    d1 = 2 * a[2] * b[2] % _P
    e, f, g, h = b1 - a1, d1 - c1, d1 + c1, b1 + a1
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)

def _mul(scalar: int, point):
    result = (0, 1, 1, 0)
    while scalar > 0:
        if scalar & 1:
            result = _add(result, point)
        point = _add(point, point)
        scalar >>= 1
    return result

def _equal(a, b) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % _P == 0 and (a[1] * b[2] - b[1] * a[2]) % _P == 0

def _compress(point) -> bytes:
    zi = _inv(point[2])
    x, y = point[0] * zi % _P, point[1] * zi % _P
    return int(y | ((x & 1) << 255)).to_bytes(32, "little")

def _decompress(data: bytes):
    if len(data) != 32:
        return None
    value = int.from_bytes(data, "little")
    y, sign = value & ((1 << 255) - 1), value >> 255
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, x * y % _P)

def _sha512(*parts: bytes) -> bytes:
    return hashlib.sha512(b"".join(parts)).digest()

def _secret_expand(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise SignatureError("an Ed25519 seed is 32 bytes")
    h = _sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]

def public_from_seed(seed: bytes) -> bytes:
    a, _ = _secret_expand(seed)
    return _compress(_mul(a, _G))

def sign_raw(seed: bytes, message: bytes) -> bytes:
    a, prefix = _secret_expand(seed)
    public = _compress(_mul(a, _G))
    r = int.from_bytes(_sha512(prefix, message), "little") % _L
    big_r = _compress(_mul(r, _G))
    h = int.from_bytes(_sha512(big_r, public, message), "little") % _L
    s = (r + h * a) % _L
    return big_r + int(s).to_bytes(32, "little")

def verify_raw(public: bytes, message: bytes, signature: bytes) -> bool:
    if len(public) != 32 or len(signature) != 64:
        return False
    point_a = _decompress(public)
    point_r = _decompress(signature[:32])
    if point_a is None or point_r is None:
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        return False
    h = int.from_bytes(_sha512(signature[:32], public, message), "little") % _L
    return _equal(_mul(s, _G), _add(point_r, _mul(h, point_a)))

def key_id_of(public: bytes) -> str:
    return hashlib.sha256(public).digest()[:8].hex()

def generate_key() -> dict:
    seed = secrets.token_bytes(32)
    public = public_from_seed(seed)
    return {"alg": ALG, "key_id": key_id_of(public),
            "public": base64.b64encode(public).decode("ascii"), "seed": base64.b64encode(seed).decode("ascii")}

def public_part(key: dict) -> dict:
    return {"alg": ALG, "key_id": key["key_id"], "public": key["public"]}

def parse_public(entry: dict) -> tuple[str, bytes]:
    if not isinstance(entry, dict) or entry.get("alg") != ALG:
        raise SignatureError("a public key entry needs alg ed25519")
    public = _b64(entry.get("public"), "a public key", 32)
    key_id = key_id_of(public)
    if entry.get("key_id") != key_id:
        raise SignatureError(f"the key_id {entry.get('key_id')!r} does not belong to that public key")
    return key_id, public

def sign_bytes(key: dict, payload: bytes) -> dict:
    seed = _b64(key.get("seed"), "the secret seed", 32)
    if public_from_seed(seed) != base64.b64decode(key["public"]) or key_id_of(public_from_seed(seed)) != key["key_id"]:
        raise SignatureError("the secret seed does not match the public key in the key file")
    return {"alg": ALG, "key_id": key["key_id"], "value": base64.b64encode(sign_raw(seed, payload)).decode("ascii")}

def verify_bytes(trusted: dict[str, bytes], payload: bytes, signature: dict) -> str:
    if not isinstance(signature, dict) or signature.get("alg") != ALG:
        raise SignatureError("the signature is not an ed25519 signature")
    key_id = signature.get("key_id")
    public = trusted.get(key_id) if isinstance(key_id, str) else None
    if public is None:
        raise SignatureError(f"the signature was made by a key this PC does not trust ({key_id!r})")
    raw = _b64(signature.get("value"), "the signature value", 64)
    if not verify_raw(public, payload, raw):
        raise SignatureError("the signature does not match the signed content")
    return key_id

def install_component_verifier(trusted: dict[str, bytes]) -> None:
    from litor_ctl import engine_component

    def verifier(payload: bytes, signature: dict, component) -> None:
        try:
            verify_bytes(trusted, payload, signature)
        except SignatureError as exc:
            raise engine_component.IntegrityProblem(str(exc)) from None

    engine_component.register_signature_verifier(verifier)

def ensure_component_verifier() -> bool:
    from litor_ctl import engine_component
    if engine_component._verifier is not None:
        return True
    trusted = load_trusted_keys()
    if not trusted:
        return False
    install_component_verifier(trusted)
    return True

