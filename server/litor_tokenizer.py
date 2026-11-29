from __future__ import annotations
import sys
if sys.platform == "win32":

    sys.modules["_wmi"] = None

import bisect
import json
import pathlib
import sys
import threading

import regex

def bytes_to_unicode() -> dict[int, str]:
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))

BYTE_TO_UNICODE = bytes_to_unicode()
UNICODE_TO_BYTE = {v: k for k, v in BYTE_TO_UNICODE.items()}

DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"
    r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
)

QWEN2_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

GPT4O_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

LLAMA3_PATTERN = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?\p{L}+"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

def _sequence_findall(patterns, text: str) -> list[str]:
    pieces = [text]
    for pat in patterns:
        nxt = []
        for piece in pieces:
            pos = 0
            for m in pat.finditer(piece):
                if m.start() > pos:
                    nxt.append(piece[pos:m.start()])
                nxt.append(m.group())
                pos = m.end()
            if pos < len(piece):
                nxt.append(piece[pos:])
        pieces = nxt
    return pieces

class UnknownPreTokenizer(ValueError):
    pass

def common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo

def plain_agree_until(a, b, limit: int) -> int:
    def clip(spans):
        return [(x, min(y, limit)) for x, y in spans if x < limit and y > x]
    ca, cb = clip(a), clip(b)
    for (xa, ya), (xb, yb) in zip(ca, cb):
        if (xa, ya) != (xb, yb):
            return min(xa, xb) if xa != xb else min(ya, yb)
    if len(ca) != len(cb):
        return (ca if len(ca) > len(cb) else cb)[min(len(ca), len(cb))][0]
    return limit

class PromptEncoder:

    def __init__(self, tok, keep: int = 4):
        self.tok, self.keep = tok, keep

        self.entries: list[tuple[str, tuple, list[int], list[int], list[int]]] = []
        self.lock = threading.Lock()
        self.last_reused = 0

    def encode(self, text: str, plain=(), store: bool = True) -> list[int]:
        plain = tuple(sorted(plain))
        with self.lock:
            entries = self.entries
        margin = self.tok.max_special_len - 1
        src, cut_k = None, -1
        for e in entries:
            same = plain_agree_until(e[1], plain, common_prefix_len(e[0], text))
            k = bisect.bisect_right(e[3], same - margin) - 1
            if k >= 0 and (src is None or e[3][k] > src[3][cut_k]):
                src, cut_k = e, k
        if src is None:
            ids, marks = self.tok.encode_marked(text, parse_special=True, plain=plain)
            ends, counts = [m[0] for m in marks], [m[1] for m in marks]
            self.last_reused = 0
        else:
            c, n = src[3][cut_k], src[4][cut_k]
            rest = tuple((max(x - c, 0), y - c) for x, y in plain if y > c)
            tail, marks = self.tok.encode_marked(text[c:], parse_special=True, plain=rest)
            ids = src[2][:n] + tail
            ends = src[3][:cut_k + 1] + [c + m[0] for m in marks]
            counts = src[4][:cut_k + 1] + [n + m[1] for m in marks]
            self.last_reused = c
        if not store:
            return ids

        old = src if src is not None and 2 * src[3][cut_k] > len(src[0]) else None
        with self.lock:
            self.entries = [(text, plain, ids, ends, counts)] + [e for e in self.entries if e is not old][:self.keep - 1]
        return list(ids)

    def forget(self, ids: list[int]) -> None:
        with self.lock:
            self.entries = [e for e in self.entries if e[2] != ids]

def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="round-trip a corpus and report")
    args = ap.parse_args()
    cfg = extract(args.gguf, args.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    if args.check:
        tk = Tokenizer.from_gguf(args.gguf)
        corpus = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb",
                  "def f(x):\n\treturn x  # comment\n", "\u4f60\u597d\uff0c\u4e16\u754c", "\u0645\u0631\u062d\u0628\u0627",
                  "\U0001f600\U0001f680\U0001f1fa\U0001f1f8", "e\u0301\u0301 combining", "\x00\x01\x7f control",
                  "\u00a0non-breaking\u00a0space", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n", "\u2028\u2029",
                  "x" * 5000]
        bad = 0
        for s in corpus:
            ids = tk.encode(s)
            back = tk.decode(ids)
            if back != s:
                print("  *** ROUND TRIP FAILED *** %r -> %d ids -> %r" % (s[:40], len(ids), back[:40]))
                bad += 1
        print("round trip: %d strings, %d failed" % (len(corpus), bad))
        return 0 if bad == 0 else 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
