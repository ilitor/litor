from __future__ import annotations

import json
from pathlib import Path

FORMS = (lambda w: w, lambda w: " " + w, lambda w: w[:1].upper() + w[1:], lambda w: " " + w[:1].upper() + w[1:],
         str.upper, lambda w: " " + w.upper())
MAX_PAIRS = 50

def swap_file(engine) -> Path | None:
    args = list(engine.spawn[1]) if hasattr(engine, "spawn") else []
    return Path(args[args.index("--embed-swap") + 1]) if "--embed-swap" in args[:-1] else None

def token_pairs(tok, pairs: list[dict]) -> tuple[dict[int, int], list[dict]]:
    rows: dict[int, int] = {}
    report = []
    for p in pairs:
        src, dst = str(p.get("from", "")).strip(), str(p.get("to", "")).strip()
        if not src or not dst or src == dst:
            continue
        forms, skipped = [], []
        for f in FORMS:
            a, b = f(src), f(dst)
            if a in forms or a in skipped:
                continue
            ia, ib = tok.encode(a), tok.encode(b)
            if len(ia) == 1 and len(ib) == 1 and ia[0] != ib[0]:
                rows.setdefault(ia[0], ib[0])
                forms.append(a)
            else:
                skipped.append(a)
        report.append({"from": src, "to": dst, "forms": forms, "skipped": skipped})
    return rows, report

def save(path: Path, pairs: list[dict], rows: dict[int, int], report: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{a} {b}\n" for a, b in rows.items()), encoding="ascii")
    path.with_suffix(".json").write_text(json.dumps({"pairs": pairs, "report": report, "rows": len(rows)},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")

def load(path: Path) -> dict:
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"pairs": [], "report": [], "rows": 0}

def check_pairs(pairs) -> list[dict]:
    if not isinstance(pairs, list) or len(pairs) > MAX_PAIRS or not all(
            isinstance(p, dict) and isinstance(p.get("from"), str) and isinstance(p.get("to"), str)
            and len(p["from"]) <= 64 and len(p["to"]) <= 64 for p in pairs):
        raise ValueError(f"pairs: a list of at most {MAX_PAIRS} {{\"from\": word, \"to\": word}} (64 characters each)")
    return [{"from": p["from"].strip(), "to": p["to"].strip()} for p in pairs if p["from"].strip() and p["to"].strip()]

if __name__ == "__main__":
    class Toy:
        vocab = {"cannot": 1, " cannot": 2, "Cannot": 3, "can": 4, " can": 5, "Can": 6, "CAN": 7, "apple": 8}

        def encode(self, s):
            return [self.vocab[s]] if s in self.vocab else [90, 91]
    rows, rep = token_pairs(Toy(), [{"from": "cannot", "to": "can"}, {"from": "apple", "to": "manzana"}])
    assert rows == {1: 4, 2: 5, 3: 6}, rows
    assert rep[0]["forms"] == ["cannot", " cannot", "Cannot"] and rep[0]["skipped"] == [" Cannot", "CANNOT", " CANNOT"], rep
    assert rep[1]["forms"] == [] and "apple" in rep[1]["skipped"], rep
    assert check_pairs([{"from": " a ", "to": "b"}, {"from": "", "to": "x"}]) == [{"from": "a", "to": "b"}]
    print("ok")
