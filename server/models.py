from __future__ import annotations

import json
import os
import re
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

RUNS = {"F32", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q5_0", "Q8_0", "IQ4_NL", "IQ4_XS"}
EMBEDS = {"Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q5_0", "Q5_1", "Q8_0", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS",
          "IQ3_S", "IQ1_M", "IQ4_NL", "IQ4_XS", "BF16"}
SPLIT = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.I)
SPLIT_PARTS = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)
DEPTH = 5

INKLING_EXPERTS = {6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 22, 39, 40, 42}
LFM2_MATS = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 30}
LFM2_EXPERTS = {8, 12, 13, 14}
QWEN35_MATS = {0, 2, 42, 142, 143}
QWEN35_EMBD = {0, 1, 2, 8, 12, 14, 30, 42, 142, 143}
QWEN4_MATS = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30}
QWEN4_EXPERTS = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30}
QWEN4_EMBD = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30}
QWEN4_PLE = {0, 1, 7, 8, 20, 24, 30, 43}
CLIPSTRAL_TYPES = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42}


def split_info(path: Path) -> tuple[int, int, str, list[Path]]:
    m = SPLIT_PARTS.match(path.name)
    if not m:
        return 1, 1, path.stem, [path]
    stem, no, total = m.group(1), int(m.group(2)), int(m.group(3))
    siblings = [path.parent / f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)]
    return no, total, stem, siblings


def _split_sig(path: Path) -> tuple[tuple[float, int], ...]:
    _, stot, _, sibs = split_info(path)
    if stot <= 1:
        st = path.stat()
        return ((st.st_mtime, st.st_size),)
    sig: list[tuple[float, int]] = []
    for s in sibs:
        try:
            st = s.stat()
            sig.append((st.st_mtime, st.st_size))
        except OSError:
            sig.append((-1.0, -1))
    return tuple(sig)


def qwen4_check_tensors(tensors) -> str:
    bad_m: set[str] = set()
    bad_e: set[str] = set()
    for t in tensors:
        if t.name == "per_layer_token_embd.weight":
            if t.type_id not in QWEN4_PLE:
                return f"per-layer embeddings in {t.type_name}: unsupported by litor-qwen4"
        elif t.name == "token_embd.weight":
            if t.type_id not in QWEN4_EMBD:
                return f"embedding table in {t.type_name}: unsupported by litor-qwen4"
        elif t.name.endswith("_exps.weight") and len(t.shape) == 3:
            if t.type_id not in QWEN4_EXPERTS:
                bad_e.add(t.type_name)
        elif len(t.shape) == 2 and t.type_id not in QWEN4_MATS:
            bad_m.add(t.type_name)
    if bad_m:
        return f"matrices in {', '.join(sorted(bad_m))}: unsupported by litor-qwen4"
    if bad_e:
        return f"experts in {', '.join(sorted(bad_e))}: unsupported by litor-qwen4"
    return ""

def hf_hub_dir() -> Path | None:
    env = os.environ.get
    p = env("HF_HUB_CACHE") or env("HUGGINGFACE_HUB_CACHE") or (Path(env("HF_HOME")) / "hub" if env("HF_HOME") else Path.home() / ".cache" / "huggingface" / "hub")
    p = Path(p)
    return p if p.is_dir() else None


def _norm_key(p: Path) -> str:
    try:
        return os.path.normcase(str(p.resolve()))
    except OSError:
        return os.path.normcase(os.path.abspath(str(p)))


def _dedup_dirs(pairs: list[tuple[str, Path]]) -> list[tuple[str, Path]]:
    out, seen = [], set()
    for src, p in pairs:
        if not p:
            continue
        k = _norm_key(p)
        if k in seen:
            continue
        seen.add(k)
        out.append((src, p))
    return out


def lmstudio_dirs() -> list[Path]:
    h = Path.home()
    out = []
    try:
        folder = json.loads((h / ".lmstudio" / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
        if folder:
            out.append(Path(folder))
    except (OSError, ValueError, AttributeError):
        pass
    out += [h / ".lmstudio" / "models", h / ".cache" / "lm-studio" / "models"]
    return [p for _, p in _dedup_dirs([("lm", p) for p in out]) if p.is_dir()]


def lmstudio_dir() -> Path | None:
    found = lmstudio_dirs()
    return found[0] if found else None


def unsloth_dirs() -> list[Path]:
    h = Path.home()
    cands = [h / ".unsloth" / "models", h / ".unsloth" / "studio", h / ".unsloth" / ".cache"]
    return [p for _, p in _dedup_dirs([("u", p) for p in cands]) if p.is_dir()]


def ollama_dirs() -> list[Path]:
    h, env = Path.home(), os.environ.get
    cands = []
    if env("OLLAMA_MODELS"):
        cands.append(Path(env("OLLAMA_MODELS")))
    cands.append(h / ".ollama" / "models")
    if env("LOCALAPPDATA"):
        cands.append(Path(env("LOCALAPPDATA")) / "Ollama" / "models")
    cands.append(Path("/usr/share/ollama/.ollama/models"))
    return [p for _, p in _dedup_dirs([("o", p) for p in cands]) if p.is_dir()]


def auto_model_dirs(extra_roots: list[tuple[str, Path]] | None = None) -> list[tuple[str, Path]]:
    h, env = Path.home(), os.environ.get
    pairs: list[tuple[str, Path]] = []
    for src, p in (extra_roots or ()):
        if p and Path(p).is_dir():
            pairs.append((src, Path(p)))
    for p in lmstudio_dirs():
        pairs.append(("LM Studio", p))
    hf = hf_hub_dir()
    if hf:
        pairs.append(("Hugging Face / Unsloth", hf))
    for p in unsloth_dirs():
        pairs.append(("Unsloth", p))
    for p in ollama_dirs():
        pairs.append(("Ollama", p))
    for p in (
        Path(env("LLAMA_CACHE")) if env("LLAMA_CACHE") else None,
        (Path(env("LOCALAPPDATA")) / "llama.cpp") if env("LOCALAPPDATA") else None,
        h / ".cache" / "llama.cpp",
    ):
        if p and p.is_dir():
            pairs.append(("llama.cpp", p))
    for src, p in (
        ("Jan", h / "jan" / "models"),
        ("GPT4All", (Path(env("LOCALAPPDATA")) / "nomic.ai" / "GPT4All") if env("LOCALAPPDATA") else (h / ".local" / "share" / "nomic.ai" / "GPT4All")),
        ("Models", h / "Models"),
        ("Models", h / "models"),
    ):
        if p and p.is_dir():
            pairs.append((src, p))
    raw_env = (env("LITOR_MODEL_DIRS") or "").strip()
    if raw_env:
        for item in raw_env.split(os.pathsep):
            item = item.strip()
            if item and Path(item).is_dir():
                pairs.append(("Env", Path(item)))
    return _dedup_dirs(pairs)


def model_dirs_file(data_dir: Path) -> Path:
    return Path(data_dir) / "model_dirs.json"


def load_custom_model_dirs(data_dir: Path) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for fp, key in ((model_dirs_file(data_dir), "dirs"), (Path(data_dir) / "litor.json", "model_dirs")):
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            items = raw.get(key) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        except (OSError, ValueError, AttributeError):
            items = []
        for it in items or ():
            if not isinstance(it, str) or not it.strip():
                continue
            norm = os.path.abspath(os.path.expanduser(it.strip()))
            k = os.path.normcase(norm)
            if k not in seen:
                seen.add(k)
                out.append(norm)
    return out


def save_custom_model_dirs(data_dir: Path, dirs: list[str]) -> list[str]:
    clean: list[str] = []
    seen: set[str] = set()
    for it in dirs or ():
        if not isinstance(it, str) or not it.strip():
            continue
        norm = os.path.abspath(os.path.expanduser(it.strip()))
        k = os.path.normcase(norm)
        if k not in seen:
            seen.add(k)
            clean.append(norm)
    fp = model_dirs_file(data_dir)
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps({"dirs": clean}, indent=2, ensure_ascii=False), encoding="utf-8")
    return clean


def ollama_ggufs(root: Path) -> list[tuple[str, Path]]:
    base = root / "models" if (root / "models" / "manifests").is_dir() else root
    manifests, blobs = base / "manifests", base / "blobs"
    if not manifests.is_dir() or not blobs.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for r, _, files in os.walk(manifests):
        for f in files:
            mp = Path(r) / f
            try:
                doc = json.loads(mp.read_text(encoding="utf-8"))
                layers = doc.get("layers") if isinstance(doc, dict) else None
            except (OSError, ValueError):
                continue
            if not isinstance(layers, list):
                continue
            digest = ""
            for lay in layers:
                if isinstance(lay, dict) and lay.get("mediaType") == "application/vnd.ollama.image.model":
                    digest = str(lay.get("digest") or "")
                    break
            if not digest.startswith("sha256:"):
                continue
            bp = blobs / ("sha256-" + digest.split(":", 1)[1])
            if not bp.is_file():
                continue
            try:
                with open(bp, "rb") as fh:
                    if fh.read(4) != b"GGUF":
                        continue
            except OSError:
                continue
            rel = mp.relative_to(manifests).parts
            label = "ollama/" + ("/".join(rel[-2:]) if len(rel) >= 2 else f)
            found.append((label, bp))
    return found


def inkling_args(iq3: bool) -> list[str]:
    del iq3
    return []

@dataclass
class Model:
    id: str
    path: Path
    size: int
    arch: str = ""
    kind: str = "chat"
    mtp: bool = False
    vocab: int = 0
    embd: int = 0
    why: str = ""
    iq3: bool = False

def read(path: Path, family: str = "qwen35") -> Model:
    from server.gguf_reader import GGUFFile
    engine = "litor-engine" if family == "inkling2" else "litor-dense"
    shard_no, shard_total, clean_stem, siblings = split_info(path)
    total_size = path.stat().st_size
    m = Model(id=clean_stem, path=path, size=total_size)
    if shard_total > 1:
        if shard_no != 1:
            m.why = f"split shard {shard_no} of {shard_total}: open shard 1"
            return m
        missing = [p.name for p in siblings if not p.is_file()]
        if missing:
            m.why = f"missing split shard(s): {', '.join(missing)}"
            return m
        m.size = sum(p.stat().st_size for p in siblings)
    try:
        g = GGUFFile(path)
    except (OSError, ValueError, KeyError, UnicodeError, struct.error) as e:
        m.why = f"its header could not be read ({e})"
        return m
    md = g.metadata
    m.arch = str(md.get("general.architecture") or "")
    m.vocab = len(md.get("tokenizer.ggml.tokens") or [])
    m.embd = int(md.get(f"{m.arch}.embedding_length") or 0)
    m.mtp = (md.get("qwen35.nextn_predict_layers") == 1) or (int(md.get("qwen4exp.nextn_predict_layers") or 0) >= 1)
    if shard_total > 1 and m.arch != "qwen4exp":
        m.why = f"split into several files: {engine} reads split shards for qwen4exp"
        return m
    if m.arch == "mistral_contrastive":
        m.kind = "embed"
        names = {t.name for t in g.tensors}
        bad = sorted({t.type_name for t in g.tensors if t.type_id not in CLIPSTRAL_TYPES})
        if "text_model.embed_tokens.weight" not in names or "text_model.text_projection.weight" not in names:
            m.why = "incomplete mistral_contrastive checkpoint"
        elif bad:
            m.why = f"unsupported tensor types for clipstral: {', '.join(bad)}"
        else:
            tp = next((t for t in g.tensors if t.name == "text_model.text_projection.weight"), None)
            te = next((t for t in g.tensors if t.name == "text_model.embed_tokens.weight"), None)
            m.embd = int(tp.shape[1]) if tp and len(tp.shape) == 2 else 1024
            m.vocab = int(te.shape[1]) if te and len(te.shape) == 2 else 131072
        return m
    if family == "inkling2":
        if m.arch == "qwen35":
            bad_m = sorted({
                t.type_name for t in g.tensors
                if len(t.shape) == 2 and t.name != "token_embd.weight" and t.type_id not in QWEN35_MATS
            })
            embd_t = next((t for t in g.tensors if t.name == "token_embd.weight"), None)
            if (md.get("qwen35.attention.key_length"), md.get("qwen35.ssm.state_size"), md.get("qwen35.ssm.conv_kernel")) != (256, 128, 4):
                m.why = "qwen35 geometry not supported by litor-engine (requires head 256, state 128, conv 4)"
            elif bad_m:
                m.why = f"matrices in {', '.join(bad_m)}: litor-engine qwen35 runs PTQ1_0, PQ2_0, Q2_0 and Q4_0"
            elif embd_t is not None and embd_t.type_id not in QWEN35_EMBD:
                m.why = f"embedding table {embd_t.type_name} not supported in qwen35"
            return m
        if m.arch in ("lfm2moe", "lfm2"):
            bad_m = sorted({t.type_name for t in g.tensors if len(t.shape) == 2 and t.type_id not in LFM2_MATS})
            experts = [t for t in g.tensors if t.name.endswith("_exps.weight") and len(t.shape) == 3]
            bad_e = sorted({t.type_name for t in experts if t.type_id not in LFM2_EXPERTS})
            if bad_m:
                m.why = f"matrices in {', '.join(bad_m)}: litor-lfm2 runs Q4_K / Q5_K / Q6_K / Q8_0"
            elif bad_e:
                m.why = f"experts in {', '.join(bad_e)}: litor-lfm2 runs Q4_K / Q5_K / Q6_K / Q8_0"
            return m
        if m.arch == "qwen4exp":
            tensors = list(g.tensors)
            if shard_total > 1:
                for sib in siblings[1:]:
                    try:
                        tensors.extend(GGUFFile(sib).tensors)
                    except (OSError, ValueError, KeyError, UnicodeError, struct.error) as e:
                        m.why = f"split shard {sib.name} could not be read ({e})"
                        return m
            m.why = qwen4_check_tensors(tensors)
            return m
        experts = [t for t in g.tensors if t.name.endswith("_exps.weight") and len(t.shape) == 3]
        bad = sorted({t.type_name for t in experts if t.type_id not in INKLING_EXPERTS})
        m.iq3 = any(t.type_id == 18 for t in experts)
        if m.arch not in ("inkling2", "inkling2_loop"):
            m.why = f"architecture {m.arch or '?'}: litor-engine runs inkling2, qwen4exp, qwen35, lfm2moe and mistral_contrastive"
        elif not experts or bad:
            m.why = (f"experts in {', '.join(bad) or '?'}: litor-engine runs Q5_0, Q5_1, Q5_K, Q4_K, UD-Q4_K_XL, "
                     "UD-Q4_K_M, UD-IQ3_XXS, UD-Q2_K_XL, UD-IQ2_XXS and UD-IQ1_S")
        return m
    if m.arch != "qwen35":
        m.why = f"architecture {m.arch or '?'}: litor-dense runs qwen35 (Qwen3.5 / LITOR dense)"
    elif (md.get("qwen35.attention.key_length"), md.get("qwen35.ssm.state_size"), md.get("qwen35.ssm.conv_kernel")) \
            != (256, 128, 4):
        m.why = "a qwen35 geometry litor-dense does not run (head 256, state 128, conv 4)"
    else:
        other = sorted({t.type_name for t in g.tensors if len(t.shape) == 2} - RUNS)
        embd = next((t.type_name for t in g.tensors if t.name == "token_embd.weight"), "?")
        if other:
            m.why = f"{', '.join(other)} matrices: litor-dense runs Q2_K..Q6_K, Q5_0, Q8_0, IQ4_NL, IQ4_XS"
        elif embd not in EMBEDS:
            m.why = f"a {embd} token table: litor-dense reads K-quant (not Q6_K), Q8_0 and IQ tables"
    return m

class Catalog:

    def __init__(self, default_path, default_name: str, default_tokenizer, dirs, cache_root, base_args: list[str],
                 family: str = "qwen35", custom_dirs: list[str] | None = None,
                 auto_entries: list[tuple[str, Path]] | None = None):
        self.default_path = Path(os.path.abspath(str(default_path)))
        try:
            self.default_real = os.path.normcase(str(self.default_path.resolve()))
        except OSError:
            self.default_real = os.path.normcase(str(self.default_path))
        self.default_name = default_name
        self.default_tokenizer = Path(default_tokenizer)
        self.auto_entries: list[tuple[str, Path]] = list(auto_entries or [])
        self.base_dirs = [Path(d) for d in dirs if d]
        self.custom_dirs = [Path(os.path.abspath(os.path.expanduser(str(d)))) for d in (custom_dirs or ()) if d]
        self.dirs = self._merged_dirs()
        self.cache_root = Path(cache_root)
        self.base_args = list(base_args)
        self.family = family
        self._seen: dict[Path, tuple[tuple[tuple[float, int], ...], Model]] = {}
        self._lock = threading.Lock()

    def _merged_dirs(self) -> list[Path]:
        pairs = [("base", p) for p in self.base_dirs]
        pairs += [(src, p) for src, p in self.auto_entries]
        pairs += [("custom", p) for p in self.custom_dirs]
        return [p for _, p in _dedup_dirs(pairs)]

    def set_custom_dirs(self, custom_dirs: list[str]) -> None:
        with self._lock:
            self.custom_dirs = [Path(os.path.abspath(os.path.expanduser(str(d)))) for d in (custom_dirs or ()) if d]
            self.dirs = self._merged_dirs()

    def dir_entries(self) -> dict:
        with self._lock:
            custom = [{"path": str(p), "exists": p.is_dir()} for p in self.custom_dirs]
            custom_keys = {_norm_key(p) for p in self.custom_dirs}
            auto_pairs = list(self.auto_entries) or [("Auto", p) for p in self.base_dirs]
            auto = [
                {"source": src, "path": str(p), "exists": p.is_dir()}
                for src, p in _dedup_dirs(auto_pairs)
                if _norm_key(p) not in custom_keys
            ]
        return {"custom": custom, "auto": auto}

    def _is_default(self, p: Path) -> bool:
        try:
            return os.path.normcase(str(p.resolve())) == self.default_real
        except OSError:
            return os.path.normcase(str(p)) == self.default_real

    def models(self) -> list[Model]:
        by_real: dict[str, Path] = {self.default_real: self.default_path}
        aliases: dict[str, str] = {}
        with self._lock:
            scan_dirs = list(self.dirs)
        for d in scan_dirs:
            if not d.is_dir():
                continue
            for label, bp in ollama_ggufs(d):
                key = _norm_key(bp)
                if key not in by_real:
                    by_real[key] = bp
                    aliases[key] = label
            for root, subdirs, files in os.walk(d):
                if len(Path(root).relative_to(d).parts) >= DEPTH:
                    subdirs[:] = []
                subdirs[:] = [
                    x for x in subdirs
                    if x.lower() not in (".git", "node_modules", ".internal", "__pycache__", ".venv", "venv", "llama.cpp", "build", "blobs")
                ]
                for f in files:
                    if not f.lower().endswith(".gguf") or f.lower().startswith("mmproj"):
                        continue
                    p = Path(root) / f
                    sno, stot, _, _ = split_info(p)
                    if stot > 1 and sno != 1:
                        continue
                    key = _norm_key(p)
                    if key not in by_real or (not by_real[key].name.lower().endswith(".gguf") and f.lower().endswith(".gguf")):
                        by_real[key] = p
        paths = set(by_real.values())
        out = []
        with self._lock:
            for p in sorted(paths, key=lambda p: (not self._is_default(p), str(p).lower())):
                try:
                    sig = _split_sig(p)
                except OSError:
                    continue
                seen = self._seen.get(p)
                if seen is None or seen[0] != sig:
                    seen = self._seen[p] = (sig, read(p, self.family))
                out.append(seen[1])
        stems = [aliases.get(_norm_key(m.path), split_info(m.path)[2]) for m in out]
        for m, nm in zip(out, stems):
            m.id = (self.default_name if self._is_default(m.path) else
                    nm if stems.count(nm) == 1 else f"{m.path.parent.name}/{nm}")
        return out

    def get(self, name) -> Model | None:
        return next((m for m in self.models() if m.id == name), None) if isinstance(name, str) else None

    def engine_args(self, model: Model) -> list[str]:
        inkling = self.family == "inkling2"
        is_lfm2 = model.arch in ("lfm2moe", "lfm2")
        is_qwen35 = model.arch == "qwen35"
        is_qwen4 = model.arch == "qwen4exp"
        drop = ("-m", "--model", "--mtp") + (("--attn-quant", "--expert-min") if inkling else ())
        if is_qwen35 or is_qwen4:
            drop += (
                "--vram-reserve-mib", "--conversation-cache-mib", "--conversation-cache-slots",
                "--embed-swap", "--spec", "--kv", "--prefill",
            )
        drop_flags = ("--vision", "--vram-elastic") if (is_lfm2 or is_qwen35 or is_qwen4) else ()
        args, i = [], 0
        while i < len(self.base_args):
            if self.base_args[i] in drop:
                i += 2
                continue
            if self.base_args[i] in drop_flags:
                i += 1
                continue
            args.append(self.base_args[i])
            i += 1
        args = ["-m", str(model.path), *args]
        if is_qwen35:
            return args + ["--spec", "4", "--kv", "q8", "--prefill", "1024"]
        if is_qwen4:
            from .runtime_profiles import qwen4_prefill_chunk
            return args + ["--spec", "4", "--kv", "q8", "--prefill", str(qwen4_prefill_chunk())]
        if is_lfm2:
            return args
        if inkling:
            return args + inkling_args(model.iq3)
        default = self.get(self.default_name)
        if not model.mtp and default is not None and default.mtp and default.embd == model.embd:
            args += ["--mtp", str(default.path)]
        if default is not None and model.vocab != default.vocab and "--draft-vocab" in args:
            j = args.index("--draft-vocab")
            del args[j:j + 2]
        return args

    def tokenizer_dir(self, model: Model) -> Path:
        if self._is_default(model.path):
            return self.default_tokenizer
        out = self.cache_root / re.sub(r"[^\w.-]+", "_", model.id)
        vocab = out / "tokenizer" / "vocab.json"
        if not vocab.exists() or vocab.stat().st_mtime < model.path.stat().st_mtime:
            from server import litor_tokenizer
            print(f"[litor] reading {model.id}'s tokenizer and chat template from its GGUF ...", flush=True)
            litor_tokenizer.extract(str(model.path), str(out))
        return out / "tokenizer"
