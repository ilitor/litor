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
DEPTH = 5

INKLING_EXPERTS = {6, 7, 8, 12, 13, 16, 17, 18, 19, 20, 22, 39, 40, 42}
LFM2_MATS = {0, 1, 2, 6, 8, 11, 12, 13, 14, 20, 23, 30}
LFM2_EXPERTS = {8, 12, 13, 14}
QWEN35_MATS = {0, 2, 42}
QWEN35_EMBD = {0, 1, 2, 8, 12, 14, 30, 42}
CLIPSTRAL_TYPES = {0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 39, 40, 42}

def hf_hub_dir() -> Path | None:
    env = os.environ.get
    p = env("HF_HUB_CACHE") or (Path(env("HF_HOME")) / "hub" if env("HF_HOME") else Path.home() / ".cache" / "huggingface" / "hub")
    p = Path(p)
    return p if p.is_dir() else None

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

def lmstudio_dir() -> Path | None:
    home = Path.home() / ".lmstudio"
    try:
        folder = json.loads((home / "settings.json").read_text(encoding="utf-8")).get("downloadsFolder")
    except (OSError, ValueError, AttributeError):
        folder = None
    path = Path(folder) if folder else home / "models"
    return path if path.is_dir() else None

def read(path: Path, family: str = "qwen35") -> Model:
    from server.gguf_reader import GGUFFile
    engine = "litor-engine" if family == "inkling2" else "litor-dense"
    m = Model(id=path.stem, path=path, size=path.stat().st_size)
    if SPLIT.search(path.name):
        m.why = f"split into several files: {engine} reads one"
        return m
    try:
        g = GGUFFile(path)
    except (OSError, ValueError, KeyError, UnicodeError, struct.error) as e:
        m.why = f"its header could not be read ({e})"
        return m
    md = g.metadata
    m.arch = str(md.get("general.architecture") or "")
    m.vocab = len(md.get("tokenizer.ggml.tokens") or [])
    m.embd = int(md.get(f"{m.arch}.embedding_length") or 0)
    m.mtp = md.get("qwen35.nextn_predict_layers") == 1
    if m.arch == "mistral_contrastive":
        m.kind = "embed"
        names = {t.name for t in g.tensors}
        bad = sorted({t.type_name for t in g.tensors if t.type_id not in CLIPSTRAL_TYPES})
        if "text_model.embed_tokens.weight" not in names or "vision_model.patch_conv.weight" not in names:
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
                m.why = "geometría qwen35 no soportada por litor-engine (requiere head 256, state 128, conv 4)"
            elif bad_m:
                m.why = f"matrices en {', '.join(bad_m)}: litor-engine qwen35 ejecuta Q2_0 y Q4_0"
            elif embd_t is not None and embd_t.type_id not in QWEN35_EMBD:
                m.why = f"tabla de embeddings {embd_t.type_name} no soportada en qwen35"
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
        experts = [t for t in g.tensors if t.name.endswith("_exps.weight") and len(t.shape) == 3]
        bad = sorted({t.type_name for t in experts if t.type_id not in INKLING_EXPERTS})
        m.iq3 = any(t.type_id == 18 for t in experts)
        if m.arch not in ("inkling2", "inkling2_loop"):
            m.why = f"architecture {m.arch or '?'}: litor-engine runs inkling2, qwen35, lfm2moe and mistral_contrastive"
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
                 family: str = "qwen35"):
        self.default_path = Path(os.path.abspath(str(default_path)))
        try:
            self.default_real = os.path.normcase(str(self.default_path.resolve()))
        except OSError:
            self.default_real = os.path.normcase(str(self.default_path))
        self.default_name = default_name
        self.default_tokenizer = Path(default_tokenizer)
        self.dirs = [Path(d) for d in dirs if d]
        self.cache_root = Path(cache_root)
        self.base_args = list(base_args)
        self.family = family
        self._seen: dict[Path, tuple[float, int, Model]] = {}
        self._lock = threading.Lock()

    def _is_default(self, p: Path) -> bool:
        try:
            return os.path.normcase(str(p.resolve())) == self.default_real
        except OSError:
            return os.path.normcase(str(p)) == self.default_real

    def models(self) -> list[Model]:
        by_real: dict[str, Path] = {self.default_real: self.default_path}
        for d in self.dirs:
            if not d.is_dir():
                continue
            for root, subdirs, files in os.walk(d):
                if len(Path(root).relative_to(d).parts) >= DEPTH:
                    subdirs[:] = []
                for f in files:
                    if not f.lower().endswith(".gguf") or f.lower().startswith("mmproj"):
                        continue
                    p = Path(root) / f
                    try:
                        key = os.path.normcase(str(p.resolve()))
                    except OSError:
                        key = os.path.normcase(str(p))
                    if key not in by_real or (not by_real[key].name.lower().endswith(".gguf") and f.lower().endswith(".gguf")):
                        by_real[key] = p
        paths = set(by_real.values())
        out = []
        with self._lock:
            for p in sorted(paths, key=lambda p: (not self._is_default(p), str(p).lower())):
                try:
                    st = p.stat()
                except OSError:
                    continue
                seen = self._seen.get(p)
                if seen is None or seen[:2] != (st.st_mtime, st.st_size):
                    seen = self._seen[p] = (st.st_mtime, st.st_size, read(p, self.family))
                out.append(seen[2])
        stems = [m.path.stem for m in out]
        for m in out:
            m.id = (self.default_name if self._is_default(m.path) else
                    m.path.stem if stems.count(m.path.stem) == 1 else f"{m.path.parent.name}/{m.path.stem}")
        return out

    def get(self, name) -> Model | None:
        return next((m for m in self.models() if m.id == name), None) if isinstance(name, str) else None

    def engine_args(self, model: Model) -> list[str]:
        inkling = self.family == "inkling2"
        is_lfm2 = model.arch in ("lfm2moe", "lfm2")
        is_qwen35 = model.arch == "qwen35"
        drop = ("-m", "--model", "--mtp") + (("--attn-quant", "--expert-min") if inkling else ())
        if is_qwen35:
            drop += (
                "--vram-reserve-mib", "--conversation-cache-mib", "--conversation-cache-slots",
                "--batch", "--slots", "--parallel", "--embed-swap", "--spec", "--kv", "--prefill",
            )
        drop_flags = ("--vision", "--vram-elastic") if (is_lfm2 or is_qwen35) else ()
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
