from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from litor_ctl import loopback
from litor_ctl.childenv import quiet_crash_env
from litor_ctl.tune_engine import EngineMeasurement, MeasurementError, process_tree_peak_mib

def make_api_measure(*, python: Path | str, serve_dir: Path, config_path: Path, prompt: str,
                     max_new: int, expect: str | None = None, port: int = 8123,
                     boot_timeout_s: float = 900.0,
                     request_timeout_s: float = 900.0):
    import tempfile

    from litor_ctl.tune_apply import apply_args_to_config, args_to_argv

    base = json.loads(Path(config_path).read_text(encoding="utf-8"))

    def measure(candidate) -> dict[str, float]:
        args = getattr(candidate, "args", candidate)
        candidate_cfg = apply_args_to_config(base, args_to_argv(args) if isinstance(args, dict) else list(args))
        with tempfile.NamedTemporaryFile("w", prefix="litor-tune-candidate-", suffix=".json",
                                         delete=False, encoding="utf-8") as fh:
            json.dump(candidate_cfg, fh, indent=1)
            path = Path(fh.name)
        harness = ApiHarness(python=python, serve_dir=serve_dir, config_path=path, port=port,
                             boot_timeout_s=boot_timeout_s, request_timeout_s=request_timeout_s)
        try:
            harness.start()
            return harness.measure(prompt=prompt, max_new=max_new, expect=expect).to_metrics()
        finally:
            harness.close()
            try:
                path.unlink()
            except OSError:
                pass

    return measure
