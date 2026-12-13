"""Configuration loading. `INVEST_DATA` overrides the data directory (used by tests)."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    if os.environ.get("INVEST_DATA"):
        d = Path(os.environ["INVEST_DATA"])
        cfg["data_dir"] = str(d)
        cfg["index_dir"] = str(d / "index")
    cfg = _merge(cfg, overrides or {})
    for k in ("data_dir", "index_dir"):
        p = Path(cfg[k])
        cfg[k] = str(p if p.is_absolute() else ROOT / p)
    for sec, k in (("intent", "model_dir"), ("llm", "cache_dir")):
        p = Path(cfg[sec][k])
        cfg[sec][k] = str(p if p.is_absolute() else ROOT / p)
    return cfg
