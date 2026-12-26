"""Configuration loading, path resolution, and document priority rules."""
from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import Any

CONFIG_NAME = "octoracle.config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    # Knowledge base directory (relative to the config directory unless absolute).
    "docs_dir": ".",
    # Local SQLite index location (relative to the config directory unless absolute).
    "index_path": ".octoracle/index.sqlite",
    # Glob patterns of files/directories to skip when indexing (matched against
    # paths relative to docs_dir and against bare filenames).
    "exclude_patterns": [".*", "__pycache__/*", ".octoracle/*"],
    # Number of retrieved excerpts to send to the LLM.
    "top_k": 5,
    # Chunking parameters (characters).
    "chunk_size": 1400,
    "chunk_overlap": 200,
    # Document priority in 3 categories. Patterns are globs matched against the
    # file's path relative to docs_dir (and also against its bare filename).
    # Checked in order: high, medium, low. Unmatched files get "medium" weight.
    # With no patterns configured, all documents have equal priority.
    "priority": {
        "weights": {"high": 1.5, "medium": 1.0, "low": 0.6},
        "high": [],
        "medium": [],
        "low": [],
    },
    # Optional topic-specific retrieval tuning (empty by default).
    "synonyms": {},
    "boost_phrases": [],
    "shortcut_boost_patterns": [],
    "section_boost_phrases": [],
    # Prompt identity (optional domain description, e.g. "the Elektron Octatrack").
    "assistant_name": "Octoracle",
    "domain": "",
    # Progress indicator while the LLM generates.
    "heartbeat": True,
    "heartbeat_interval": 0.2,
    # LLM backend configuration.
    "llm": {
        # Supported: "llama-cli" (one-shot local llama.cpp), "openai"
        # (OpenAI-compatible HTTP API), "command" (any CLI with {prompt}).
        "backend": "llama-cli",
        "llama_bin": "llama",
        "hf_model": "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M",
        "model_path": "",
        "ctx_size": 8192,
        "n_predict": 450,
        "temp": 0.1,
        "extra_args": ["--single-turn", "--simple-io", "--no-display-prompt"],
        "base_url": "http://127.0.0.1:8080/v1",
        "model": "local-model",
        "api_key": "",
        "temperature": 0.2,
        "timeout": 600,
        "command": [],
    },
}


def find_config_dir() -> Path:
    """Prefer a config in cwd, otherwise the directory containing this package."""
    cwd = Path.cwd()
    if (cwd / CONFIG_NAME).exists():
        return cwd
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    base = find_config_dir()
    path = Path(config_path) if config_path else (base / CONFIG_NAME)
    cfg: dict[str, Any] = json.loads(json.dumps(DEFAULT_CONFIG))  # deep copy
    if path.exists():
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        _merge(cfg, user)
        # Backwards compatibility with older configs using authoritative_weights.
        legacy = user.get("authoritative_weights")
        if isinstance(legacy, dict) and legacy:
            cfg["priority"]["high"] = list(cfg["priority"]["high"]) + [
                f"*{name}" if "/" not in name else name for name in legacy
            ]
    cfg["_config_dir"] = str(base)
    cfg["_config_path"] = str(path)
    return cfg


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = value


def resolve_path(cfg: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(cfg["_config_dir"]) / p


def write_default_config(path: Path) -> None:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def priority_category(cfg: dict[str, Any], doc: str) -> str:
    """Return 'high', 'medium' or 'low' for a document path (or 'medium' if unmatched)."""
    priority = cfg.get("priority") or {}
    doc_lower = doc.lower()
    name_lower = Path(doc).name.lower()
    for category in ("high", "medium", "low"):
        for pattern in priority.get(category) or []:
            pat = str(pattern).lower()
            if fnmatch.fnmatch(doc_lower, pat) or fnmatch.fnmatch(name_lower, pat):
                return category
    return "medium"


def priority_weight(cfg: dict[str, Any], doc: str) -> float:
    weights = (cfg.get("priority") or {}).get("weights") or {}
    category = priority_category(cfg, doc)
    return float(weights.get(category, 1.0))
