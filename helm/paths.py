"""
helm/paths.py — Configurable, project-agnostic path resolution.

Helm does not assume any particular monorepo layout. File paths passed to the
router/brains are resolved relative to HELM_BASE_DIR (defaults to the current
working directory). Intermediate results are written under HELM_RESULTS_DIR
(defaults to ./.helm/results).
"""

import os
from pathlib import Path


def base_dir() -> Path:
    """Root for resolving relative file paths. Defaults to cwd."""
    return Path(os.environ.get("HELM_BASE_DIR", Path.cwd())).expanduser()


def results_dir() -> Path:
    """Where intermediate task/result files are written."""
    d = Path(os.environ.get("HELM_RESULTS_DIR", base_dir() / ".helm" / "results")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def ollama_url() -> str:
    """Ollama base URL. Default uses 127.0.0.1 (localhost can resolve to IPv6)."""
    return os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")


def resolve(path) -> Path:
    """Resolve a path relative to base_dir() if it is not absolute."""
    p = Path(path)
    if not p.is_absolute():
        p = base_dir() / p
    return p
