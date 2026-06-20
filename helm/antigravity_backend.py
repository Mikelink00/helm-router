"""
helm/antigravity_backend.py — Optional adapter for the experimental Antigravity backend.

The Antigravity backend drives the Google Antigravity desktop app via UI automation
(screen capture + OCR + simulated keystrokes) to get free Gemini calls. It is a fun
but non-portable hack: it only runs on macOS with the Antigravity app installed and a
bunch of native dependencies (pyobjc Quartz/Vision). See experimental/README.md.

This adapter isolates that dependency so the core router/brains/run modules can treat
Antigravity as an optional backend: if it cannot be imported (which is the normal case
for a fresh clone), every call returns a clean {"error": ...} instead of crashing.
"""

import importlib
import os
import sys
from pathlib import Path

# Allow `import antigravity` to resolve to the experimental module shipped in this repo.
_EXPERIMENTAL = Path(__file__).resolve().parent.parent / "experimental"
if _EXPERIMENTAL.is_dir() and str(_EXPERIMENTAL) not in sys.path:
    sys.path.insert(0, str(_EXPERIMENTAL))


def _load():
    """Import the experimental antigravity module, or return None if unavailable."""
    if os.environ.get("HELM_DISABLE_ANTIGRAVITY"):
        return None
    try:
        return importlib.import_module("antigravity")
    except Exception:
        return None


def is_available() -> bool:
    """True only if the module imports AND the desktop app is currently running."""
    mod = _load()
    if mod is None:
        return False
    try:
        return bool(mod.is_running())
    except Exception:
        return False


def chat(prompt, timeout=90, file_output=False):
    """Single-turn call to Antigravity. Returns {text, model} or {error}."""
    mod = _load()
    if mod is None:
        return {"error": "Antigravity backend not installed (see experimental/README.md)"}
    try:
        if not mod.is_running():
            return {"error": "Antigravity app is not running"}
        return mod.chat(prompt, timeout=timeout, file_output=file_output)
    except Exception as e:
        return {"error": str(e)}
