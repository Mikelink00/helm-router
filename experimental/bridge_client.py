#!/usr/bin/env python3
"""
bridge_client.py — Python client for the helm-bridge VS Code extension.

Calls the local HTTP server on port 7891 that the extension runs inside Antigravity.
No API key needed — uses Antigravity's own Gemini auth.

Usage:
  from bridge_client import chat, health, is_available

  if is_available():
      result = chat([{"role": "user", "content": "hello"}])
      print(result["text"])
"""

import json
import os
import urllib.request
import urllib.error
from pathlib import Path

STATE_FILE = Path(os.environ.get("HELM_BRIDGE_STATE", Path.cwd() / ".helm" / "ag-bridge.json"))
BASE_URL   = "http://127.0.0.1:7891"
TIMEOUT    = 120  # seconds — Gemini can take a while on complex prompts


def _get(path, timeout=10):
    req = urllib.request.Request(f"{BASE_URL}{path}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _post(path, data, timeout=TIMEOUT):
    payload = json.dumps(data).encode()
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def is_available(fast=True) -> bool:
    """Check if the bridge is up. Fast=True just checks state file, False does HTTP ping."""
    if fast and STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text())
            if not state.get("active"):
                return False
        except Exception:
            pass
    try:
        _get("/health", timeout=3)
        return True
    except Exception:
        return False


def health() -> dict:
    """Get bridge health + available model list."""
    return _get("/health", timeout=5)


def models() -> list:
    """List available LM models."""
    return _get("/models", timeout=5)


def chat(
    messages: list,
    model: str = None,
    max_tokens: int = 4000,
    temperature: float = 0.2,
) -> dict:
    """
    Send a chat request to Gemini via the bridge.

    messages: [{"role": "system"|"user"|"assistant", "content": "..."}]
    Returns: {"text": "...", "model": "...", "vendor": "..."}
    """
    payload = {"messages": messages, "maxTokens": max_tokens, "temperature": temperature}
    if model:
        payload["model"] = model
    return _post("/chat", payload)


if __name__ == "__main__":
    import sys

    if not is_available(fast=False):
        print("Bridge not available. Is Antigravity running with the extension installed?")
        print("See experimental/README.md for the bridge extension setup.")
        sys.exit(1)

    h = health()
    print(f"Bridge up on :{h['port']}")
    print(f"Models: {h['models']}")

    # Quick smoke test
    result = chat([
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user",   "content": "What is 2+2? One sentence."},
    ])
    print(f"\nModel: {result['model']}")
    print(f"Response: {result['text']}")
