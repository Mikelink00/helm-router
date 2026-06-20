#!/usr/bin/env python3
"""
helm/router.py — Smart backend routing layer.

Routes tasks to the optimal backend based on task type, context size, and priority.
Defaults to cheap/local, escalates on capability need.

Backends:
  - groq:        Groq Llama 3.3 70B API. Fast (~2-5s). ~8K practical context. Needs GROQ_API_KEY.
  - ollama:      Local model (e.g. Qwen 2.5 Coder). No limits, private, no key. Configurable URL.
  - antigravity: OPTIONAL/experimental. Free Gemini via desktop-app UI automation, ~1M context, slow.

Usage:
    from helm.router import route, ask

    backend = route("code_complete")                         # → "ollama"
    backend = route("analyze_large", context_chars=50000)    # → "antigravity"

    result = ask("Summarize this function", task_type="summarize_short")
    result = ask("Review this code", files=["server.py"])

CLI:
    python3 -m helm.router route code_complete
    python3 -m helm.router route analyze_large --context 50000
    python3 -m helm.router ask "What does this function do?" --type summarize_short
    python3 -m helm.router ask "Review this" --file server.py
"""

import json
import sys
import time

from . import groq_client
from . import antigravity_backend
from .paths import ollama_url, resolve

# ── Routing table ────────────────────────────────────────────────────────────

# Context threshold: above this, groq can't comfortably handle it
GROQ_CONTEXT_LIMIT = 8000

# Task type → preferred backend(s)
ROUTE_TABLE = {
    # Quick tasks → groq (fast, good enough)
    "quick_fact":       "groq",
    "format":           "groq",
    "summarize_short":  "groq",
    "memory":           "groq",
    "inbox":            "groq",

    # Code tasks → ollama (local, private, no limits)
    "code_complete":    "ollama",
    "code_transform":   "ollama",
    "lint":             "ollama",

    # Large context / deep work → antigravity (1M context)
    "deep_creative":    "antigravity",
    "research":         "antigravity",

    # Context-dependent: large → antigravity, small → groq
    "analyze_large":    "context_dependent",
    "code_review":      "context_dependent",
    "codebase_qa":      "context_dependent",

    # Multi-backend consensus
    "consensus":        ["groq", "ollama"],
}


def route(task_type, context_chars=0, priority="normal"):
    """
    Return the best backend name for a given task.

    Args:
        task_type: One of the known task types, or any string.
        context_chars: Approximate size of the input context.
        priority: "normal", "fast" (prefer groq), "quality" (prefer antigravity).

    Returns:
        str or list: Backend name ("groq", "ollama", "antigravity") or list for consensus.
    """
    # Priority overrides
    if priority == "fast" and task_type != "consensus":
        return "groq"

    if priority == "quality" and task_type != "consensus":
        return "antigravity"

    # Lookup in routing table
    target = ROUTE_TABLE.get(task_type)

    if target == "context_dependent":
        return "antigravity" if context_chars > GROQ_CONTEXT_LIMIT else "groq"

    if target is not None:
        return target

    # Unknown task type — route by context size
    if context_chars > GROQ_CONTEXT_LIMIT:
        return "antigravity"
    return "groq"


# ── Auto-detection ───────────────────────────────────────────────────────────

_CODE_KEYWORDS = {"function", "def ", "class ", "import ", "return ", "const ", "var ", "let "}
_REVIEW_KEYWORDS = {"review", "analyze", "explain", "audit", "check"}
_CREATIVE_KEYWORDS = {"write", "create", "draft", "compose", "design"}


def _detect_task_type(prompt, files=None, context_chars=0):
    """Infer task type from prompt content. Simple heuristic — no LLM needed."""
    lower = prompt.lower()
    total_context = context_chars

    # If files provided, estimate their size
    if files:
        for f in files:
            p = resolve(f)
            if p.exists():
                total_context += p.stat().st_size

    # Large context = probably analysis
    if total_context > GROQ_CONTEXT_LIMIT:
        if any(kw in lower for kw in _REVIEW_KEYWORDS):
            return "code_review", total_context
        return "analyze_large", total_context

    # Short prompt, no files = quick task
    if len(prompt) < 100 and not files:
        return "quick_fact", total_context

    # Code-related
    if any(kw in lower for kw in {"refactor", "transform", "convert", "rewrite"}):
        return "code_transform", total_context
    if any(kw in lower for kw in {"complete", "implement", "code", "function"}):
        return "code_complete", total_context
    if any(kw in lower for kw in {"lint", "fix", "error", "bug"}):
        return "lint", total_context

    # Review / analysis
    if any(kw in lower for kw in _REVIEW_KEYWORDS):
        return "code_review", total_context

    # Creative
    if any(kw in lower for kw in _CREATIVE_KEYWORDS):
        if total_context > 4000:
            return "deep_creative", total_context
        return "summarize_short", total_context

    # Summarize
    if "summar" in lower:
        return "summarize_short", total_context

    # Default: format/quick
    return "quick_fact", total_context


# ── Unified ask() ────────────────────────────────────────────────────────────

def ask(prompt, task_type="auto", files=None, priority="normal", system="", timeout=90):
    """
    Unified entry point: route to the right backend and return the response.

    Args:
        prompt: The question/task.
        task_type: Explicit type or "auto" to detect from prompt.
        files: Optional list of file paths to include as context.
        priority: "normal", "fast", "quality".
        system: Optional system prompt (groq/ollama only).
        timeout: Max seconds to wait.

    Returns:
        dict: {text, backend, elapsed, source, task_type}
    """
    # Auto-detect task type if needed
    context_chars = 0
    if task_type == "auto":
        task_type, context_chars = _detect_task_type(prompt, files=files)
    else:
        # Still compute context size for routing
        if files:
            for f in files:
                p = resolve(f)
                if p.exists():
                    context_chars += p.stat().st_size

    # Route
    backend = route(task_type, context_chars=context_chars, priority=priority)

    # Consensus = multi-backend
    if isinstance(backend, list):
        from .brains import consensus
        result = consensus(prompt, backends=backend, system=system)
        result["backend"] = backend
        result["task_type"] = task_type
        result["source"] = "router"
        return result

    # Build full prompt with file contents
    full_prompt = prompt
    if files:
        parts = []
        for f in files:
            p = resolve(f)
            if p.exists():
                content = p.read_text(errors="replace")
                if len(content) > 500_000:
                    content = content[:500_000] + "\n[truncated at 500K chars]"
                parts.append(f"--- {p.name} ({len(content)} chars) ---\n{content}")
        if parts:
            full_prompt = "\n\n".join(parts) + f"\n\n{prompt}"

    # Dispatch to the right backend
    start = time.time()

    if backend == "groq":
        result = _ask_groq(full_prompt, system=system)
    elif backend == "ollama":
        result = _ask_ollama(full_prompt, system=system, timeout=timeout)
    elif backend == "antigravity":
        result = _ask_antigravity(full_prompt, timeout=timeout)
    else:
        result = {"error": f"Unknown backend: {backend}"}

    elapsed = round(time.time() - start, 1)
    result["backend"] = backend
    result["elapsed"] = elapsed
    result["task_type"] = task_type
    result["source"] = "router"
    return result


# ── Backend callers ──────────────────────────────────────────────────────────

def _ask_groq(prompt, system=""):
    """Call Groq via the self-contained groq_client."""
    try:
        text = groq_client.call(
            "complex", prompt,
            system_prompt=system or "Answer concisely and precisely.",
            temperature=0.2, max_tokens=2000,
        )
        return {"text": text.strip(), "model": "llama-3.3-70b-versatile"}
    except Exception as e:
        return {"error": str(e)}


# Optional stable facts injected into the local (Ollama) backend's system prompt.
# Override or clear via the HELM_OLLAMA_CONTEXT env var.
import os as _os
_OLLAMA_CONTEXT = _os.environ.get(
    "HELM_OLLAMA_CONTEXT",
    "Answer precisely. Prefer concrete, runnable answers over generalities.",
)


def _ask_ollama(prompt, system="", model=None, timeout=60):
    """Call a local Ollama server with optional stable context injection."""
    import urllib.request
    model = model or _os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
    try:
        effective_system = f"{_OLLAMA_CONTEXT}\n\n{system}" if system else _OLLAMA_CONTEXT
        messages = [{"role": "system", "content": effective_system}]
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": model, "messages": messages, "stream": False,
            "options": {"num_predict": 2000, "temperature": 0.2},
        }).encode()
        req = urllib.request.Request(
            f"{ollama_url()}/api/chat", data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = json.loads(resp.read().decode()).get("message", {}).get("content", "")
        return {"text": text.strip(), "model": model}
    except Exception as e:
        return {"error": str(e)}


def _ask_antigravity(prompt, timeout=90):
    """Call the optional/experimental Antigravity backend via the adapter."""
    result = antigravity_backend.chat(prompt, timeout=timeout, file_output=True)
    if "error" in result:
        return result
    return {"text": result.get("text", ""), "model": result.get("model", "gemini-3.1-pro")}


# ── CLI ──────────────────────────────────────────────────────────────────────

def _cli():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python3 -m helm.router route <task_type> [--context N]")
        print("  python3 -m helm.router ask 'prompt' [--type task_type] [--file path] [--priority fast|quality]")
        print()
        print("Task types:", ", ".join(sorted(ROUTE_TABLE.keys())))
        sys.exit(1)

    command = sys.argv[1]

    if command == "route":
        task_type = sys.argv[2]
        context = 0
        for i, a in enumerate(sys.argv):
            if a == "--context" and i + 1 < len(sys.argv):
                context = int(sys.argv[i + 1])
        result = route(task_type, context_chars=context)
        print(json.dumps({"task_type": task_type, "backend": result, "context_chars": context}, indent=2))

    elif command == "ask":
        prompt = sys.argv[2]
        task_type = "auto"
        files = []
        priority = "normal"
        for i, a in enumerate(sys.argv):
            if a == "--type" and i + 1 < len(sys.argv):
                task_type = sys.argv[i + 1]
            elif a == "--file" and i + 1 < len(sys.argv):
                files.append(sys.argv[i + 1])
            elif a == "--priority" and i + 1 < len(sys.argv):
                priority = sys.argv[i + 1]

        result = ask(prompt, task_type=task_type, files=files or None, priority=priority)
        print(json.dumps(result, indent=2))
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    _cli()
