#!/usr/bin/env python3
"""
helm/brains.py — Multi-backend orchestration layer.

Three capabilities:
  1. Long-context offloading: route large inputs to Antigravity (~1M context) [experimental]
  2. Parallel consensus: query multiple backends, compare answers
  3. Two-way dispatch: send a task to Antigravity's agent mode via UI [experimental]

Groq + Ollama work out of the box. Antigravity is optional (see experimental/README.md);
offload() and dispatch_agent() return a clean error dict if it is not installed/running.

Usage:
    from helm.brains import offload, consensus, dispatch_agent

    result = consensus("Is this SQL query safe?", backends=["groq", "ollama"])
    result = offload("Summarize this codebase", files=["server.py"])   # needs antigravity

CLI:
    python3 -m helm.brains consensus "What is 2+2?"
    python3 -m helm.brains consensus "Pick a sort algorithm" --backends groq,ollama
    python3 -m helm.brains offload "Summarize this file" --file server.py
    python3 -m helm.brains dispatch "Find all TODO comments in src/"
"""

import json
import sys
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import groq_client
from . import antigravity_backend
from .paths import ollama_url, resolve, results_dir


# ═══════════════════════════════════════════════════════════════════════════════
# 1. LONG-CONTEXT OFFLOADING  (Antigravity — experimental/optional)
# ═══════════════════════════════════════════════════════════════════════════════

def offload(prompt, files=None, timeout=90, file_output=True):
    """
    Send a large-context task to the Antigravity backend (Gemini, ~1M context).

    Reads file contents, bundles them with the prompt, sends via the UI bridge.
    Use this when input exceeds what Groq/Ollama can handle.

    Returns: {text, ...} or {"error": ...} if Antigravity is unavailable.
    """
    if not antigravity_backend.is_available():
        return {"error": "Antigravity backend unavailable (see experimental/README.md)"}

    parts = []
    files_included = []
    if files:
        for f in files:
            path = resolve(f)
            if path.exists():
                content = path.read_text(errors="replace")
                if len(content) > 500_000:
                    content = content[:500_000] + "\n[truncated at 500K chars]"
                parts.append(f"Here's {path.name} ({len(content)} chars):\n\n{content}")
                files_included.append(str(path.name))
            else:
                parts.append(f"(couldn't find {f})")

    full_prompt = prompt
    if parts:
        full_prompt = "\n\n".join(parts) + f"\n\n{prompt}"

    result = antigravity_backend.chat(full_prompt, timeout=timeout, file_output=file_output)
    result["files_included"] = files_included
    result["prompt_size"] = len(full_prompt)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PARALLEL CONSENSUS
# ═══════════════════════════════════════════════════════════════════════════════

def _call_groq_simple(prompt, system=""):
    """Call Groq directly for consensus."""
    try:
        response = groq_client.call(
            "complex", prompt,
            system_prompt=system or "Answer concisely and precisely.",
            temperature=0.2, max_tokens=1000,
        )
        return {"text": response.strip(), "backend": "groq", "model": "llama-3.3-70b-versatile"}
    except Exception as e:
        return {"error": str(e), "backend": "groq"}


def _call_ollama_simple(prompt, system="", model=None):
    """Call a local Ollama server directly for consensus."""
    import urllib.request
    import os
    model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
    try:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = json.dumps({
            "model": model, "messages": messages, "stream": False,
            "options": {"num_predict": 1000, "temperature": 0.2},
        }).encode()
        req = urllib.request.Request(
            f"{ollama_url()}/api/chat", data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            text = json.loads(resp.read().decode()).get("message", {}).get("content", "")
        return {"text": text.strip(), "backend": "ollama", "model": model}
    except Exception as e:
        return {"error": str(e), "backend": "ollama"}


def _call_antigravity_simple(prompt):
    """Call the optional Antigravity backend for consensus."""
    result = antigravity_backend.chat(prompt, timeout=45)
    result.setdefault("backend", "antigravity")
    return result


def consensus(prompt, backends=None, system=""):
    """
    Query multiple backends in parallel, compare answers.

    Returns: {
        answers: [{backend, text, model}...],
        agree: bool,
        confidence: float (0-1),
        elapsed: float,
        summary: str
    }
    """
    if backends is None:
        backends = ["groq", "ollama"]

    callers = {
        "antigravity": lambda: _call_antigravity_simple(prompt),
        "groq": lambda: _call_groq_simple(prompt, system),
        "ollama": lambda: _call_ollama_simple(prompt, system),
    }

    start = time.time()
    answers = []

    with ThreadPoolExecutor(max_workers=max(1, len(backends))) as pool:
        futures = {}
        for backend in backends:
            if backend in callers:
                futures[pool.submit(callers[backend])] = backend

        for future in as_completed(futures):
            answers.append(future.result())

    elapsed = round(time.time() - start, 1)

    # Compare answers — simple word overlap heuristic
    valid = [a for a in answers if "text" in a and a["text"]]
    if len(valid) < 2:
        return {
            "answers": answers,
            "agree": None,
            "confidence": 0.0,
            "elapsed": elapsed,
            "summary": f"Only {len(valid)} backend(s) responded — cannot compare",
        }

    texts = [a["text"].lower().strip() for a in valid]
    words_sets = [set(t.split()) for t in texts]

    # Jaccard similarity between all pairs
    similarities = []
    for i in range(len(words_sets)):
        for j in range(i + 1, len(words_sets)):
            intersection = len(words_sets[i] & words_sets[j])
            union = len(words_sets[i] | words_sets[j])
            sim = intersection / union if union > 0 else 0
            similarities.append(sim)

    avg_sim = sum(similarities) / len(similarities) if similarities else 0
    agree = avg_sim > 0.4  # threshold: 40% word overlap = agreement

    if agree:
        summary = f"Backends agree (similarity: {avg_sim:.0%}). High confidence."
    else:
        divergent = [f"{a['backend']}: {a['text'][:80]}" for a in valid]
        summary = f"Backends diverge (similarity: {avg_sim:.0%}). Answers:\n" + "\n".join(divergent)

    return {
        "answers": answers,
        "agree": agree,
        "confidence": round(avg_sim, 2),
        "elapsed": elapsed,
        "summary": summary,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TWO-WAY DISPATCH (Antigravity Agent Mode — experimental/optional)
# ═══════════════════════════════════════════════════════════════════════════════

def dispatch_agent(task, context_files=None, output_path=None, timeout=120):
    """
    Dispatch a task to Antigravity's agent mode via UI interaction.

    Requires the experimental Antigravity backend (the desktop app + native deps).
    Writes a result file and polls for it. Returns {status, result, ...} or {"error"}.
    """
    if not antigravity_backend.is_available():
        return {"error": "Antigravity backend unavailable (see experimental/README.md)"}

    # The full agent-mode automation lives in the experimental module; delegate to it
    # if it exposes dispatch_agent, otherwise report that this capability needs the app.
    try:
        import antigravity as _ag  # resolved via experimental/ on sys.path by the adapter
    except Exception as e:
        return {"error": f"Antigravity module import failed: {e}"}

    if not hasattr(_ag, "dispatch_agent"):
        # Build an output path and hand the task to the experimental module's chat
        # in agent mode is non-trivial; the canonical implementation ships in
        # experimental/. Surface a clear message rather than a partial reimplementation.
        if output_path is None:
            task_hash = hashlib.md5(task.encode()).hexdigest()[:8]
            output_path = str(results_dir() / f"ag-dispatch-{task_hash}.md")
        return {
            "error": "dispatch_agent requires the full experimental Antigravity automation; "
                     "see experimental/README.md",
            "output_path": output_path,
        }

    return _ag.dispatch_agent(task, context_files=context_files,
                              output_path=output_path, timeout=timeout)


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def _cli():
    if len(sys.argv) < 3:
        print("Usage:")
        print("  python3 -m helm.brains consensus 'prompt' [--backends groq,ollama]")
        print("  python3 -m helm.brains offload 'prompt' [--file path]")
        print("  python3 -m helm.brains dispatch 'task' [--file context.py]")
        sys.exit(1)

    command = sys.argv[1]
    prompt = sys.argv[2]

    files = []
    backends_arg = None
    i = 3
    while i < len(sys.argv):
        if sys.argv[i] == "--file" and i + 1 < len(sys.argv):
            files.append(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == "--backends" and i + 1 < len(sys.argv):
            backends_arg = sys.argv[i + 1].split(",")
            i += 2
        else:
            i += 1

    if command == "offload":
        result = offload(prompt, files=files or None)
    elif command == "consensus":
        result = consensus(prompt, backends=backends_arg)
    elif command == "dispatch":
        result = dispatch_agent(prompt, context_files=files or None)
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    _cli()
