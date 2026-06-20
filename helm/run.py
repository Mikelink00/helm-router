#!/usr/bin/env python3
"""
helm/run.py — Synchronous agentic loop: trusted LLM backend + PTY execution + auto-approve.

Trust hierarchy (set via --trust or trust= param):
  high  → Antigravity (experimental). Auto-approve everything not hard-blocked.
  med   → Groq 70B. Auto-approve everything not hard-blocked. (default)
  low   → Local Ollama. Prompt user for review-class commands.

Backend selection (auto-detected from available credentials):
  1. antigravity (desktop app, experimental) → Gemini, free, UI automation
  2. GEMINI_API_KEY in env                    → Gemini API (costs tokens)
  3. GROQ_API_KEY in env                      → Groq Llama 3.3 70B (default)
  4. Ollama fallback                          → local model (last resort)

Usage:
  python3 -m helm.run --prompt "List all Python files and count lines of code"
  python3 -m helm.run --prompt "Find and fix the bug in app.py" --files app.py --trust high
  python3 -m helm.run --prompt "..." --backend groq --max-iterations 8
"""

import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime

from . import groq_client
from . import antigravity_backend
from . import pty_exec
from .paths import base_dir, results_dir, ollama_url, resolve

TASK_LOG = results_dir() / "task-log.jsonl"

# ── Trust levels ──────────────────────────────────────────────────────────────
TRUST_HIGH = "high"   # Gemini/Antigravity — run anything not hard-blocked
TRUST_MED  = "med"    # Groq 70B — run anything not hard-blocked
TRUST_LOW  = "low"    # Local — prompt user on review-class commands

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an autonomous agent running on a developer's local machine.
You complete tasks by issuing shell commands one at a time, observing output, and adapting.

## Protocol
To run a command, output exactly one bash block:
```bash
your_command_here
```

When the task is fully complete, output:
DONE: <one-sentence summary of what was accomplished and what the result is>

If the task has explicit DONE CRITERIA, verify against them before declaring done.

## Deviation rules (when things go wrong)
Apply these in order — only escalate when lower rules don't apply:

1. **Auto-fix bugs** — syntax errors, import errors, runtime exceptions, test failures:
   fix inline, verify the fix works, continue. No permission needed.

2. **Auto-add missing critical** — essential thing is missing that makes task impossible
   (missing dep, missing env var, missing file that should exist, broken import):
   install/create/fix it, verify, continue. No permission needed.

3. **Auto-fix blocking** — something prevents task completion but fix is local and contained:
   fix it, verify, continue. No permission needed.

4. **Escalate architecture** — fix would require structural change outside task scope
   (new schema, new service, switching core library, breaking API changes, deleting things):
   STOP immediately and output:
   ESCALATE: <clear description of what architectural decision is needed and why>

Rules 1-3: fix silently and keep going. Rule 4: stop and escalate. Never ask permission for 1-3.

## Rules
- One command per response — never chain multiple commands in one block
- Read output carefully before deciding the next step
- If a command fails, diagnose from the output and try a different approach
- Prefer read-before-write: understand state before modifying it

## Output format
Be concise in your DONE summary — it's the result that gets stored and returned.
If the task produces a document or significant output, write it to a file and
report the path in your DONE summary.
"""


# ── Backend adapters ────────────────────────────────────────────────────────────

def _detect_backend():
    """Auto-detect best available backend. Returns (backend_name, model_name)."""
    # Priority 1: Antigravity (experimental, free)
    if antigravity_backend.is_available():
        return "antigravity", "gemini-3.1-pro"
    # Priority 2: Groq (free tier)
    if os.environ.get("GROQ_API_KEY"):
        return "groq", "llama-3.3-70b-versatile"
    # Priority 3: Local Ollama (free, offline)
    try:
        req = urllib.request.Request(f"{ollama_url()}/api/tags", method="GET")
        urllib.request.urlopen(req, timeout=2)
        return "ollama", os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
    except Exception:
        pass
    # Last resort: Gemini API (costs tokens)
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini", "gemini-2.5-flash"
    return "ollama", os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")


def _call_groq(messages, max_tokens=2000, temperature=0.2):
    """Call Groq via groq_client. Flattens the message thread into a prompt."""
    system = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_PROMPT)
    thread = [m for m in messages if m["role"] != "system"]
    if len(thread) == 1:
        prompt = thread[0]["content"]
    else:
        parts = []
        for m in thread:
            role = "Assistant" if m["role"] == "assistant" else "User"
            parts.append(f"[{role}]\n{m['content']}")
        prompt = "\n\n".join(parts) + "\n\n[Assistant]"

    return groq_client.call(
        "complex", prompt,
        system_prompt=system, temperature=temperature, max_tokens=max_tokens,
    ).strip()


def _call_gemini(messages, api_key, model="gemini-2.5-flash", max_tokens=8000, temperature=0.2):
    """Call the Gemini API directly via urllib (no SDK dep)."""
    system = next((m["content"] for m in messages if m["role"] == "system"), SYSTEM_PROMPT)
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})

    gen_config = {"temperature": temperature, "maxOutputTokens": max_tokens}
    if "2.5" in model or "3" in model:
        gen_config["thinkingConfig"] = {"thinkingBudget": 2000}

    payload = json.dumps({
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": gen_config,
    }).encode()

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}"
        f":generateContent?key={api_key}"
    )
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    # certifi is optional; fall back to the system trust store if absent.
    try:
        import ssl, certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = None
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        result = json.loads(resp.read().decode())

    return result["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_ollama(messages, model, max_tokens=2000, temperature=0.2):
    """Fallback: call a local Ollama server."""
    payload = json.dumps({
        "model": model, "messages": messages, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }).encode()
    req = urllib.request.Request(
        f"{ollama_url()}/api/chat", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode()).get("message", {}).get("content", "")


def _call_antigravity(messages, max_tokens=2000, temperature=0.2):
    """Call the experimental Antigravity backend. Free, no API key."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    parts = []
    for m in messages:
        if m["role"] == "system":
            continue
        elif m["role"] == "user":
            parts.append(m["content"])
        elif m["role"] == "assistant":
            parts.append(f"[Previous response]\n{m['content']}")

    prompt = "\n\n".join(parts)
    if system:
        prompt = f"[SYSTEM INSTRUCTIONS]\n{system}\n[/SYSTEM INSTRUCTIONS]\n\n{prompt}"

    result = antigravity_backend.chat(prompt, timeout=90)
    if "error" in result:
        raise RuntimeError(f"Antigravity error: {result['error']}")
    return result["text"]


def call_backend(messages, backend, model, max_tokens=2000, temperature=0.2):
    """Unified backend call. Raises on failure."""
    if backend == "antigravity":
        return _call_antigravity(messages, max_tokens, temperature)
    elif backend == "gemini":
        api_key = os.environ["GEMINI_API_KEY"]
        return _call_gemini(messages, api_key, model, max_tokens, temperature)
    elif backend == "groq":
        return _call_groq(messages, max_tokens, temperature)
    else:
        return _call_ollama(messages, model, max_tokens=max_tokens, temperature=temperature)


# ── Command gating ────────────────────────────────────────────────────────────

def gate_command(command, trust, task_prompt, workdir, config=None):
    """
    Decide whether to run a command based on trust level.

    Returns ('run', reason) | ('block', reason) | ('prompt', reason)
    """
    tier1, reason = pty_exec.classify_command(command, config or {})

    if tier1 == "blocked":
        return "block", reason
    if tier1 == "safe":
        return "run", reason

    # tier1 == 'review'
    if trust in (TRUST_HIGH, TRUST_MED):
        return "run", f"auto-approved ({trust} trust)"
    return "prompt", reason


# ── Output parsing ────────────────────────────────────────────────────────────

def parse_output(text):
    """
    Parse backend response. Returns (command, is_done, answer, escalation).
    Priority: bash block > ESCALATE > DONE > nothing.
    """
    bash = re.search(r'```(?:bash|sh|shell)?\n(.*?)\n```', text, re.DOTALL)
    if bash:
        cmd = bash.group(1).strip()
        if cmd:
            return cmd, False, None, None

    escalate = re.search(r'^ESCALATE:\s*(.*)$', text, re.MULTILINE | re.IGNORECASE)
    if escalate:
        reason = escalate.group(1).strip() or text.strip()
        return None, True, f"[ESCALATED] {reason}", reason

    done = re.search(r'^DONE:\s*(.*)$', text, re.MULTILINE | re.IGNORECASE)
    if done:
        return None, True, done.group(1).strip() or text.strip(), None

    return None, False, None, None


# ── Main loop ─────────────────────────────────────────────────────────────────

def run(
    prompt: str,
    files: list = None,
    backend: str = None,       # 'antigravity' | 'gemini' | 'groq' | 'ollama' | None (auto)
    trust: str = None,         # 'high' | 'med' | 'low' | None (auto from backend)
    max_iterations: int = 10,
    workdir: str = None,
    task_id: str = None,
) -> dict:
    """
    Run an agentic loop. Blocks until complete. Returns task result dict.

    trust defaults: antigravity/gemini→high, groq→med, ollama→low
    """
    rdir = results_dir()

    if not task_id:
        task_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    if workdir is None:
        workdir = str(base_dir())

    # Auto-detect backend
    if backend is None:
        backend, model = _detect_backend()
    elif backend == "antigravity":
        model = "gemini-3.1-pro"
    elif backend == "gemini":
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    elif backend == "groq":
        model = "llama-3.3-70b-versatile"
    else:
        model = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")

    if trust is None:
        trust = {
            "antigravity": TRUST_HIGH,
            "gemini":      TRUST_HIGH,
            "groq":        TRUST_MED,
            "ollama":      TRUST_LOW,
        }.get(backend, TRUST_MED)

    print(f"[helm/run] backend={backend}/{model}  trust={trust}  max_iters={max_iterations}")

    # Build initial context
    user_content = prompt
    if files:
        parts = ["\n--- FILES ---"]
        for f in files:
            path = resolve(f)
            if path.exists():
                content = path.read_text(errors="replace")
                if len(content) > 20000:
                    content = content[:20000] + "\n[truncated]"
                parts.append(f"\n### {path.name}\n```\n{content}\n```")
            else:
                parts.append(f"\n### {f}\n[file not found]")
        user_content = "\n".join(parts) + "\n\n--- TASK ---\n" + prompt

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

    task = {
        "id":         task_id,
        "type":       "helm_run",
        "backend":    backend,
        "model":      model,
        "trust":      trust,
        "prompt":     prompt,
        "files":      files or [],
        "status":     "running",
        "started":    datetime.now().isoformat(),
        "iterations": [],
    }
    (rdir / f"{task_id}.json").write_text(json.dumps(task, indent=2))

    final_answer = None
    nudge_count  = 0
    max_nudges   = 3
    start_time   = time.time()

    try:
        for i in range(1, max_iterations + 1):
            print(f"[helm/run] iter {i}/{max_iterations} → {backend}...", flush=True)

            try:
                response = call_backend(messages, backend, model)
            except Exception as e:
                task["status"]          = "failed"
                task["error"]           = f"Backend error on iteration {i}: {e}"
                task["elapsed_seconds"] = round(time.time() - start_time, 1)
                task["total_iterations"] = len(task["iterations"])
                task["completed"]       = datetime.now().isoformat()
                task["result"]          = task.get("result", f"Failed: {e}")
                _save_result(task)
                return task

            command, is_done, answer, escalation = parse_output(response)
            iter_log = {"i": i, "response": response, "command": command, "done": is_done}

            if is_done:
                final_answer = answer
                if escalation:
                    task["escalation"] = escalation
                    task["status"] = "escalated"
                    print(f"[helm/run] ESCALATE: {escalation[:100]}")
                else:
                    print(f"[helm/run] DONE: {answer[:100]}")
                task["iterations"].append(iter_log)
                break

            if not command and not is_done:
                nudge_count += 1
                iter_log["exec_output"] = "(no command)"
                task["iterations"].append(iter_log)
                print(f"[helm/run] no command (nudge {nudge_count}/{max_nudges})")
                if nudge_count >= max_nudges:
                    final_answer = f"Stalled after {i} iterations without completing."
                    break
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content":
                    "Please output a ```bash block with your next command, or DONE: if finished."})
                (rdir / f"{task_id}.json").write_text(json.dumps(task, indent=2))
                continue

            # Gate the command
            verdict, reason = gate_command(command, trust, prompt, workdir)
            iter_log["verdict"] = verdict
            iter_log["reason"]  = reason
            print(f"[helm/run] [{verdict}] {command[:80]}")

            if verdict == "block":
                iter_log["exec_output"] = f"[BLOCKED] {reason}"
                iter_log["returncode"]  = -1
                task["iterations"].append(iter_log)
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content":
                    f"Command blocked: {reason}. Try a different approach."})
                (rdir / f"{task_id}.json").write_text(json.dumps(task, indent=2))
                continue

            if verdict == "prompt":
                print(f"  Purpose: {prompt[:80]}")
                try:
                    confirm = input("  Run? [y/N]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    confirm = "n"
                if confirm != "y":
                    iter_log["exec_output"] = "[DECLINED by user]"
                    iter_log["returncode"]  = -1
                    task["iterations"].append(iter_log)
                    messages.append({"role": "assistant", "content": response})
                    messages.append({"role": "user", "content":
                        "That command was declined. Try a read-only approach instead."})
                    (rdir / f"{task_id}.json").write_text(json.dumps(task, indent=2))
                    continue

            # Execute via PTY
            raw, returncode = pty_exec.run_pty(command, workdir=workdir)
            output = pty_exec.strip_ansi(raw)
            iter_log["exec_output"] = output
            iter_log["returncode"]  = returncode
            task["iterations"].append(iter_log)

            status = "ok" if returncode == 0 else f"exit {returncode}"
            print(f"[helm/run] {status} — {len(output)} chars")

            feedback = output[:4000]
            if len(output) > 4000:
                feedback += f"\n[truncated — {len(output)} total chars]"

            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content":
                f"Output ({status}):\n```\n{feedback}\n```\n"
                f"You have {max_iterations - i} iterations left. "
                "If you have enough information to answer, output DONE: now. "
                "Otherwise run the next command."})
            (rdir / f"{task_id}.json").write_text(json.dumps(task, indent=2))

        else:
            last = task["iterations"][-1].get("exec_output", "") if task["iterations"] else ""
            final_answer = f"Reached max iterations ({max_iterations}).\nLast output:\n{last[:500]}"
            print(f"[helm/run] max iterations reached")

    except KeyboardInterrupt:
        final_answer = "Interrupted by user."
        task["status"] = "interrupted"

    elapsed = round(time.time() - start_time, 1)
    if task.get("status") not in ("failed", "interrupted"):
        task["status"] = "done"
    task["result"]           = final_answer or ""
    task["elapsed_seconds"]  = elapsed
    task["total_iterations"] = len(task["iterations"])
    task["completed"]        = datetime.now().isoformat()

    _save_result(task)
    return task


def _save_result(task):
    """Write result file + task log entry."""
    rdir = results_dir()
    result_path = rdir / f"{task['id']}.md"
    result_path.write_text(task.get("result", ""))

    log_entry = {k: v for k, v in task.items() if k != "iterations"}
    log_entry["iteration_count"] = len(task.get("iterations", []))
    with open(TASK_LOG, "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    print(f"[helm/run] result → {result_path}")


# ── Structured task interface ─────────────────────────────────────────────────

def task(
    action: str,
    verify: str = None,
    done: str = None,
    files: list = None,
    backend: str = None,
    trust: str = None,
    max_iterations: int = 10,
    task_id: str = None,
) -> dict:
    """
    Run a structured task with explicit success criteria.

    Args:
        action:  What to do. Be specific — exact names, paths, expected values.
        verify:  Shell command that should exit 0 on success. Runs after DONE.
        done:    Human-readable success condition, shown to the backend.
        files:   Context files to pre-load.
        backend/trust/max_iterations: passed through to run().

    Returns run() result dict extended with: verified, verify_output.
    """
    parts = [action]
    if done:
        parts.append(f"\nDONE CRITERIA: {done}")
        parts.append("Only output DONE: when this criteria is measurably met.")
    if verify:
        parts.append(
            f"\nAFTER completing, run this verify command and confirm it succeeds:\n"
            f"```bash\n{verify}\n```\n"
            f"If it fails, fix the issue and verify again before declaring DONE."
        )

    structured_prompt = "\n".join(parts)

    result = run(
        prompt=structured_prompt, files=files, backend=backend,
        trust=trust, max_iterations=max_iterations, task_id=task_id,
    )

    if verify and result.get("status") == "done":
        print(f"[helm/task] running verify: {verify[:80]}")
        try:
            raw, rc = pty_exec.run_pty(verify, workdir=str(base_dir()))
            output = pty_exec.strip_ansi(raw)
            result["verified"] = (rc == 0)
            result["verify_output"] = output[:2000]
            status = "passed" if rc == 0 else f"failed (exit {rc})"
            print(f"[helm/task] verify {status}")
        except Exception as e:
            result["verified"] = None
            result["verify_output"] = f"verify error: {e}"
    else:
        result["verified"] = None
        result["verify_output"] = None

    _save_result(result)
    return result


# ── CLI ───────────────────────────────────────────────────────────────────────

def _cli():
    import argparse
    p = argparse.ArgumentParser(description="Agentic runner: trusted LLM backend + PTY")
    p.add_argument("--prompt", "-p", required=True)
    p.add_argument("--files",  "-f", nargs="*", default=[])
    p.add_argument("--backend", choices=["antigravity", "gemini", "groq", "ollama"], default=None,
                   help="Force a specific backend (default: auto-detect)")
    p.add_argument("--trust",  choices=["high", "med", "low"], default=None,
                   help="Trust level (default: auto from backend)")
    p.add_argument("--max-iterations", "-n", type=int, default=10)
    p.add_argument("--workdir", "-w", default=None)
    p.add_argument("--task-id", default=None)
    args = p.parse_args()

    result = run(
        prompt=args.prompt, files=args.files, backend=args.backend,
        trust=args.trust, max_iterations=args.max_iterations,
        workdir=args.workdir, task_id=args.task_id,
    )
    print(f"\n{'='*60}")
    print(f"RESULT [{result['id']}] {result['status']} in {result.get('elapsed_seconds')}s")
    print(f"Backend: {result['backend']}/{result['model']}  Trust: {result['trust']}")
    print(f"Iterations: {result.get('total_iterations', 0)}")
    print('='*60)
    print(result.get("result", "(no output)"))
    print('='*60)


if __name__ == "__main__":
    _cli()
