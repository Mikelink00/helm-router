#!/usr/bin/env python3
"""
Antigravity delegate — dispatch tasks to Antigravity's Gemini 3 agent.

Flow:
  1. You call dispatch() with a prompt + optional context files
  2. Antigravity opens with the task pre-loaded in agent mode
  3. Gemini 3 executes (1M context, parallel agents available)
  4. Gemini writes result to HELM_RESULTS_DIR/ag-results/[task_id].md
  5. You call get_result(task_id) to read it

CLI usage:
  python3 delegate.py dispatch --prompt "analyze app.py" --files app.py
  python3 delegate.py dispatch --prompt "build a UI for X" --mode agent
  python3 delegate.py result 20260101-120000
  python3 delegate.py list
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Project-agnostic paths. Override with HELM_BASE_DIR / HELM_RESULTS_DIR / ANTIGRAVITY_CLI.
BASE_DIR    = Path(os.environ.get("HELM_BASE_DIR", Path.cwd()))
AG_CLI      = Path(os.environ.get("ANTIGRAVITY_CLI", Path.home() / ".local/bin/antigravity"))
_RESULTS    = Path(os.environ.get("HELM_RESULTS_DIR", BASE_DIR / ".helm" / "results"))
TASKS_DIR   = _RESULTS / "ag-tasks"
RESULTS_DIR = _RESULTS / "ag-results"

RESULT_INSTRUCTION = """
---
## Task metadata (do not remove)
TASK_ID: {task_id}
RESULT_PATH: {result_path}

## Your instructions
When you have finished this task, write your complete response as plain markdown to:

  {result_path}

Use the "Create File" or "Write File" agent tool to save it there.
This is how the requesting system (Claude Code) will read your output.
Do not open this file path in an editor — write it directly.
"""


def dispatch(prompt: str, files: list = None, mode: str = "agent", task_id: str = None) -> dict:
    """Launch a task in Antigravity's Gemini agent. Returns immediately (non-blocking)."""
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not task_id:
        task_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    result_path = RESULTS_DIR / f"{task_id}.md"

    full_prompt = prompt + RESULT_INSTRUCTION.format(
        task_id=task_id,
        result_path=str(result_path),
    )

    task_spec = {
        "task_id":      task_id,
        "prompt":       prompt,
        "files":        files or [],
        "mode":         mode,
        "result_path":  str(result_path),
        "dispatched_at": datetime.now().isoformat(),
        "status":       "dispatched",
    }
    (TASKS_DIR / f"{task_id}.json").write_text(json.dumps(task_spec, indent=2))

    # Build CLI command
    cmd = [str(AG_CLI), "chat", full_prompt, "--mode", mode, "--reuse-window"]
    for f in (files or []):
        path = Path(f)
        if not path.is_absolute():
            path = BASE_DIR / f
        if path.exists():
            cmd += ["--add-file", str(path)]
        else:
            print(f"[ag] warning: file not found: {path}", file=sys.stderr)

    # Non-blocking — Antigravity opens/focuses, we return immediately
    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except Exception as e:
        return {"task_id": task_id, "status": "error", "error": str(e)}

    print(f"[ag] dispatched task {task_id} → {result_path}", file=sys.stderr)
    return {
        "task_id":     task_id,
        "result_path": str(result_path),
        "status":      "dispatched",
        "mode":        mode,
        "files":       files or [],
    }


def get_result(task_id: str) -> dict:
    """Read result for a task. Returns status: pending | complete."""
    result_path = RESULTS_DIR / f"{task_id}.md"
    task_path   = TASKS_DIR   / f"{task_id}.json"

    if result_path.exists():
        return {
            "task_id":     task_id,
            "status":      "complete",
            "result":      result_path.read_text(),
            "result_path": str(result_path),
        }

    # No result yet — return current status from task spec
    if task_path.exists():
        try:
            spec = json.loads(task_path.read_text())
            return {"task_id": task_id, "status": spec.get("status", "dispatched"), "result": None}
        except Exception:
            pass

    return {"task_id": task_id, "status": "not_found", "result": None}


def list_tasks(limit: int = 10) -> list:
    """List recent ag tasks with status."""
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for f in sorted(TASKS_DIR.glob("*.json"), reverse=True)[:limit]:
        try:
            spec = json.loads(f.read_text())
            result_path = RESULTS_DIR / f"{spec['task_id']}.md"
            spec["result_ready"] = result_path.exists()
            tasks.append(spec)
        except Exception:
            pass
    return tasks


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dispatch tasks to Antigravity/Gemini 3")
    sub = parser.add_subparsers(dest="cmd")

    dp = sub.add_parser("dispatch", help="Send a task to Antigravity")
    dp.add_argument("--prompt", required=True, help="Task description")
    dp.add_argument("--files", nargs="*", default=[], metavar="FILE",
                    help="Context files (relative to HELM_BASE_DIR or absolute)")
    dp.add_argument("--mode", default="agent", choices=["agent", "ask", "edit"],
                    help="Chat mode (default: agent)")
    dp.add_argument("--task-id", default=None, help="Override task ID")

    rp = sub.add_parser("result", help="Read result for a task")
    rp.add_argument("task_id")

    lp = sub.add_parser("list", help="List recent ag tasks")
    lp.add_argument("--limit", type=int, default=10)

    args = parser.parse_args()

    if args.cmd == "dispatch":
        out = dispatch(args.prompt, args.files, args.mode, args.task_id)
        print(json.dumps(out, indent=2))
    elif args.cmd == "result":
        out = get_result(args.task_id)
        print(json.dumps(out, indent=2))
    elif args.cmd == "list":
        out = list_tasks(args.limit)
        print(json.dumps(out, indent=2))
    else:
        parser.print_help()
