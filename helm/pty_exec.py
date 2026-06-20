#!/usr/bin/env python3
"""
helm/pty_exec.py — Run shell commands in a pseudo-terminal.

Captures output faithfully — interactive tools, colors, prompts all work.
Stdlib only, no pip dependencies. Used by the agentic loop in run.py.
"""

import os
import pty
import re
import select
import subprocess
import time

from .paths import base_dir

# ANSI escape sequences + carriage returns
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*[mKGABCDHJFr]|\x1b\][^\x07]*\x07|\r')


def strip_ansi(text):
    """Remove ANSI escape codes and carriage returns for clean log storage."""
    return _ANSI_RE.sub("", text)


def classify_command(command, config=None):
    """
    Classify a command before execution.

    Returns ('safe', reason) | ('blocked', reason) | ('review', reason)
      safe    → run without confirmation
      blocked → refuse, hard stop
      review  → require explicit confirmation before running

    Shell operators (pipes, redirects, chaining) always force 'review'
    regardless of prefix — a safe-looking prefix can front a destructive pipe.
    """
    if config is None:
        config = {}

    cmd = command.strip()

    blocked_patterns = config.get("exec_blocked_patterns", [
        "rm -rf", "rm -r /", "rm -fr",
        "git push --force", "git push -f",
        "git reset --hard",
        "dd if=", "mkfs",
        "sudo rm",
        ":(){:|:&};:",  # fork bomb
    ])

    safe_prefixes = config.get("exec_safe_prefixes", [
        "pytest",
        "rg ", "grep ",
        "git status", "git diff", "git log", "git show", "git branch",
        "ls", "cat ", "head ", "tail ", "wc ",
        "find ", "which ", "pwd",
    ])

    # Blocked patterns are hard stops regardless of anything else
    for pattern in blocked_patterns:
        if pattern in cmd:
            return "blocked", f"matches blocked pattern: '{pattern}'"

    # Shell operators make any command potentially dangerous:
    # a safe prefix can front a destructive pipe (grep -l X | xargs rm)
    # or redirect (echo "" > file.py truncates it).
    # Force review for any compound command.
    shell_operators = ["|", ">", ">>", ";", "&&", "||", "`", "$("]
    for op in shell_operators:
        if op in cmd:
            return "review", f"contains shell operator '{op}' — requires confirmation"

    for prefix in safe_prefixes:
        stripped_prefix = prefix.rstrip()
        if cmd == stripped_prefix or cmd.startswith(prefix):
            return "safe", f"allowlisted: '{stripped_prefix}'"

    return "review", "not in safe allowlist — requires confirmation"


def run_pty(command, workdir=None, timeout=120):
    """
    Run a shell command inside a pseudo-terminal.

    Returns (output: str, returncode: int).
    output contains raw PTY bytes decoded to str, including ANSI codes.
    Call strip_ansi(output) before storing.

    shell=True is required for PTY execution of arbitrary shell commands.
    Security gate is classify_command() — callers must check before calling this.
    """
    if workdir is None:
        workdir = str(base_dir())

    master_fd, slave_fd = pty.openpty()
    slave_closed = False

    try:
        proc = subprocess.Popen(
            command,
            shell=True,
            cwd=workdir,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )

        # We hold both ends; close slave so EOF propagates when child exits
        os.close(slave_fd)
        slave_closed = True

        chunks = []
        deadline = time.time() + timeout

        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                proc.kill()
                chunks.append(f"\n[TIMEOUT after {timeout}s]")
                break

            try:
                ready, _, _ = select.select([master_fd], [], [], min(remaining, 0.5))
            except (ValueError, OSError):
                break

            if ready:
                try:
                    chunk = os.read(master_fd, 4096)
                    if chunk:
                        chunks.append(chunk.decode("utf-8", errors="replace"))
                    else:
                        break  # EOF
                except OSError:
                    break  # child closed the PTY

            if proc.poll() is not None:
                # Process exited — drain any remaining buffered output
                try:
                    while True:
                        ready, _, _ = select.select([master_fd], [], [], 0.1)
                        if not ready:
                            break
                        chunk = os.read(master_fd, 4096)
                        if not chunk:
                            break
                        chunks.append(chunk.decode("utf-8", errors="replace"))
                except OSError:
                    pass
                break

    finally:
        try:
            os.close(master_fd)
        except OSError:
            pass
        if not slave_closed:
            try:
                os.close(slave_fd)
            except OSError:
                pass
        proc.wait()

    return "".join(chunks), proc.returncode


if __name__ == "__main__":
    import sys
    cmd = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "echo hello from PTY"
    print(f"Running: {cmd}")
    out, code = run_pty(cmd)
    print(strip_ansi(out))
    print(f"Exit: {code}")
