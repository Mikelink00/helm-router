#!/usr/bin/env python3
"""
helm/review.py — Pre-commit code review via backend routing.

Reads a diff from stdin, routes to the appropriate backend based on size:
  < 50 lines   → skip (too small to review)
  50-500 lines → Groq (fast, cheap)
  > 500 lines  → Antigravity/Gemini (deep, ~1M context) — falls back to Groq if unavailable

Usage:
    git diff --cached | python3 -m helm.review
    python3 -m helm.review --file /path/to/diff.txt
"""

import os
import sys
import tempfile

from . import groq_client

REVIEW_PROMPT = (
    "Quick code review on this diff. "
    "Flag any bugs, security issues, or style problems. "
    "If it looks clean, just say so. Keep it brief."
)

DEEP_REVIEW_PROMPT = (
    "Review this diff for bugs, security issues, and style problems. "
    "It's a larger changeset so take your time — check for logic errors, "
    "missing edge cases, anything that could bite us later. Be concise but thorough."
)


def read_diff(filepath=None):
    """Read diff from file or stdin."""
    if filepath:
        with open(filepath, "r") as f:
            return f.read()
    if not sys.stdin.isatty():
        return sys.stdin.read()
    return ""


def review_with_groq(diff):
    """Send diff to Groq for quick review."""
    try:
        return groq_client.call(
            "complex", diff, system_prompt=REVIEW_PROMPT, max_tokens=500,
        )
    except Exception as e:
        return f"[Groq unavailable: {e}]"


def review_with_antigravity(diff):
    """Send diff to Antigravity (Gemini) for deep review. Falls back to Groq."""
    try:
        from .brains import offload

        with tempfile.NamedTemporaryFile(mode="w", suffix=".diff", delete=False) as tmp:
            tmp.write(diff)
            tmp_path = tmp.name

        try:
            result = offload(DEEP_REVIEW_PROMPT, files=[tmp_path], timeout=60)
            if isinstance(result, dict):
                if "error" in result:
                    print(f"[Antigravity unavailable ({result['error']}), falling back to Groq]",
                          file=sys.stderr)
                    return review_with_groq(diff)
                return result.get("text", "no response")
            return str(result)
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        print(f"[Antigravity unavailable ({e}), falling back to Groq]", file=sys.stderr)
        return review_with_groq(diff)


def main():
    filepath = None
    if "--file" in sys.argv:
        idx = sys.argv.index("--file")
        if idx + 1 < len(sys.argv):
            filepath = sys.argv[idx + 1]

    diff = read_diff(filepath)

    if not diff.strip():
        print("No diff to review.")
        return

    line_count = len(diff.splitlines())

    if line_count < 50:
        print(f"Small change ({line_count} lines), no review needed.")
        return

    if line_count <= 500:
        print(f"Reviewing {line_count} lines via Groq...")
        result = review_with_groq(diff)
    else:
        print(f"Large diff ({line_count} lines), sending to Antigravity for deep review...")
        result = review_with_antigravity(diff)

    print()
    print(result)


if __name__ == "__main__":
    main()
