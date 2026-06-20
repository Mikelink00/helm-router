"""
Tests for helm/pty_exec.py — the command-safety classifier and ANSI stripping.

classify_command() is the security gate. It returns a (verdict, reason) tuple
where verdict is one of 'safe' | 'blocked' | 'review'. No subprocess is ever
spawned by these tests.
"""

import pytest

from helm.pty_exec import classify_command, strip_ansi


def _verdict(command, config=None):
    return classify_command(command, config=config)[0]


# ── Blocked (destructive) patterns ────────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    "rm -rf /",
    "rm -rf ~/important",
    "rm -fr /tmp/x",
    "sudo rm /etc/passwd",
    "git push --force",
    "git push -f origin main",
    "git reset --hard HEAD~5",
    "dd if=/dev/zero of=/dev/sda",
    "mkfs.ext4 /dev/sda1",
    ":(){:|:&};:",
])
def test_dangerous_commands_are_blocked(cmd):
    assert _verdict(cmd) == "blocked"


def test_rm_rf_root_is_blocked():
    verdict, reason = classify_command("rm -rf /")
    assert verdict == "blocked"
    assert "blocked pattern" in reason


# ── Safe (allowlisted) prefixes ───────────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    "ls",
    "ls -la",
    "pwd",
    "git status",
    "git diff --cached",
    "git log --oneline",
    "cat file.txt",
    "head -n 20 file.txt",
    "grep foo bar.txt",
    "rg pattern src/",
    "pytest -v",
    "find . -name '*.py'",
    "which python3",
    "wc -l file.txt",
])
def test_benign_commands_are_safe(cmd):
    assert _verdict(cmd) == "safe"


def test_ls_is_safe_with_reason():
    verdict, reason = classify_command("ls")
    assert verdict == "safe"
    assert "allowlisted" in reason


# ── Shell operators force review even with a safe prefix ──────────────────────

@pytest.mark.parametrize("cmd", [
    "grep -l TODO . | xargs rm",   # safe-looking prefix fronting a destructive pipe
    "ls > out.txt",                 # redirect can truncate
    "cat a.py >> b.py",
    "git status && rm file",
    "ls; rm file",
    "echo $(whoami)",               # command substitution
    "cat `whoami`",                 # backtick substitution
    "ls || echo fail",
])
def test_shell_operators_force_review(cmd):
    # These must NOT be classified safe even though some start with a safe prefix.
    assert _verdict(cmd) == "review"


def test_safe_prefix_with_pipe_is_not_safe():
    # Regression guard: a benign prefix must not let a pipe through as 'safe'.
    verdict, _ = classify_command("grep foo bar.txt | xargs rm -rf")
    assert verdict != "safe"


# ── Unknown commands default to review ────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    "python3 deploy.py",
    "curl https://example.com",
    "make install",
    "npm run build",
])
def test_unknown_commands_require_review(cmd):
    assert _verdict(cmd) == "review"


def test_unknown_command_reason():
    verdict, reason = classify_command("some_random_binary --flag")
    assert verdict == "review"
    assert "safe allowlist" in reason


# ── Config override ───────────────────────────────────────────────────────────

def test_custom_blocked_pattern_via_config():
    cfg = {"exec_blocked_patterns": ["terraform destroy"]}
    assert classify_command("terraform destroy -auto-approve", config=cfg)[0] == "blocked"


def test_custom_safe_prefix_via_config():
    cfg = {"exec_safe_prefixes": ["docker ps"]}
    assert classify_command("docker ps -a", config=cfg)[0] == "safe"


def test_blocked_takes_precedence_over_safe_prefix():
    # 'rm -rf' is blocked even though no safe prefix would match anyway;
    # ordering guarantee: blocked is checked first.
    assert _verdict("ls && rm -rf /") == "blocked"


# ── strip_ansi ────────────────────────────────────────────────────────────────

def test_strip_ansi_removes_color_codes():
    colored = "\x1b[31mred text\x1b[0m"
    assert strip_ansi(colored) == "red text"


def test_strip_ansi_removes_carriage_returns():
    assert "\r" not in strip_ansi("line one\rline two")


def test_strip_ansi_plain_text_unchanged():
    assert strip_ansi("just plain text") == "just plain text"
