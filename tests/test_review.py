"""
Tests for helm/review.py — diff-size review thresholds.

The size thresholds are the deterministic logic:
  < 50 lines    → skip (no review)
  50..500 lines → Groq
  > 500 lines   → Antigravity (deep)

We drive review.main() with stdin redirected and the backend callers mocked,
so no real LLM is ever called. The mocks also let us assert WHICH backend the
size router selected.
"""

import io
import sys

import helm.review as review


def _run_main_with_diff(diff_text, monkeypatch, capsys):
    """Feed `diff_text` to review.main() via a fake non-tty stdin; return stdout."""
    fake_stdin = io.StringIO(diff_text)
    fake_stdin.isatty = lambda: False  # force the stdin-read path
    monkeypatch.setattr(sys, "stdin", fake_stdin)
    monkeypatch.setattr(sys, "argv", ["review"])  # no --file
    review.main()
    return capsys.readouterr().out


def test_small_diff_is_skipped(monkeypatch, capsys):
    # 10 lines — below the 50-line floor, no backend should be touched.
    def _boom(diff):
        raise AssertionError("backend must not be called for a tiny diff")

    monkeypatch.setattr(review, "review_with_groq", _boom)
    monkeypatch.setattr(review, "review_with_antigravity", _boom)

    diff = "\n".join(f"+ line {i}" for i in range(10))
    out = _run_main_with_diff(diff, monkeypatch, capsys)

    assert "no review needed" in out.lower()
    assert "10 lines" in out


def test_medium_diff_routes_to_groq(monkeypatch, capsys):
    # 200 lines — in the 50..500 band → Groq.
    calls = {"groq": 0, "antigravity": 0}
    monkeypatch.setattr(
        review, "review_with_groq",
        lambda diff: calls.__setitem__("groq", calls["groq"] + 1) or "GROQ_REVIEW",
    )
    monkeypatch.setattr(
        review, "review_with_antigravity",
        lambda diff: calls.__setitem__("antigravity", calls["antigravity"] + 1) or "AG_REVIEW",
    )

    diff = "\n".join(f"+ line {i}" for i in range(200))
    out = _run_main_with_diff(diff, monkeypatch, capsys)

    assert calls == {"groq": 1, "antigravity": 0}
    assert "GROQ_REVIEW" in out
    assert "200 lines" in out


def test_large_diff_routes_to_antigravity(monkeypatch, capsys):
    # 900 lines — above 500 → Antigravity deep review.
    calls = {"groq": 0, "antigravity": 0}
    monkeypatch.setattr(
        review, "review_with_groq",
        lambda diff: calls.__setitem__("groq", calls["groq"] + 1) or "GROQ_REVIEW",
    )
    monkeypatch.setattr(
        review, "review_with_antigravity",
        lambda diff: calls.__setitem__("antigravity", calls["antigravity"] + 1) or "AG_REVIEW",
    )

    diff = "\n".join(f"+ line {i}" for i in range(900))
    out = _run_main_with_diff(diff, monkeypatch, capsys)

    assert calls == {"groq": 0, "antigravity": 1}
    assert "AG_REVIEW" in out
    assert "900 lines" in out


def test_boundary_50_lines_routes_to_groq(monkeypatch, capsys):
    # Exactly 50 lines: `< 50` is false, so it reviews via Groq.
    monkeypatch.setattr(review, "review_with_groq", lambda diff: "GROQ_REVIEW")
    monkeypatch.setattr(review, "review_with_antigravity", lambda diff: "AG_REVIEW")

    diff = "\n".join(f"+ line {i}" for i in range(50))
    out = _run_main_with_diff(diff, monkeypatch, capsys)
    assert "GROQ_REVIEW" in out


def test_boundary_500_lines_routes_to_groq(monkeypatch, capsys):
    # Exactly 500 lines: `<= 500` is true → Groq, not Antigravity.
    monkeypatch.setattr(review, "review_with_groq", lambda diff: "GROQ_REVIEW")
    monkeypatch.setattr(review, "review_with_antigravity", lambda diff: "AG_REVIEW")

    diff = "\n".join(f"+ line {i}" for i in range(500))
    out = _run_main_with_diff(diff, monkeypatch, capsys)
    assert "GROQ_REVIEW" in out


def test_boundary_501_lines_routes_to_antigravity(monkeypatch, capsys):
    monkeypatch.setattr(review, "review_with_groq", lambda diff: "GROQ_REVIEW")
    monkeypatch.setattr(review, "review_with_antigravity", lambda diff: "AG_REVIEW")

    diff = "\n".join(f"+ line {i}" for i in range(501))
    out = _run_main_with_diff(diff, monkeypatch, capsys)
    assert "AG_REVIEW" in out


def test_empty_diff_reports_nothing_to_review(monkeypatch, capsys):
    out = _run_main_with_diff("   \n  \n", monkeypatch, capsys)
    assert "No diff to review" in out
