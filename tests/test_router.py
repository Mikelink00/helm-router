"""
Tests for helm/router.py — the deterministic routing layer.

These cover pure routing logic only: no network, no API keys, no LLM calls.
"""

import pytest

from helm.router import (
    route,
    _detect_task_type,
    GROQ_CONTEXT_LIMIT,
    ROUTE_TABLE,
)


# ── Static routing table ──────────────────────────────────────────────────────

def test_code_complete_routes_to_ollama():
    assert route("code_complete") == "ollama"


def test_code_transform_routes_to_ollama():
    assert route("code_transform") == "ollama"


def test_lint_routes_to_ollama():
    assert route("lint") == "ollama"


def test_quick_fact_routes_to_groq():
    assert route("quick_fact") == "groq"


@pytest.mark.parametrize("task_type", ["quick_fact", "format", "summarize_short", "memory", "inbox"])
def test_quick_tasks_route_to_groq(task_type):
    assert route(task_type) == "groq"


@pytest.mark.parametrize("task_type", ["deep_creative", "research"])
def test_deep_work_routes_to_antigravity(task_type):
    assert route(task_type) == "antigravity"


def test_consensus_returns_list():
    assert route("consensus") == ["groq", "ollama"]


# ── Context-dependent escalation ──────────────────────────────────────────────

def test_analyze_large_with_big_context_escalates_to_antigravity():
    assert route("analyze_large", context_chars=50000) == "antigravity"


def test_analyze_large_with_small_context_stays_on_groq():
    assert route("analyze_large", context_chars=100) == "groq"


def test_context_dependent_boundary_at_limit_stays_groq():
    # Boundary is strict `>` — exactly at the limit stays on groq.
    assert route("code_review", context_chars=GROQ_CONTEXT_LIMIT) == "groq"


def test_context_dependent_one_over_limit_escalates():
    assert route("code_review", context_chars=GROQ_CONTEXT_LIMIT + 1) == "antigravity"


@pytest.mark.parametrize("task_type", ["analyze_large", "code_review", "codebase_qa"])
def test_all_context_dependent_types_escalate(task_type):
    assert route(task_type, context_chars=50000) == "antigravity"
    assert route(task_type, context_chars=10) == "groq"


# ── Priority overrides ────────────────────────────────────────────────────────

def test_priority_fast_forces_groq():
    # Even for a task that would normally go local/large.
    assert route("code_complete", priority="fast") == "groq"
    assert route("analyze_large", context_chars=999999, priority="fast") == "groq"


def test_priority_quality_forces_antigravity():
    assert route("quick_fact", priority="quality") == "antigravity"
    assert route("code_complete", priority="quality") == "antigravity"


def test_priority_does_not_override_consensus():
    # Consensus is explicitly exempt from priority overrides.
    assert route("consensus", priority="fast") == ["groq", "ollama"]
    assert route("consensus", priority="quality") == ["groq", "ollama"]


# ── Unknown task type → size rule fallback ────────────────────────────────────

def test_unknown_type_small_context_falls_back_to_groq():
    assert route("totally_made_up_type", context_chars=10) == "groq"


def test_unknown_type_large_context_falls_back_to_antigravity():
    assert route("totally_made_up_type", context_chars=50000) == "antigravity"


def test_unknown_type_default_context_is_groq():
    # context_chars defaults to 0, which is below the limit.
    assert route("nonexistent") == "groq"


# ── Auto task-type detection (keyword + size heuristic, no LLM) ────────────────

def test_detect_short_prompt_is_quick_fact():
    task_type, ctx = _detect_task_type("What is 2+2?")
    assert task_type == "quick_fact"
    assert ctx == 0


def test_detect_large_context_review_keyword():
    # Big context + a review keyword → code_review.
    task_type, ctx = _detect_task_type("Please review this whole module", context_chars=50000)
    assert task_type == "code_review"
    assert ctx == 50000


def test_detect_large_context_without_review_keyword():
    task_type, ctx = _detect_task_type(
        "Here is a giant blob of data to make sense of", context_chars=50000
    )
    assert task_type == "analyze_large"


# NOTE: detection short-circuits to quick_fact for prompts < 100 chars with no
# files, so keyword cases below use prompts >= 100 chars to exercise the keyword
# branches.

def test_detect_short_prompt_short_circuits_quick_fact():
    # A prompt under 100 chars with a code keyword is STILL quick_fact, because
    # the length short-circuit runs first. This pins that ordering.
    task_type, _ = _detect_task_type("refactor this function")
    assert task_type == "quick_fact"


def test_detect_transform_keyword():
    task_type, _ = _detect_task_type(
        "Please refactor this long function into smaller, well-named helper functions "
        "and clean up the control flow so it is much easier to read and maintain over time"
    )
    assert task_type == "code_transform"


def test_detect_code_complete_keyword():
    task_type, _ = _detect_task_type(
        "Implement a function that parses the configuration file and returns a dictionary "
        "object mapping each section name to its parsed key value pairs for the application"
    )
    assert task_type == "code_complete"


def test_detect_lint_keyword():
    task_type, _ = _detect_task_type(
        "There is a subtle bug somewhere in this module, can you please find the error and "
        "fix it for me without changing any of the surrounding public behavior at all here"
    )
    assert task_type == "lint"


def test_detect_creative_small_context():
    task_type, _ = _detect_task_type(
        "Write a short, warm welcoming message for our brand new customer onboarding email "
        "that sets a friendly tone and invites them to explore the product at their own pace"
    )
    assert task_type == "summarize_short"


def test_detect_creative_large_context_is_deep():
    # Creative keyword + total_context > 4000 (but <= GROQ limit) → deep_creative.
    # total_context comes from context_chars/files, not prompt length.
    task_type, ctx = _detect_task_type(
        "Compose a sprawling narrative piece that weaves together many threads and themes "
        "into one long, immersive story spanning several distinct chapters and viewpoints",
        context_chars=5000,
    )
    assert ctx == 5000
    assert task_type == "deep_creative"


def test_detect_end_to_end_routing_short_prompt_goes_groq():
    # Sanity: auto-detected short prompt routes to groq.
    task_type, ctx = _detect_task_type("hi there")
    assert route(task_type, context_chars=ctx) == "groq"


# ── Invariant: every static table entry routes to a real backend ──────────────

def test_route_table_targets_are_valid():
    valid = {"groq", "ollama", "antigravity", "context_dependent"}
    for task_type, target in ROUTE_TABLE.items():
        if isinstance(target, list):
            assert all(b in {"groq", "ollama", "antigravity"} for b in target)
        else:
            assert target in valid
