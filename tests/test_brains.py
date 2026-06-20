"""
Tests for helm/brains.py — the Jaccard agreement scoring in consensus().

consensus() fans out to backends in parallel. We mock the per-backend callers
so no network/LLM is touched, then assert the deterministic agreement math:
identical answers → confidence ~1.0 / agree=True; disjoint answers → low
confidence / agree=False.
"""

import helm.brains as brains


def _patch_backends(monkeypatch, groq_text, ollama_text):
    """Make the two stock backends return fixed canned text."""
    monkeypatch.setattr(
        brains, "_call_groq_simple",
        lambda prompt, system="": {"text": groq_text, "backend": "groq", "model": "mock"},
    )
    monkeypatch.setattr(
        brains, "_call_ollama_simple",
        lambda prompt, system="", model=None: {"text": ollama_text, "backend": "ollama", "model": "mock"},
    )


def test_identical_answers_score_near_one(monkeypatch):
    text = "the quick brown fox jumps over the lazy dog"
    _patch_backends(monkeypatch, text, text)

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert result["confidence"] == 1.0
    assert result["agree"] is True
    assert "agree" in result["summary"].lower()


def test_disjoint_answers_score_zero(monkeypatch):
    _patch_backends(monkeypatch, "alpha beta gamma delta", "one two three four")

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert result["confidence"] == 0.0
    assert result["agree"] is False
    assert "diverge" in result["summary"].lower()


def test_partial_overlap_scores_between(monkeypatch):
    # Sets: {a,b,c,d} vs {c,d,e,f} → intersection 2, union 6 → 1/3 ≈ 0.33.
    _patch_backends(monkeypatch, "a b c d", "c d e f")

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert 0.30 <= result["confidence"] <= 0.36
    # 0.33 is below the 0.4 agreement threshold.
    assert result["agree"] is False


def test_overlap_above_threshold_agrees(monkeypatch):
    # {a,b,c,d,e} vs {a,b,c,d,f} → intersection 4, union 6 → 0.667 > 0.4.
    _patch_backends(monkeypatch, "a b c d e", "a b c d f")

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert result["agree"] is True
    assert result["confidence"] > 0.4


def test_single_backend_cannot_compare(monkeypatch):
    # Only one backend yields usable text → agree=None, confidence 0.
    monkeypatch.setattr(
        brains, "_call_groq_simple",
        lambda prompt, system="": {"text": "lonely answer", "backend": "groq", "model": "mock"},
    )
    monkeypatch.setattr(
        brains, "_call_ollama_simple",
        lambda prompt, system="", model=None: {"error": "ollama down", "backend": "ollama"},
    )

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert result["agree"] is None
    assert result["confidence"] == 0.0
    assert "cannot compare" in result["summary"].lower()


def test_case_insensitive_agreement(monkeypatch):
    # consensus lowercases before comparing, so case must not affect the score.
    _patch_backends(monkeypatch, "Hello World Foo", "hello world foo")

    result = brains.consensus("anything", backends=["groq", "ollama"])

    assert result["confidence"] == 1.0
    assert result["agree"] is True
