#!/usr/bin/env python3
"""
helm/groq_client.py — Self-contained Groq backend.

A thin wrapper over the Groq HTTP API (OpenAI-compatible chat completions).
Reads the API key from the GROQ_API_KEY environment variable. No config files,
no external project couplings — just `requests` and an env var.

Get a free key at https://console.groq.com.

Model shortcuts:
    "quick"   → llama-3.1-8b-instant      (fast, cheap)
    "complex" → llama-3.3-70b-versatile   (stronger, default for routing)

Any other string is passed through as a literal Groq model id.
"""

import os

import requests

GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

MODEL_MAP = {
    "quick": "llama-3.1-8b-instant",
    "complex": "llama-3.3-70b-versatile",
}


class GroqError(RuntimeError):
    """Raised on a missing key or an API failure."""


def is_available() -> bool:
    """True if a GROQ_API_KEY is present in the environment."""
    return bool(os.environ.get("GROQ_API_KEY"))


def call(
    model: str,
    prompt: str,
    system_prompt: str = None,
    temperature: float = 0.3,
    max_tokens: int = 2000,
    timeout: int = 60,
) -> str:
    """
    Call the Groq chat-completions API and return the response text.

    Args:
        model: A shortcut ("quick"/"complex") or a literal Groq model id.
        prompt: The user message.
        system_prompt: Optional system message.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens in the response.
        timeout: HTTP timeout in seconds.

    Returns:
        The assistant's reply text.

    Raises:
        GroqError: If no key is set or the API returns an error.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise GroqError("GROQ_API_KEY is not set. Get a free key at https://console.groq.com")

    actual_model = MODEL_MAP.get(model, model)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": actual_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    try:
        resp = requests.post(
            f"{GROQ_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except requests.RequestException as e:
        raise GroqError(f"Groq API error: {e}") from e
    except (KeyError, IndexError) as e:
        raise GroqError(f"Unexpected Groq response shape: {e}") from e


if __name__ == "__main__":
    import sys

    q = sys.argv[1] if len(sys.argv) > 1 else "What is 2+2? One sentence."
    print(call("complex", q, system_prompt="Answer concisely."))
