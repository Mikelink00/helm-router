# Helm

[![CI](https://github.com/Mikelink00/helm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Mikelink00/helm-router/actions/workflows/ci.yml)
[![Tests](https://github.com/Mikelink00/helm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Mikelink00/helm-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

**Route every LLM call to the cheapest backend that can handle it.**

Helm is a small, dependency-light multi-LLM router. Instead of pinning one provider, you describe the *kind* of task and Helm picks a backend by task type, context size, latency, and cost. It defaults to cheap/local and escalates only when the task actually needs a bigger model. It also runs **parallel consensus**: ask several backends the same question and compare their answers.

```python
from helm import route, ask

route("code_complete")                        # -> "ollama"   (local, free, private)
route("quick_fact")                           # -> "groq"     (fast, cheap, hosted)
route("analyze_large", context_chars=50000)   # -> "antigravity" (huge context)

result = ask("Summarize this function", task_type="summarize_short")
print(result["text"], "via", result["backend"])
```

## Why

Most LLM code pins a single expensive model for everything. That is wasteful. A one-line formatting fix does not need a frontier model, and a 50K-token codebase review will not fit in a small one. The right move is to pay for capability only when the task needs it. Helm encodes that judgement once, in a routing table, so each call lands on the right tier automatically.

## How routing works

`route(task_type, context_chars, priority)` decides on four dimensions:

- **Task type.** Each known type maps to a backend in the routing table below.
- **Context size.** A few types are context-dependent: above `GROQ_CONTEXT_LIMIT` (8000 chars) they escalate to the large-context backend, otherwise they stay on Groq. Unknown task types fall back to this same size rule.
- **Latency.** Quick, interactive tasks route to Groq, which returns in roughly 2 to 5 seconds.
- **Cost.** Local Ollama is the default for repeatable code work (no token cost, no rate limits). Hosted backends are used where their capability earns it.

Priority flags override the table: `priority="fast"` forces Groq, `priority="quality"` forces the large-context backend.

| Task type | Routes to | Why |
|---|---|---|
| `quick_fact`, `format`, `summarize_short`, `memory`, `inbox` | **groq** | small and fast; hosted Llama is cheapest per second |
| `code_complete`, `code_transform`, `lint` | **ollama** | local, private, no token cost or rate limits |
| `deep_creative`, `research` | **antigravity** | needs a large-context model |
| `analyze_large`, `code_review`, `codebase_qa` | **context-dependent** | `> 8000 chars` -> antigravity, else groq |
| `consensus` | **["groq", "ollama"]** | cross-check two backends in parallel |

These are the actual defaults from `helm/router.py`. Task type can also be auto-detected from the prompt and any attached files (`task_type="auto"`) using a keyword and size heuristic (no LLM call).

## Backends

| Backend | What | Needs a key? | Notes |
|---|---|---|---|
| **ollama** | Any local Ollama model | No (local/free) | set `OLLAMA_URL` (default `http://127.0.0.1:11434`) and `OLLAMA_MODEL` (default `qwen2.5-coder:7b`) |
| **groq** | Groq-hosted Llama 3.3 70B | `GROQ_API_KEY` | fast (~2 to 5s); self-contained client in `helm/groq_client.py`. Free key at https://console.groq.com |
| **gemini** | Google Gemini API | `GEMINI_API_KEY` | used by the agentic runner (`helm/run.py`) as a paid last resort |
| **antigravity** | Free Gemini via desktop-app UI automation | No (but needs the app) | **experimental, optional**, macOS only. Lives in [`experimental/`](experimental/) |

The hosted backends read keys from environment variables only. Nothing is hard-coded. The experimental Antigravity backend is fully isolated: if a fresh clone cannot import or run it, those routes return a clean error or fall back, and the core router never depends on it.

## Quickstart

```bash
git clone <this-repo> helm-router && cd helm-router
pip install -r requirements.txt          # just `requests`

cp .env.example .env                      # then fill in GROQ_API_KEY etc.
set -a; source .env; set +a
```

A free Groq key is enough to use the hosted path. For the local path, install [Ollama](https://ollama.com) and pull a model (`ollama pull qwen2.5-coder:7b`). No key needed there.

```bash
# See where a task type routes (no API call, no key needed)
python3 -m helm.router route code_complete
python3 -m helm.router route analyze_large --context 50000

# Actually ask: routes, calls the backend, returns JSON
python3 -m helm.router ask "What is a monad, in one sentence?" --type summarize_short
python3 -m helm.router ask "Review this file" --file path/to/code.py

# Size-routed pre-commit review (skip < 50 lines, groq <= 500, escalate above)
git diff --cached | python3 -m helm.review
```

There is also an **agentic runner** (`helm/run.py`): a synchronous loop where a trust-gated backend issues shell commands one at a time, executed in a real PTY, with each command classified `safe` / `review` / `blocked` before it runs. Backend is auto-selected from available credentials (antigravity, then Gemini API, then Groq, then Ollama).

```bash
python3 -m helm.run --prompt "List all Python files and count total lines" --backend groq
```

## Consensus mode

`consensus()` queries multiple backends in parallel and compares their answers, defaulting to Groq plus Ollama. It scores pairwise agreement with a Jaccard word-overlap heuristic and flags whether the backends converge. This is a signal for low-confidence answers (where a cheap model and a different model disagree), not a verdict.

```bash
python3 -m helm.brains consensus "Best sort for nearly-sorted data?" --backends groq,ollama
```

## Configuration (env vars)

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | enable the groq backend | (unset) |
| `GROQ_BASE_URL` | override Groq endpoint | `https://api.groq.com/openai/v1` |
| `GEMINI_API_KEY` | enable the gemini-API backend | (unset) |
| `OLLAMA_URL` | local Ollama base URL | `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | local model id | `qwen2.5-coder:7b` |
| `HELM_BASE_DIR` | root for resolving relative file args | current working directory |
| `HELM_RESULTS_DIR` | where runner/dispatch artifacts go | `./.helm/results` |
| `HELM_DISABLE_ANTIGRAVITY` | hard-disable the experimental backend | (unset) |

## Layout

```
helm/
  router.py              # routing table + route() + ask()
  brains.py              # consensus / offload / dispatch orchestration
  run.py                 # agentic PTY loop (multi-backend, trust-gated)
  review.py              # size-routed diff review
  groq_client.py         # self-contained Groq HTTP client (GROQ_API_KEY)
  pty_exec.py            # stdlib PTY executor + command classifier
  antigravity_backend.py # optional adapter to the experimental backend
  paths.py               # configurable, project-agnostic paths
experimental/            # the Antigravity UI-automation backend (optional, macOS)
```

## Testing

The deterministic core — routing decisions, context-size escalation, priority
overrides, the auto-detection heuristic, diff-review thresholds, the consensus
agreement score, and the command-safety classifier — is covered by a pytest
suite that runs with no network access and no API keys.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

CI runs the suite on every push and pull request across Python 3.10 / 3.11 / 3.12
(see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## Why I built this

Running every prompt against a frontier model is how AI bills get out of hand without the output getting better. I wanted one routing layer that picks the cheapest backend a task can tolerate and only reaches for a stronger model when the task earns it, so cost tracks capability instead of habit.

## License

MIT (c) 2026 Mike Tovar.
