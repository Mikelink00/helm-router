# Helm

**Route every LLM call to the cheapest backend that can handle it.**

Helm is a small, dependency-light multi-LLM router. Instead of hard-coding one provider,
you describe the *kind* of task and Helm picks a backend by **cost, latency, and
capability** — defaulting to cheap/local and escalating only when the task actually needs
a bigger model. It also runs **parallel consensus**: ask several backends the same
question and compare their answers.

```python
from helm import route, ask

route("code_complete")                        # -> "ollama"   (local, free, private)
route("quick_fact")                           # -> "groq"     (fast, cheap, hosted)
route("analyze_large", context_chars=50000)   # -> "antigravity" (huge context)

result = ask("Summarize this function", task_type="summarize_short")
print(result["text"], "via", result["backend"])
```

## Why

Most LLM code pins a single expensive model for everything. That is wasteful: a one-line
formatting fix does not need a frontier model, and a 50K-token codebase review cannot fit
in a small one. Helm encodes that judgement once, in a routing table, so each call lands
on the right tier automatically.

## The routing idea

Each task type maps to a backend. Context-sensitive types switch on input size; a couple
map to a list for consensus. Priority flags (`fast`, `quality`) override the table.

| Task type | Routes to | Why |
|---|---|---|
| `quick_fact`, `format`, `summarize_short`, `memory`, `inbox` | **groq** | small + fast, cloud is cheapest-per-second |
| `code_complete`, `code_transform`, `lint` | **ollama** | local, private, no token cost or rate limits |
| `deep_creative`, `research` | **antigravity** | needs a large-context frontier model |
| `analyze_large`, `code_review`, `codebase_qa` | **context-dependent** | `> 8K chars` -> antigravity, else groq |
| `consensus` | **["groq", "ollama"]** | cross-check two backends in parallel |

Unknown task types fall back to size-based routing (small -> groq, large -> antigravity).
`priority="fast"` forces groq; `priority="quality"` forces antigravity.

## Backends

| Backend | What | Needs a key? | Notes |
|---|---|---|---|
| **groq** | Groq-hosted Llama 3.3 70B | `GROQ_API_KEY` | fast (~2-5s); self-contained client in `helm/groq_client.py` |
| **ollama** | Any local Ollama model | no | set `OLLAMA_URL` (default `http://127.0.0.1:11434`) and `OLLAMA_MODEL` |
| **gemini** | Google Gemini API | `GEMINI_API_KEY` | used by the agentic runner as a paid last resort |
| **antigravity** | Free Gemini via desktop-app UI automation | no (but needs the app) | **experimental, optional** — see [`experimental/`](experimental/) |

The cloud backends read keys from environment variables only. Nothing is ever hard-coded.

## Install

```bash
git clone <this-repo> helm-router && cd helm-router
pip install -r requirements.txt          # just `requests`

cp .env.example .env                      # then fill in GROQ_API_KEY etc.
set -a; source .env; set +a
```

A free Groq key (https://console.groq.com) is enough to use the hosted path. For the
local path, install [Ollama](https://ollama.com) and pull a model (e.g.
`ollama pull qwen2.5-coder:7b`). No key needed there.

## Quickstart

```bash
# See where a task type routes (no API call, no key needed)
python3 -m helm.router route code_complete
python3 -m helm.router route analyze_large --context 50000

# Actually ask — routes, calls the backend, returns JSON
python3 -m helm.router ask "What is a monad, in one sentence?" --type summarize_short
python3 -m helm.router ask "Review this file" --file path/to/code.py

# Consensus: query multiple backends and compare
python3 -m helm.brains consensus "Best sort for nearly-sorted data?" --backends groq,ollama

# Pre-commit review: routes by diff size (skip < 50 lines, groq <= 500, antigravity above)
git diff --cached | python3 -m helm.review
```

There is also an **agentic runner** (`helm/run.py`): a synchronous loop where a trusted
backend issues shell commands one at a time, gated by a trust level, executed in a real
PTY. Commands are classified `safe` / `review` / `blocked` before running.

```bash
python3 -m helm.run --prompt "List all Python files and count total lines" --backend groq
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

## Status / honesty

- **groq + ollama paths are solid** and the everyday point of the project.
- The **gemini-API backend** in the runner is functional but lightly exercised.
- The **antigravity backend is experimental** — it drives a desktop app via screen
  capture + OCR + simulated keystrokes (macOS only) and is isolated in
  [`experimental/`](experimental/). The core router never depends on it; if it is not
  installed or running, those routes degrade gracefully to an error or a fallback.
- The **consensus** comparison uses a simple Jaccard word-overlap heuristic to flag
  agreement/divergence — a signal, not a verdict.

## Layout

```
helm/
  router.py             # routing table + route() + ask()
  brains.py             # consensus / offload / dispatch orchestration
  run.py                # agentic PTY loop (multi-backend, trust-gated)
  review.py             # size-routed diff review
  groq_client.py        # self-contained Groq HTTP client (GROQ_API_KEY)
  pty_exec.py           # stdlib PTY executor + command classifier
  antigravity_backend.py# optional adapter to the experimental backend
  paths.py              # configurable, project-agnostic paths
experimental/           # the Antigravity UI-automation backend (optional, macOS)
```

## License

MIT (c) 2026 Mike Tovar.
