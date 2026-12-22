# AI Arena

Pit your local [Ollama](https://ollama.com) models against each other. Each round, one model writes
questions in the areas you pick (math, coding, analytics, history…), the others answer them, and every
model judges the answers of the others. Results are scored per question, per area and per model, with
answer time as a criterion, and shown live in a web page.

## Features

- **Setup page**: pick the models, areas, number of rounds and questions per round. Optionally browse
  the Ollama library and download models (sizes that won't fit in memory are hidden).
- **Live network view**: the models as nodes, with animated links for every question, answer,
  reference check and judgement. Line width shows how many interactions, brightness how many tokens
  each one took. The model at work, the question master and the models loaded in memory are marked.
  Finished runs can be replayed. A lanes view (questions → answers → judging per round) is also available.
- **Resource telemetry** (macOS): CPU, GPU, memory and memory pressure, models in memory, tokens,
  model load times, and a per-model efficiency table (GPU use, CPU cores, memory, tokens/s, tokens/s per GB).
- **Automatic answer checks** that don't depend on LLM judges:
  - numeric answers are compared with the expected value (fractions, %, LaTeX, π, √ understood);
  - coding answers run against unit tests in a macOS sandbox (no network, no file writes, time-limited).
- **Built-in tests**, generated and graded by code, answered by every model each round:
  - *instruction following*: a short text with 2–3 rules a program can verify (word limits, bullet
    counts, required words, no commas, upper/lower case, JSON, fixed start or ending…);
  - *hallucination traps*: questions about invented books, countries, scientists, elements… where
    the right answer is to say they don't exist. About one in four is a real control question, to
    catch models that refuse everything.
- **Head-to-head comparisons**: each pair of answers is shown to two other models, in opposite
  orders, who pick the better one. A Bradley–Terry (Elo-style) rating with 95% intervals and
  possible-rank ranges separates models whose scores out of 10 are close.
- **Reference check**: before answering starts, each check's reference answer is verified by other
  models — or by Claude as referee (Opus 5.5, Sonnet 5.6, Sonnet 5.5 or Haiku 5.5, via the Anthropic API), which
  can also correct a wrong reference. Claude is the default; other local models (free) or no check can be chosen instead.
- **Judge-bias correction**: judges' scores are normalized (harsh vs. generous judges) and weighted by
  how well each judge agrees with the automatic checks (not with the other judges, so weaker
  judges cannot out-vote a stronger one).
- **Thinking models** (qwen3, deepseek-r1, gpt-oss…) can reason before answering (Setup option, on
  by default); judging, comparisons and question writing stay direct.
- **Results**: leaderboard, score per model and area (table and chart), judge statistics, and every
  question with its answers, check results and judge reasons. Scoring settings (speed weight,
  auto-check weight, normalization, judge weights) can be changed after a run.
- Runs are saved in `results/` and can be reopened from the page.

## Requirements

- macOS (the code sandbox uses `sandbox-exec`; on other systems code tests run without it)
- [Ollama](https://ollama.com) running locally with at least two models
- Python 3.8+ for the arena itself (standard library only)
- Optional, for the Claude referee: Python 3.10+ and the `anthropic` package

## Run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # only needed for the Claude referee
.venv/bin/python arena.py
```

Then open http://localhost:8765.

The server only listens on `127.0.0.1` and refuses requests from other sites or host names.

Environment variables: `OLLAMA_HOST` (default `http://localhost:11434`), `ARENA_PORT` (default `8765`).

### Claude referee (optional)

The referee is billed to your Anthropic Console organization (API credits, separate from a claude.ai
plan). Sign in with Anthropic's CLI, or set `ANTHROPIC_API_KEY`:

```bash
brew install anthropics/tap/ant
ant auth login
```

Only the questions are sent to Anthropic, never the local models' answers. With Haiku 5.5 a typical run
costs well under a cent; the page shows the cost per run. If the account has no credits or the call
fails, the arena falls back to the local models.

## Files

| File | Role |
|---|---|
| `arena.py` | Arena engine (rounds, Ollama calls, timing) and the local web server |
| `checks.py` | Automatic answer checks: number parsing and sandboxed code tests |
| `builtin.py` | Built-in instruction-following tests and hallucination traps |
| `scoring.py` | Scores, judge normalization and reliability weights, head-to-head rating |
| `referee.py` | Claude as referee for reference answers |
| `resources.py` | CPU, GPU, memory and loaded-model readings |
| `library.py` | Ollama library catalog and model downloads |
| `index.html` | The web page (setup, live diagram, results) |

## License

[MIT](LICENSE)
