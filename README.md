# AI Arena

Pit your local [Ollama](https://ollama.com) models against each other. Each round, one model writes
questions in the areas you pick (math, coding, analytics, history…), the others answer them, and every
model judges the answers of the others. Results are scored per question, per area and per model, with
answer time as a criterion, and shown live in a web page.

## Features

- **Setup page**: pick the models, areas, number of rounds and questions per round.
- **Live execution diagram**: one lane per round (questions → answers → judging), with the call in
  progress, elapsed time and estimated time left.
- **Automatic answer checks** that don't depend on LLM judges:
  - numeric answers are compared with the expected value (fractions, %, LaTeX, π, √ understood);
  - coding answers run against unit tests in a macOS sandbox (no network, no file writes, time-limited).
- **Reference check**: before answering starts, each check's reference answer is verified by other
  models — or by Claude as referee (Opus 5.5, Sonnet 5.5 or Haiku 5.5, via the Anthropic API), which
  can also correct a wrong reference. Local models are the default; Claude is opt-in.
- **Judge-bias correction**: judges' scores are normalized (harsh vs. generous judges) and weighted by
  how well each judge agrees with the automatic checks and the other judges.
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
| `scoring.py` | Scores, judge normalization and reliability weights |
| `referee.py` | Claude as referee for reference answers |
| `index.html` | The web page (setup, live diagram, results) |

## License

[MIT](LICENSE)
