# Talent Market Scout

Phase 1 collects real job postings from Adzuna for a natural-language hiring request. The CLI returns JSON with the interpreted requirements, search plan, deduplicated postings, salary provenance, assumptions and any errors or coverage limits.

## Setup

From the project directory in PowerShell with Python 3.12 installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

Fill in `GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. Keep the example `GEMINI_MODEL=gemini-3.8-flash` or set a model available to your account that supports function calling and structured output. Gemini handles extraction and planning with structured output, and emits the job-search function call in a separate request. [Gemini model capabilities](https://aistudio.google.com/docs/models/gemini-3.8-flash) · [Adzuna API access](https://developer.adzuna.com/overview)

## Run

```powershell
.\.venv\Scripts\python.exe -m talent_scout "Data Analyst, Bangalore"
.\.venv\Scripts\python.exe -m talent_scout "Engineer, Texas"
```

For the second request, answer the clarification prompt with `Software Engineer`. The CLI writes prompts to stderr and the final JSON to stdout. An unresolved request or provider error exits with status 2 and includes any evidence already collected.

## Workflow

```mermaid
flowchart LR
    A([Start]) --> B[Intake and validation]
    B -->|Ambiguous| C[Interrupt and validate answers on resume]
    B -->|Clear| D[Plan search]
    C -->|Resolved| D
    B -->|Invalid| H([Return evidence and notes])
    C -->|Still ambiguous| H
    D --> E[Gemini calls the Adzuna tool]
    D -->|Planning error| H
    E --> F[Filter and deduplicate]
    F -->|Below target and retries available| G[Broaden search]
    G --> D
    F -->|Target reached, retry limit, or provider error| H
```

The in-memory checkpoint allows one clarification round per run. Resume uses the same thread ID. Searches default to a 30-day lookback and a target of 12 postings. Up to two broadening retries can extend the lookback and try equivalent titles. Location, country and explicit seniority or work arrangement carry through each round. The tool checks the Gemini call against the plan before using it. Adzuna pagination and HTTP retries have independent limits in `.env.example`.

Relevance checks use title phrases, Adzuna location labels and explicit seniority or work-arrangement markers when requested. Sparse job descriptions and location labels can reduce coverage. Salary provenance comes from Adzuna's prediction flag when present. Salary values stay in the source market's currency. [Adzuna search response](https://developer.adzuna.com/docs/search)

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not live"
```

Both live smoke cases use the same graph as the CLI. Each checks for a real posting with an Adzuna ID and URL using the supplied credentials and current job inventory.

```powershell
$env:SCOUT_LIVE_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q -m live -rs
Remove-Item Env:SCOUT_LIVE_TESTS
```

## Files

| Path | Purpose |
| --- | --- |
| `talent_scout/graph.py` | LangGraph workflow, Gemini prompts and tool-call validation |
| `talent_scout/adzuna.py` | LangChain jobs tool, Adzuna HTTP client and normalization |
| `talent_scout/relevance.py` | Relevance rules and deduplication |
| `talent_scout/models.py` | Settings, schemas and typed state |
| `talent_scout/__main__.py` | Interactive CLI and JSON output |
| `tests/test_graph.py` and `tests/test_live.py` | Mocked workflow tests and live smoke tests |
| `requirements*.txt`, `pytest.ini`, `.env.example`, `.gitignore` | Setup and configuration |
