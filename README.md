# Talent Market Scout

A job title and location tell a recruiter what to search for, but provide little evidence about hiring demand, compensation, or common skills. Talent Market Scout turns a natural-language hiring request into a brief grounded in a sample of relevant Adzuna postings.

- Clarifies ambiguous requests before searching and resumes the same run after the recruiter answers.
- Searches real postings through a Gemini tool call, deduplicates results, and broadens the search at most twice.
- Produces a five-section brief with traceable posting evidence, confidence tags, and matching JSON and Markdown exports.

**Stack** · Python 3.12, LangGraph, LangChain, Gemini, Adzuna, HTTPX, Pydantic, Streamlit, and pytest.

## Setup

Install Python 3.12 and Git, and obtain Gemini and Adzuna API credentials. In PowerShell, run the following from the directory where you keep projects.

```powershell
git clone https://github.com/khilesh-Igtm/talent-market-scout.git
Set-Location talent-market-scout
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

| Environment variable | Use |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini API key |
| `GEMINI_MODEL` | A Gemini model available to your account that supports function calling and structured output. The template uses `gemini-3.8-flash`. |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Adzuna application credentials |
| Optional settings in [`.env.example`](.env.example) | Search lookback and target, pagination, timeouts, and analysis batch and retry limits |

Put credentials in the local `.env` file. The template documents the supported settings. [Gemini model capabilities](https://aistudio.google.com/docs/models/gemini-3.8-flash) · [Adzuna API access](https://developer.adzuna.com/overview)

## Run the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Try `Data Analyst, Bangalore` for a direct run or `Engineer, Texas` and answer `Software Engineer` when prompted. The app keeps the compiled graph and checkpoint in the current Streamlit session. Starting a new analysis creates a new thread ID. A browser reload can end the session and discard the checkpoint. [Streamlit Session State](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state)

## Run the CLI

```powershell
.\.venv\Scripts\python.exe -m talent_scout "Data Analyst, Bangalore"
.\.venv\Scripts\python.exe -m talent_scout "Engineer, Texas"
```

For the second request, answer the clarification prompt with `Software Engineer`. The CLI writes prompts to stderr and the final JSON to stdout. An unresolved request or provider error exits with status 2 and includes any evidence already collected.

Add `--brief-dir` to run market analysis and save both files.

```powershell
.\.venv\Scripts\python.exe -m talent_scout "Data Analyst, Bangalore" --brief-dir .\reports
```

## Architecture

```mermaid
flowchart LR
    A([Start]) --> B[Intake and validation]
    B -->|Ambiguous| C[Interrupt and validate answers on resume]
    B -->|Clear| D[Plan search]
    C -->|Resolved| D
    C -->|More detail needed| C
    B -->|Invalid| H[Finalize collected evidence]
    C -->|Still ambiguous| H
    D --> E[Gemini calls the Adzuna tool]
    D -->|Planning error| H
    E --> F[Filter and deduplicate]
    F -->|Below target and retries available| G[Broaden search]
    G --> D
    F -->|Target reached, retry limit, or provider error| H
    H --> I[Batch skill extraction]
    I --> J[Aggregate market statistics]
    J --> K[Generate and validate market brief]
    K --> L([End])
```

The typed state holds requirements, clarification history, the plan, postings, the broadening count, analysis, and the brief. Conditional edges handle intake ambiguity, validation after clarification, planning failure, and search sufficiency. `interrupt()` pauses inside the clarification node. `InMemorySaver` stores the graph state, and `Command(resume=...)` resumes with the same thread ID. Brief runs support up to three clarification rounds. Collection-only CLI runs end after evidence collection and allow one clarification round.

Gemini plans the search with structured output and separately emits arguments for the bound LangChain `search_adzuna_jobs` tool. The graph validates those arguments against the approved plan before execution. The default search starts at 30 days and targets 12 relevant postings. Broadening can extend the lookback or try equivalent titles while retaining the same hiring scope. Pagination and HTTP retries have separate limits.

Relevance checks use title phrases, Adzuna location labels and explicit seniority or work-arrangement markers when requested. Sparse job descriptions and location labels can reduce coverage. Salary provenance comes from Adzuna's prediction flag when present. Salary values stay in the source market's currency. [Adzuna search response](https://developer.adzuna.com/docs/search)

## Analysis and confidence

- **Demand** uses deduplicated sample volume, employer counts, and available UTC posting dates. A posting is recent when its date falls within the last 30 calendar days including the report date. Missing and future dates are excluded from the date distribution.
- **Skills** uses sequential Gemini batches of up to 16 descriptions by default. Count and description-length limits are configurable. Python verifies each proposed skill against its source description, normalizes aliases, and counts each skill once per posting. Percentages use all successfully analysed postings across batches. Missing descriptions, discarded mentions, and failed batches are reported.
- **Compensation** uses positive employer-disclosed bounds in the requested currency, or the source market currency when unspecified. Adzuna bounds without a period are assumed annual. Explicit monthly and hourly rates use 12 months and 2,080 hours per year. Python uses a midpoint for two valid bounds, the amount for a single bound, and inclusive quartiles from at least three comparable salaries. Reversed ranges, unusable values, estimated or unknown pay, and incompatible currencies are excluded. No exchange rate is assumed. Disclosure percentage counts postings flagged as disclosed even if their bounds are excluded from salary statistics.
- **Demand and skill confidence** is High at 20 supporting postings, 75% coverage, and 60% consistency. Medium starts at five postings, 40% coverage, and 30% consistency. Demand uses date coverage and employer label availability. Skills use successful analysis coverage and skill prevalence. Provider errors lower demand confidence.
- **Compensation confidence** is High at 15 valid salaries, 50% disclosure, 40% valid salary coverage, and a P75/P25 ratio of at most 1.75. Medium starts at five valid salaries, 25% disclosure, 20% coverage, and a ratio of at most 2.5. Other cases are Low. A salary recommendation requires at least Medium confidence.
- **Hiring outlook** estimates employer posting pressure. A Medium or High confidence sample with at least 20 recent postings and eight employers gives *Hard to fill*. With at least 12 collected postings, at most three recent postings, and at most three employers it gives *Favourable*. All other cases use *Competitive*, including limited-evidence cases. Candidate supply and time-to-hire are outside the sample.

Gemini uses a validated selection schema to prioritize approved summary facts, findings, titles, and skills. The program supplies the computed numbers and evidence, checks the selected references and renders both file formats from the same report. A failed model selection falls back to the verified findings.

## Verified example runs

| Hiring request | Briefs | Execution notes |
| --- | --- | --- |
| Data Analyst, Bangalore | [JSON](samples/clear-request/brief.json) · [Markdown](samples/clear-request/brief.md) | [Run notes](samples/clear-request/run-notes.md) |
| Engineer, Texas | [JSON](samples/ambiguous-request/brief.json) · [Markdown](samples/ambiguous-request/brief.md) | [Run notes and clarification transcript](samples/ambiguous-request/run-notes.md) |

## Known limitations

- Job-board coverage, query scope, and available descriptions shape the sample. Posting volume gives a directional view of employer demand.
- Salary estimates and mismatched currencies are excluded from compensation statistics. Sparse disclosures can leave the median and salary recommendation unavailable.
- Exact-text skill checks reduce unsupported claims. They can miss skills in shortened descriptions or phrased differently from model output.
- Checkpoints live in memory for the current process. Restarting it clears the run.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q -m "not live"
```

The live suite checks both collection-only requests and both Streamlit flows. It uses the configured providers and current job inventory. Streamlit AppTest exercises the UI and checkpointed resume through the app script. [Streamlit AppTest documentation](https://docs.streamlit.io/develop/concepts/app-testing)

```powershell
$env:SCOUT_LIVE_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -q -m live -rs
Remove-Item Env:SCOUT_LIVE_TESTS
```

## Files

| Path | Purpose |
| --- | --- |
| `talent_scout/graph.py` | LangGraph workflow, Gemini prompts and tool-call validation |
| `talent_scout/market.py`, `analysis.py`, `statistics.py`, `brief.py` | Phase 2 graph nodes, evidence extraction, calculations, reporting, and exports |
| `talent_scout/adzuna.py` | LangChain jobs tool, Adzuna HTTP client and normalization |
| `talent_scout/relevance.py` | Relevance rules and deduplication |
| `talent_scout/models.py` | Settings, schemas and typed state |
| `talent_scout/__main__.py` | Interactive CLI and JSON output |
| `streamlit_app.py`, `.streamlit/config.toml` | Recruiter interface and theme |
| `tests/` | Collection, market analysis, UI, and live smoke tests |
| `requirements*.txt`, `pytest.ini`, `.env.example`, `.gitignore` | Setup and configuration |
