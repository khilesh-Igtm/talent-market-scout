# Talent Market Scout

Talent Market Scout collects relevant Adzuna postings for a natural-language hiring request and turns them into a recruiter-facing market brief. Streamlit presents the evidence and offers JSON and Markdown downloads. The collection CLI remains available.

## Setup

From the project directory in PowerShell with Python 3.12 installed:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

Fill in `GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`. Keep the example `GEMINI_MODEL=gemini-3.8-flash` or set a model available to your account that supports function calling and structured output. Gemini handles extraction and planning with structured output, and emits the job-search function call in a separate request. [Gemini model capabilities](https://aistudio.google.com/docs/models/gemini-3.8-flash) · [Adzuna API access](https://developer.adzuna.com/overview)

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

Add `--brief-dir` to run market analysis and save both files:

```powershell
.\.venv\Scripts\python.exe -m talent_scout "Data Analyst, Bangalore" --brief-dir .\reports
```

## Workflow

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
    J --> K[Validate and render market brief]
```

Market brief runs support up to three clarification rounds. The collection-only CLI keeps its single-round flow. Resume uses the same thread ID. Searches default to a 30-day lookback and a target of 12 postings. Up to two broadening retries can extend the lookback and try equivalent titles. Location, country and explicit seniority or work arrangement carry through each round. The tool checks the Gemini call against the plan before using it. Adzuna pagination and HTTP retries have independent limits in `.env.example`.

Relevance checks use title phrases, Adzuna location labels and explicit seniority or work-arrangement markers when requested. Sparse job descriptions and location labels can reduce coverage. Salary provenance comes from Adzuna's prediction flag when present. Salary values stay in the source market's currency. [Adzuna search response](https://developer.adzuna.com/docs/search)

## Analysis and confidence

- **Demand** uses deduplicated sample volume, employer counts, and available UTC posting dates. A posting is recent when its date falls within the last 30 calendar days including the report date. Missing and future dates are excluded from the date distribution.
- **Skills** uses sequential Gemini batches of up to 16 descriptions by default. Count and description-length limits are configurable. Python verifies each proposed skill against its source description, normalizes aliases, and counts each skill once per posting. Percentages use all successfully analysed postings across batches. Missing descriptions, discarded mentions, and failed batches are reported.
- **Compensation** uses positive employer-disclosed bounds in the requested currency, or the source market currency when unspecified. Adzuna bounds without a period are assumed annual. Explicit monthly and hourly rates use 12 months and 2,080 hours per year. Python uses a midpoint for two valid bounds, the amount for a single bound, and inclusive quartiles from at least three comparable salaries. Reversed ranges, unusable values, estimated or unknown pay, and incompatible currencies are excluded. No exchange rate is assumed. Disclosure percentage counts postings flagged as disclosed even if their bounds are excluded from salary statistics.
- **Demand and skill confidence** is High at 20 supporting postings, 75% coverage, and 60% consistency. Medium starts at five postings, 40% coverage, and 30% consistency. Demand uses date coverage and employer label availability. Skills use successful analysis coverage and skill prevalence. Provider errors lower demand confidence.
- **Compensation confidence** is High at 15 valid salaries, 50% disclosure, 40% valid salary coverage, and a P75/P25 ratio of at most 1.75. Medium starts at five valid salaries, 25% disclosure, 20% coverage, and a ratio of at most 2.5. Other cases are Low. A salary recommendation requires at least Medium confidence.
- **Hiring outlook** estimates employer posting pressure. A Medium or High confidence sample with at least 20 recent postings and eight employers gives *Hard to fill*. With at least 12 collected postings, at most three recent postings, and at most three employers it gives *Favourable*. All other cases use *Competitive*, including limited-evidence cases. Candidate supply and time-to-hire are outside the sample.

Gemini uses a validated selection schema to prioritize approved summary facts, findings, titles, and skills. The program supplies the computed numbers and evidence, checks the selected references and renders both file formats from the same report. A failed model selection falls back to the verified findings.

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
