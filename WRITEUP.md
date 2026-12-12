# Talent Market Scout technical write-up

## Architecture

The application uses a LangGraph `StateGraph` for a task with distinct decisions and measurable outputs. The typed state carries the interpreted request, clarification history, search plan, collected postings, retry count, analysis, and final brief. Explicit conditional edges decide whether to ask a question, whether validation allows the search to proceed, and whether the evidence warrants another search. The search can broaden twice while preserving location and explicit hiring constraints.

Gemini emits calls to a bound Adzuna tool. The graph verifies each call against the plan before making the request. After relevance filtering and deduplication, a separate Gemini call extracts skills from batches of descriptions. Python validates the mentions, combines counts across batches, and computes demand and compensation. Gemini selects which verified facts to foreground. The same Pydantic report supplies the JSON and Markdown exports.

## Human-in-the-loop

When the role or location is unclear, the clarification node calls `interrupt()` with targeted questions. `InMemorySaver` checkpoints the graph under a thread ID. The CLI or Streamlit gathers answers and calls `Command(resume=...)` with that ID, allowing the node to continue with the answers and previously resolved requirements. A brief run allows up to three rounds and ends with an explanation when a vague reply leaves the request unresolved.

## Failure Modes

Adzuna coverage and query limits make the collected jobs a sample. Descriptions can be short, employer and location labels can be sparse, and the extraction model can miss available skills. Failed batches reduce reported coverage. Compensation excludes estimated pay, invalid values, and incompatible currencies. Sparse disclosures can leave pay metrics unavailable. The hiring outlook reflects employer posting pressure and has no candidate supply or time-to-hire data. The in-memory checkpoint is lost on restart.

## What's Next

Evaluate relevance and skill recall against a small, manually labelled set across several markets. Use those results to tune confidence thresholds and measure how employer coverage changes over time. For a production pilot, add a durable checkpoint store only if recruiters need to resume across sessions or restarts.
