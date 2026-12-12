from uuid import uuid4

import httpx
import streamlit as st
from langgraph.types import Command
from pydantic import ValidationError

from talent_scout.brief import (
    MarketBrief, evidence_link, md, money, percent_text, salary_range, to_json, to_markdown,
)
from talent_scout.graph import build_graph
from talent_scout.models import Settings

STAGES = {
    "intake": "Understanding the hiring request",
    "clarify": "Checking clarification",
    "plan_search": "Planning the job search",
    "search": "Searching Adzuna job postings",
    "filter_postings": "Checking posting relevance",
    "batch_analysis": "Analysing job descriptions",
    "market_statistics": "Calculating market statistics",
    "generate_brief": "Generating the market brief",
}


def execute(value) -> None:
    session = st.session_state
    session.phase = "running"
    with st.status("Starting analysis", expanded=True) as status:
        try:
            if "graph" not in session:
                # The graph captures this client for later same-thread resumptions.
                try:
                    settings = Settings()
                except ValidationError:
                    session.phase = "failed"
                    session.message = "Configure Gemini and Adzuna credentials and the model in .env, then start a new analysis."
                    status.update(label="Configuration required", state="error", expanded=False)
                    return
                client = httpx.Client()
                try:
                    session.graph = build_graph(settings, client, market_brief=True)
                except Exception:
                    client.close()
                    raise
            for event in session.graph.stream(value, session.thread, stream_mode="tasks"):
                label = STAGES.get(event["name"])
                if label and "input" in event:
                    status.update(label=label)
            snapshot = session.graph.get_state(session.thread)
            if snapshot.interrupts:
                session.questions = snapshot.interrupts[0].value["questions"]
                session.round = len(snapshot.values.get("clarification_history", []))
                session.phase = "clarifying"
                status.update(label="Awaiting clarification", state="complete", expanded=False)
            else:
                session.report = snapshot.values["report"]
                session.phase = "completed"
                failed = bool(snapshot.values["errors"] and not session.report.run_notes.relevant_postings)
                session.outcome = "Search failed · limited brief available" if failed else "Analysis complete"
                status.update(label=session.outcome, state="error" if failed else "complete", expanded=False)
        except Exception as exc:
            session.phase = "failed"
            session.message = f"The run stopped unexpectedly ({type(exc).__name__}). Start a new analysis to retry."
            status.update(label="Analysis failed", state="error", expanded=False)


def display_report(brief: MarketBrief) -> None:
    stats = brief.insights.statistics
    pay = stats.compensation
    notes = brief.run_notes
    st.subheader("Market report")
    st.caption("Adzuna posting sample · Compensation in annual source or requested currency")
    for col, (label, value) in zip(st.columns(5), [
        ("Relevant postings", stats.collected), ("Analysed postings", stats.analysed),
        ("Median annual pay", money(pay.median, pay.currency)),
        ("Middle 50% annual pay", salary_range(pay.currency, pay.p25, pay.p75)),
        ("Salary disclosure", percent_text(pay.disclosure_percent)),
    ], strict=True):
        col.metric(label, value, border=True)
    if notes.failures:
        st.warning("This brief includes partial results. See Run notes for provider or analysis failures.")
    if not stats.collected:
        st.info("No relevant postings were available for this run.")

    st.markdown("### Summary")
    st.markdown(" ".join(map(md, brief.summary)))
    st.markdown("### Insights")
    for finding in brief.insights.findings:
        with st.container(border=True):
            st.markdown(f"**{finding.topic}** · {finding.confidence} confidence · {finding.supporting_count} supporting postings")
            st.markdown(md(finding.finding))
            if finding.caveat:
                st.caption(finding.caveat)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Top hiring employers")
        if stats.employers:
            st.dataframe([{"Employer": item.label, "Postings": item.count} for item in stats.employers], hide_index=True)
        else:
            st.caption("Employer data unavailable.")
    with right:
        st.markdown("#### Top requested skills")
        if stats.skills:
            st.dataframe([
                {"Skill": item.label, "Postings": item.count, "Share analysed": percent_text(item.percent)}
                for item in stats.skills[:10]
            ], hide_index=True)
        else:
            st.caption("Skill data unavailable.")
    st.caption(f"{stats.recent_count} postings dated within the last 30 days · "
               f"{pay.valid_count} comparable disclosed salaries")

    st.markdown("### Recommendations")
    st.text(f"Suggested job title · {brief.recommendations.suggested_title or 'Unavailable'}")
    band = brief.recommendations.salary_band
    st.text(f"Recommended annual salary band · {salary_range(band.currency, band.lower, band.upper) if band else 'Unavailable'}")
    st.text(f"Priority skills · {', '.join(brief.recommendations.priority_skills) or 'Unavailable'}")
    st.markdown("### Hiring outlook")
    st.markdown(f"**{brief.hiring_outlook.rating}** · {brief.hiring_outlook.reason}")
    st.caption("Directional signal from job posting activity. Candidate supply and time-to-hire are outside this sample.")

    with st.expander("Run notes"):
        st.text(f"Original request · {notes.original_request}")
        st.text("Resolved request · " + ", ".join(
            f"{key.replace('_', ' ')} = {value}" for key, value in notes.resolved_request.model_dump(exclude_none=True).items()
        ))
        for exchange in notes.clarifications:
            for question, answer in zip(exchange["questions"], exchange["answers"], strict=True):
                st.text(f"{question} → {answer or 'Unanswered'}")
        st.text(f"Broadening retries · {notes.search_retries}")
        for note in [*notes.search_assumptions, *notes.search_log, *notes.failures, *notes.limitations]:
            st.markdown(f"- {md(note)}")
        if pay.exclusions:
            st.markdown("**Salary exclusions**")
            st.text(", ".join(f"{reason.replace('_', ' ')} ({count})" for reason, count in pay.exclusions.items()))
    with st.expander("Supporting evidence"):
        links = {item.posting_id: evidence_link(item) for item in notes.evidence}
        for finding in brief.insights.findings:
            refs = ", ".join(links[key] for key in finding.evidence_ids)
            st.markdown(f"**{finding.topic}** · {refs or 'No supporting postings'}")
        for item in notes.evidence:
            st.markdown(f"- {links[item.posting_id]} · {md(item.title)} · {md(item.employer or 'Unknown employer')}")
    json_col, md_col = st.columns(2)
    json_col.download_button("Download JSON", data=to_json(brief), file_name="market-brief.json", mime="application/json",
                             on_click="ignore")
    md_col.download_button("Download Markdown", data=to_markdown(brief), file_name="market-brief.md", mime="text/markdown",
                           on_click="ignore")


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="wide")
    st.title("Talent Market Scout")
    st.caption("Build an evidence-backed hiring brief from real job postings.")
    session = st.session_state
    session.setdefault("phase", "idle")
    if session.phase == "running":
        session.phase = "failed"
        session.message = "The previous execution stopped. Start a new analysis to retry."
    if session.phase in {"clarifying", "completed", "failed"} and st.button("New analysis"):
        for key in ("thread", "questions", "round", "report", "outcome", "message"):
            session.pop(key, None)
        session.phase = "idle"
    if session.phase == "idle":
        st.subheader("Hiring request")
        st.caption("Examples · Data Analyst, Bangalore · Engineer, Texas")
        with st.form("hiring_request"):
            request = st.text_area("Role and location", placeholder="e.g. Senior Data Analyst, Bangalore", max_chars=2000)
            start = st.form_submit_button("Start analysis", type="primary")
        if start and request.strip():
            session.thread = {"configurable": {"thread_id": str(uuid4())}}
            execute({"request": request.strip()})
            st.rerun()
        elif start:
            st.warning("Enter a hiring request to continue.")
    if session.phase == "clarifying":
        st.info("Awaiting clarification")
        with st.form(f"clarifications_{session.thread['configurable']['thread_id']}_{session.round}"):
            answers = [
                st.text_input(question, key=f"clarification_{session.round}_{i}", max_chars=500)
                for i, question in enumerate(session.questions)
            ]
            resume = st.form_submit_button("Resume analysis", type="primary")
        if resume and any(answer.strip() for answer in answers):
            execute(Command(resume=answers))
            st.rerun()
        elif resume:
            st.warning("Enter at least one clarification answer.")
    if session.phase == "completed":
        st.caption(session.outcome)
        display_report(session.report)
    elif session.phase == "failed":
        st.error(session.message)


main()
