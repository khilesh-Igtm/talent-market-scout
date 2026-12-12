import json
from pathlib import Path

import httpx
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from talent_scout import graph as graph_module
from talent_scout.analysis import BatchExtraction
from talent_scout.brief import BriefDraft

from test_graph import BANGALORE, ScriptedGemini, ad, settings
from test_market import extract


class MarketGemini(ScriptedGemini):
    def with_structured_output(self, schema, *, method):
        if schema is BatchExtraction:
            return RunnableLambda(extract)
        if schema is BriefDraft:
            return RunnableLambda(lambda messages: {
                "summary_facts": ["sample", "skills"],
                "insight_order": ["Demand", "Compensation", "Skills"],
                "suggested_title": json.loads(messages[-1].content)["suggested_title_options"][0],
                "priority_skills": ["SQL"],
            })
        return super().with_structured_output(schema, method=method)


def setup_app(monkeypatch, requirements, replies, *, empty=False):
    row = ad(title=requirements["role"], place=requirements["location"])
    gemini = MarketGemini(replies, {
        "title_variants": [requirements["role"]], "country": requirements["country"],
        "location": requirements["location"], "target_postings": 1, "max_days": 30,
    })
    build = graph_module.build_graph
    calls = []

    def response(request):
        calls.append(request)
        return httpx.Response(200, json={"results": [] if empty else [row]})

    def graph(_settings, _client, **kwargs):
        client = httpx.Client(transport=httpx.MockTransport(response))
        return build(settings(), client, gemini, **kwargs)

    monkeypatch.setattr(graph_module, "build_graph", graph)
    from talent_scout import models
    monkeypatch.setattr(models, "Settings", settings)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=20).run()
    assert not app.exception
    return app, calls


def click(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_streamlit_clear_flow_downloads_and_does_not_repeat_on_rerun(monkeypatch):
    app, calls = setup_app(monkeypatch, BANGALORE, [{"requirements": BANGALORE}, {"requirements": BANGALORE}])
    app.text_area[0].set_value("Data Analyst, Bangalore")
    click(app, "Start analysis")
    assert app.session_state.phase == "completed"
    assert app.session_state.report.run_notes.analysed_postings == 1
    assert len(app.get("download_button")) == 2
    first_thread = app.session_state.thread
    app.run()
    assert len(calls) == 1
    click(app, "New analysis")
    app.text_area[0].set_value("Data Analyst, Bangalore")
    click(app, "Start analysis")
    assert app.session_state.thread != first_thread
    assert len(calls) == 2


def test_streamlit_multiple_clarifications_resume_same_thread(monkeypatch):
    resolved = {"role": "Software Engineer", "country": "us", "location": "Texas"}
    app, calls = setup_app(monkeypatch, resolved, [
        {"requirements": {"role": "Engineer", "country": "us"}, "questions": ["Which discipline?"]},
        {"requirements": {"role": "Software Engineer", "country": "us"}, "questions": ["Which state?"]},
        {"requirements": resolved},
    ])
    app.text_area[0].set_value("Engineer, United States")
    click(app, "Start analysis")
    thread = app.session_state.thread
    checkpointed_graph = app.session_state.graph
    assert app.session_state.phase == "clarifying"
    assert not calls
    app.text_input[0].set_value("Software engineering")
    click(app, "Resume analysis")
    assert app.session_state.phase == "clarifying"
    assert app.text_input[0].label == "Which state?"
    assert app.session_state.thread == thread
    assert app.session_state.graph is checkpointed_graph
    assert not calls
    app.text_input[0].set_value("Texas")
    click(app, "Resume analysis")
    assert app.session_state.phase == "completed"
    assert app.session_state.thread == thread
    assert len(app.session_state.report.run_notes.clarifications) == 2
    assert len(calls) == 1


def test_niche_search_with_no_postings_still_offers_limited_exports(monkeypatch):
    requirements = {**BANGALORE, "role": "Cryogenic Pump Design Engineer"}
    app, calls = setup_app(monkeypatch, requirements, [{"requirements": requirements}], empty=True)
    app.text_area[0].set_value("Cryogenic Pump Design Engineer, Bangalore")
    click(app, "Start analysis")
    brief = app.session_state.report
    assert app.session_state.phase == "completed"
    assert len(calls) == 3
    assert brief.run_notes.search_retries == 2
    assert brief.run_notes.relevant_postings == brief.run_notes.analysed_postings == 0
    assert brief.recommendations.salary_band is None
    assert all(item.confidence == "Low" and item.supporting_count == 0 for item in brief.insights.findings)
    assert len(app.get("download_button")) == 2
