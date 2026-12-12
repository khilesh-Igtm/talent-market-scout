import json
from collections import deque

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from talent_scout import __main__ as cli
from talent_scout import adzuna
from talent_scout.graph import build_graph
from talent_scout.models import IntakeResult, SearchPlan, Settings

BANGALORE = {"role": "Data Analyst", "location": "Bangalore", "country": "in"}
TEXAS = {"role": "Engineer", "location": "Texas", "country": "us"}


class ScriptedGemini:
    def __init__(self, intake, plan, *, tool_override=None):
        self.intake = deque(intake)
        self.plan = plan
        self.tool_override = tool_override
        self.tool_invocations = 0

    def with_structured_output(self, schema, *, method):
        assert method == "json_schema"
        if schema is IntakeResult:
            return RunnableLambda(lambda _: IntakeResult.model_validate(self.intake.popleft()))
        assert schema is SearchPlan
        return RunnableLambda(lambda _: SearchPlan.model_validate(self.plan))

    def bind_tools(self, tools, *, tool_choice):
        assert [tool.name for tool in tools] == [tool_choice] == ["search_adzuna_jobs"]

        def tool_response(messages):
            self.tool_invocations += 1
            plan = SearchPlan.model_validate_json(messages[-1].content)
            args = {
                "titles": plan.title_variants, "location": plan.location,
                "country": plan.country, "max_days": plan.max_days,
            }
            args.update(self.tool_override or {})
            return AIMessage(content="", tool_calls=[{"name": tool_choice, "args": args, "id": "search"}])

        return RunnableLambda(tool_response)


def settings(**overrides):
    return Settings(_env_file=None, **{
        "google_api_key": "test-google", "gemini_model": "gemini-3.8-flash",
        "adzuna_app_id": "test-id", "adzuna_app_key": "test-key", "target_postings": 1,
        "adzuna_http_retries": 0, **overrides,
    })


def model(requirements=BANGALORE, *, replies=None, tool_override=None):
    return ScriptedGemini(
        replies or [{"requirements": requirements}],
        {"title_variants": [requirements["role"]], "country": requirements["country"],
         "location": requirements["location"], "target_postings": 1, "max_days": 30},
        tool_override=tool_override,
    )


def config(thread="test"):
    return {"configurable": {"thread_id": thread}}


def ad(job_id="1", title="Senior Data Analyst", place="Bengaluru", **fields):
    return {
        "id": job_id, "title": title, "description": "SQL and Python skills required.",
        "location": {"display_name": place}, "company": {"display_name": "Example"},
        "created": "2026-12-01T10:00:00Z", **fields,
    }


def test_clear_request_uses_gemini_call_and_pages_adzuna():
    calls = []

    def respond(request):
        calls.append(request)
        rows = (
            [ad("1", place="Mumbai")]
            if request.url.path.endswith("/1")
            else [ad("2", salary_min=100_000, salary_is_predicted="1", redirect_url="https://www.adzuna.in/ad/2")]
        )
        return httpx.Response(200, json={"results": rows})

    gemini = model({**BANGALORE, "country": "IN", "currency": "inr"})
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = build_graph(settings(adzuna_page_size=1), client, gemini).invoke(
            {"request": "Data Analyst, Bangalore"}, config()
        )
    assert "__interrupt__" not in result
    assert [call.url.path for call in calls] == ["/v1/api/jobs/in/search/1", "/v1/api/jobs/in/search/2"]
    assert calls[0].url.params["where"] == "Bangalore"
    assert calls[0].url.params["title_only"] == "Data Analyst"
    assert calls[0].url.params["max_days_old"] == "30"
    assert gemini.tool_invocations == 1
    assert result["search_retries"] == 0
    assert result["requirements"].currency == "INR"
    assert len(result["postings"]) == 1
    posting = result["postings"][0]
    assert (posting.source_id, posting.salary_min, posting.salary_currency, posting.salary_provenance) == (
        "2", 100_000, "INR", "estimated"
    )
    assert posting.posted_at.year == 2026
    assert posting.url == "https://www.adzuna.in/ad/2"


def test_ambiguous_request_resumes_only_on_same_thread():
    calls = []
    software = {"role": "Software Engineer", "country": "us", "location": "Texas"}
    gemini = model(software, replies=[
        {"requirements": TEXAS, "questions": ["What engineering discipline?"]},
        {"requirements": {**software, "location": "California"}},
    ])

    def respond(request):
        calls.append(request)
        rows = [
            ad(title="Software Engineer", place="Austin", location={"display_name": "Austin", "area": ["Texas"]}),
            ad("2", title="Civil Engineer", place="Texas"),
        ]
        return httpx.Response(200, json={"results": rows})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        graph = build_graph(settings(), client, gemini)
        paused = graph.invoke({"request": "Engineer, Texas"}, config())
        assert paused["__interrupt__"][0].value == {"questions": ["What engineering discipline?"]}
        assert graph.get_state(config()).values["request"] == "Engineer, Texas"
        assert graph.get_state(config("another-thread")).values == {}
        assert not calls
        resumed = graph.invoke(Command(resume=["Software engineering"]), config())
    assert resumed["answers"] == ["Software engineering"]
    assert resumed["requirements"].model_dump(exclude_none=True) == software
    assert [posting.title for posting in resumed["postings"]] == ["Software Engineer"]
    assert len(calls) == 1
    assert calls[0].url.params["where"] == "Texas"


@pytest.mark.parametrize("reply", ["Anything", "", "I like problem solving"])
def test_vague_answer_ends_cleanly(reply):
    gemini = model(TEXAS, replies=[{"requirements": TEXAS}, {"requirements": TEXAS}])
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected HTTP request"))) as client:
        graph = build_graph(settings(), client, gemini)
        assert graph.invoke({"request": "Engineer, Texas"}, config())["__interrupt__"]
        result = graph.invoke(Command(resume=reply), config())
    assert "__interrupt__" not in result
    assert "Clarification did not establish" in result["errors"][0]
    assert not result["postings"]
    assert gemini.tool_invocations == 0


def test_broadening_preserves_constraints_merges_duplicates_and_stops_at_two_retries():
    queries = []

    def respond(request):
        queries.append(request.url.params)
        rows = [ad("1"), ad("1", description="Same ID with edited text"), ad(None), ad("3", place="Mumbai")]
        if len(queries) == 2:
            rows.append(ad("4", title="Junior Data Analyst", company={"display_name": "Another"}))
            rows.append(ad("5", title="Senior Data Analyst", company={"display_name": "Another"}))
        return httpx.Response(200, json={"results": rows})

    hiring = {**BANGALORE, "seniority": "senior"}
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = build_graph(settings(target_postings=3), client, model(hiring)).invoke(
            {"request": "Senior Data Analyst, Bangalore"}, config()
        )
    assert result["search_retries"] == 2
    assert [params["max_days_old"] for params in queries] == ["30", "60", "90"]
    assert all(params["where"] == "Bangalore" for params in queries)
    assert [posting.source_id for posting in result["postings"]] == ["1", "5"]
    assert "Returned 2 of 3" in result["run_notes"][-1]


def test_model_call_cannot_change_search_scope():
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected HTTP request"))) as client:
        result = build_graph(settings(), client, model(tool_override={"location": "Mumbai"})).invoke(
            {"request": "Data Analyst, Bangalore"}, config()
        )
    assert "within the approved plan" in result["errors"][0]
    assert result["search_retries"] == 0


def test_unsupported_country_exits_before_tool_call():
    hiring = {"role": "Data Analyst", "location": "Tokyo", "country": "jp"}
    gemini = model(hiring)
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail("Unexpected HTTP request"))) as client:
        result = build_graph(settings(), client, gemini).invoke({"request": "Data Analyst, Tokyo"}, config())
    assert "country code jp" in result["errors"][0]
    assert gemini.tool_invocations == 0


def test_missing_or_malformed_posting_fields():
    rows = [
        {"title": "Data Analyst", "location": {"area": [None, "Bengaluru"]}, "company": [],
         "created": "invalid", "salary_min": "unknown", "salary_max": "NaN"},
        {"id": "no-title"}, None,
    ]
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"results": rows}))) as client:
        result = build_graph(settings(), client, model()).invoke({"request": "Data Analyst, Bangalore"}, config())
    posting, = result["postings"]
    assert posting.source_id is posting.company is posting.posted_at is posting.salary_max is None
    assert posting.salary_provenance == "unknown"
    assert any("Skipped 2" in note for note in result["run_notes"])


def test_evidence_url_excludes_api_credentials_returned_by_adzuna():
    url = "https://www.adzuna.in/details/2?v=job-token&utm_source=test-id&app_key=test-key&utm_medium=api"
    with httpx.Client(transport=httpx.MockTransport(
        lambda _: httpx.Response(200, json={"results": [ad("2", redirect_url=url)]})
    )) as client:
        result = build_graph(settings(), client, model()).invoke({"request": "Data Analyst, Bangalore"}, config())
    posting, = result["postings"]
    assert posting.url == "https://www.adzuna.in/details/2?v=job-token&utm_medium=api"


@pytest.mark.parametrize(
    ("failure", "expected", "attempts"),
    [(401, "HTTP 401", 1), (429, "rate limit", 2), ("timeout", "timed out", 2), (200, "invalid search response", 1)],
)
def test_api_retry_is_separate_from_graph_broadening(monkeypatch, failure, expected, attempts):
    monkeypatch.setattr(adzuna, "sleep", lambda _: None)
    observed = []

    def respond(request):
        observed.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(failure, json={"unexpected": []}, headers={"Retry-After": "0"})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = build_graph(settings(adzuna_http_retries=1), client, model()).invoke(
            {"request": "Data Analyst, Bangalore"}, config()
        )
    assert expected in result["errors"][0]
    assert "test-key" not in str(result["errors"])
    assert len(observed) == attempts
    assert result["search_retries"] == 0


def test_api_failure_keeps_evidence_from_completed_pages():
    def respond(request):
        if request.url.path.endswith("/1"):
            return httpx.Response(200, json={"results": [ad(salary_min=10, salary_is_predicted=0)]})
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = build_graph(settings(adzuna_page_size=1, target_postings=2), client, model()).invoke(
            {"request": "Data Analyst, Bangalore"}, config()
        )
    assert result["postings"][0].salary_provenance == "employer_disclosed"
    assert "HTTP 503" in result["errors"][0]
    assert result["search_retries"] == 0


def test_cli_reads_clarification_and_prints_json(monkeypatch, capsys):
    software = {"role": "Software Engineer", "location": "Texas", "country": "us"}
    gemini = model(software, replies=[
        {"requirements": TEXAS, "questions": ["Which kind of engineer?"]},
        {"requirements": software},
    ])
    rows = [ad(title="Software Engineer", place="Texas")]
    monkeypatch.setattr(cli, "Settings", settings)
    monkeypatch.setattr(cli, "build_graph", lambda opts, client: build_graph(opts, client, gemini))
    monkeypatch.setattr(cli.sys, "argv", ["talent_scout", "Engineer, Texas"])
    monkeypatch.setattr("builtins.input", lambda: "Software engineering")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"results": rows}))
    monkeypatch.setattr(cli, "Client", lambda: httpx.Client(transport=transport))
    assert cli.main() == 0
    captured = capsys.readouterr()
    assert "Which kind of engineer?" in captured.err
    assert json.loads(captured.out)["postings"][0]["title"] == "Software Engineer"
