import os

import httpx
import pytest
from langgraph.types import Command
from pydantic import ValidationError

from talent_scout.graph import build_graph
from talent_scout.models import Settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("SCOUT_LIVE_TESTS") != "1", reason="Set SCOUT_LIVE_TESTS=1 to call the providers."),
]


@pytest.mark.parametrize("request_text, ambiguous", [("Data Analyst, Bangalore", False), ("Engineer, Texas", True)])
def test_live_retrieval(request_text, ambiguous):
    try:
        settings = Settings()
    except ValidationError:
        pytest.skip("Gemini and Adzuna credentials and model are required.")
    config = {"configurable": {"thread_id": "live-smoke"}}
    with httpx.Client() as client:
        graph = build_graph(settings, client)
        result = graph.invoke({"request": request_text}, config)
        assert not result["errors"], result["errors"]
        if ambiguous:
            assert result.get("__interrupt__")
            result = graph.invoke(Command(resume="Software Engineer in Texas, United States"), config)
        else:
            assert not result.get("__interrupt__")
    assert not result["errors"], result["errors"]
    assert result["postings"], result["run_notes"]
    assert result["search_retries"] <= 2
    assert any(posting.source_id and posting.url for posting in result["postings"])
