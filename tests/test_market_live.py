import os
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from talent_scout.models import Settings

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.getenv("SCOUT_LIVE_TESTS") != "1", reason="Set SCOUT_LIVE_TESTS=1 to call the providers."),
]


@pytest.mark.parametrize("request_text, ambiguous", [("Data Analyst, Bangalore", False), ("Engineer, Texas", True)])
def test_live_streamlit_market_brief(request_text, ambiguous):
    try:
        Settings()
    except ValidationError:
        pytest.skip("Configure Gemini and Adzuna credentials to run live tests.")
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=180).run()
    app.text_area[0].set_value(request_text)
    app.button[0].click().run()
    assert not app.exception
    if ambiguous:
        assert app.session_state.phase == "clarifying", app.session_state.phase
        thread = app.session_state.thread
        for _ in range(3):
            if app.session_state.phase != "clarifying":
                break
            for answer in app.text_input:
                answer.set_value("Software Engineer in Texas, United States")
            next(button for button in app.button if button.label == "Resume analysis").click().run()
            assert app.session_state.thread == thread
    assert not app.exception
    assert app.session_state.phase == "completed"
    brief = app.session_state.report
    assert not brief.run_notes.failures, brief.run_notes.failures
    assert brief.run_notes.relevant_postings > 0
    assert brief.run_notes.analysed_postings > 0
    assert any(reference.source_id and reference.url for reference in brief.run_notes.evidence)
    assert len(app.get("download_button")) == 2
