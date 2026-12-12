import json
from datetime import date, datetime, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from talent_scout.analysis import BatchExtraction, SkillAnalysis, analyse_batches, posting_index
from talent_scout.brief import BriefDraft, MarketBrief, build_brief, save_brief, to_json, to_markdown
from talent_scout.models import HiringRequirements, Posting
from talent_scout.statistics import aggregate, compensation_confidence, compensation_stats, confidence

from test_graph import settings


def extract(messages):
    batch = json.loads(messages[-1].content)
    return {"postings": [{"posting_id": item["posting_id"], "skills": ["SQL"]} for item in batch]}


def posting(key, *, description="SQL required.", **fields):
    return Posting(title="Data Analyst", source_id=str(key), description=description,
                   url=f"https://example.com/jobs/{key}", **fields)


def salary(key, amount, **fields):
    data = {"salary_min": amount, "salary_currency": "USD", "salary_provenance": "employer_disclosed", **fields}
    return posting(key, **data)


def test_large_batches_split_and_merge_with_global_denominator():
    rows = posting_index([posting(i) for i in range(205)])
    sizes = []

    def invoke(messages):
        result = extract(messages)
        sizes.append(len(result["postings"]))
        if len(sizes) == 6:
            for row in result["postings"]:
                row["skills"] = []
        return result

    analysis = analyse_batches(rows, SimpleNamespace(invoke=invoke), settings(analysis_batch_size=40))
    stats = aggregate(rows, analysis, "USD")
    assert sizes == [40, 40, 40, 40, 40, 5]
    assert stats.analysed == 205
    assert stats.skills[0].count == 200
    assert stats.skills[0].percent == 97.6
    assert stats.skills[0].supporting_ids[-1] == "adzuna:199"


def test_skill_aliases_normalize_and_count_once_per_posting():
    rows = posting_index([
        posting(1, description="Build with Postgres or PostgreSQL, JS and JavaScript, and K8s or Kubernetes."),
        posting(2, description="K8s required."), posting(3, description=None),
    ])
    results = {"postings": [
        {"posting_id": "adzuna:1", "skills": ["Postgres", "PostgreSQL", "JS", "JavaScript", "K8s", "Kubernetes"]},
        {"posting_id": "adzuna:2", "skills": ["K8s"]},
    ]}
    analysis = analyse_batches(rows, SimpleNamespace(invoke=lambda _: results), settings())
    stats = aggregate(rows, analysis, "USD")
    assert analysis.missing_descriptions == 1
    assert stats.analysis_percent == 66.7
    assert [(entry.label, entry.count, entry.percent) for entry in stats.skills] == [
        ("Kubernetes", 2, 100.0), ("JavaScript", 1, 50.0), ("PostgreSQL", 1, 50.0)
    ]


def test_failed_batch_retries_preserve_other_batches_and_reject_invented_evidence():
    rows = posting_index([posting(1), posting(2), posting(3)])
    attempts = []

    def invoke(messages):
        result = extract(messages)
        row = result["postings"][0]
        attempts.append(row["posting_id"])
        if row["posting_id"] == "adzuna:2":
            row["posting_id"] = "adzuna:999"
        if row["posting_id"] == "adzuna:3":
            row["skills"] = ["SQL", "Invented"]
        return BatchExtraction.model_validate(result)

    analysis = analyse_batches(rows, SimpleNamespace(invoke=invoke), settings(analysis_batch_size=1, analysis_retries=1))
    assert attempts == ["adzuna:1", "adzuna:2", "adzuna:2", "adzuna:3"]
    assert set(analysis.skills_by_posting) == {"adzuna:1", "adzuna:3"}
    assert len(analysis.failures) == 1
    assert analysis.rejected_mentions == 1
    assert analysis.skills_by_posting["adzuna:3"] == ["SQL"]
    assert aggregate(rows, analysis, None).analysis_percent == 66.7


def test_demand_recency_and_employer_counts():
    rows = posting_index([
        posting(1, company="Acme", posted_at=datetime(2026, 11, 15, tzinfo=timezone.utc)),
        posting(2, company="ACME", posted_at=datetime(2026, 11, 1)),
        posting(3, company="Beta", posted_at=datetime(2026, 12, 13)),
        posting(4),
    ])
    stats = aggregate(rows, SkillAnalysis(), "USD", today=date(2026, 12, 12))
    assert stats.recent_count == 1
    assert stats.date_distribution == {"2026-11-01": 1, "2026-11-15": 1}
    assert [(item.label, item.count) for item in stats.employers] == [("Acme", 2), ("Beta", 1)]


def test_salary_period_midpoint_and_inclusive_percentiles():
    rows = posting_index([
        salary(1, 40_000, salary_max=60_000),
        salary(2, 5000, salary_period="monthly"),
        salary(3, 50, salary_period="hourly"),
        salary(4, None, salary_max=80_000),
    ])
    pay = compensation_stats(rows, "USD")
    assert (pay.p25, pay.median, pay.p75) == (57_500, 70_000, 86_000)
    assert pay.valid_count == 4
    assert pay.disclosure_percent == 100
    assert compensation_confidence(pay, 4) == "Low"


def test_salary_excludes_invalid_incompatible_and_non_disclosed_evidence():
    rows = posting_index([
        salary(1, 60_000), salary(2, 70_000),
        posting(3), salary(4, 0), salary(5, 100, salary_max=50),
        salary(6, 100_000, salary_currency="EUR"), salary(7, 60_000, salary_period="unknown"),
        salary(8, 95_000, salary_provenance="estimated"), salary(9, 65_000, salary_provenance="unknown"),
        salary(10, 55_000, salary_invalid=True), salary(11, float("inf")),
    ])
    pay = compensation_stats(rows, "USD")
    assert pay.valid_count == 2
    assert pay.median is pay.p25 is pay.p75 is None
    assert pay.estimated_count == 1
    assert pay.disclosure_percent == 72.7
    assert pay.exclusions == {
        "missing_amount": 1, "invalid_amount": 3, "reversed_range": 1, "currency_unavailable_or_incompatible": 1,
        "unknown_period": 1, "estimated": 1, "unknown": 1,
    }
    assert compensation_stats({}, "USD").disclosure_percent is None


def test_confidence_considers_coverage_and_consistency():
    assert confidence(20, 75, 60) == "High"
    assert confidence(20, 74, 60) == "Medium"
    assert confidence(100, 99, 29) == "Low"
    dense = [salary(i, 60_000) for i in range(15)]
    assert compensation_confidence(compensation_stats(posting_index(dense), "USD"), 15) == "High"
    sparse = [*dense, *(posting(i) for i in range(15, 100))]
    assert compensation_confidence(compensation_stats(posting_index(sparse), "USD"), 100) == "Low"
    varied = [salary(i, 10_000 if i % 2 else 100_000) for i in range(20)]
    assert compensation_confidence(compensation_stats(posting_index(varied), "USD"), 20) == "Low"


def demo_brief(*, empty=False, broken=False):
    rows = posting_index([] if empty else [salary(i, 50_000 + i * 1000) for i in range(5)])
    analysis = SkillAnalysis(skills_by_posting={key: ["SQL"] for key in rows})
    stats = aggregate(rows, analysis, "USD")
    state = {
        "request": "Data Analyst, Texas", "requirements": HiringRequirements(role="Data Analyst", location="Texas", country="us"),
        "errors": [], "assumptions": [], "search_retries": 0, "run_notes": [],
    }
    choices = {
        "summary_facts": ["sample", "compensation"], "insight_order": ["Skills", "Demand", "Compensation"],
        "suggested_title": "Data Analyst", "priority_skills": ["Unverified"] if broken else ["SQL"],
    }
    return build_brief(state, rows, analysis, stats, SimpleNamespace(invoke=lambda _: choices))


def test_structured_report_rejects_invalid_sections_outlooks_and_evidence():
    brief = demo_brief()
    data = brief.model_dump()
    assert list(data) == ["summary", "insights", "recommendations", "hiring_outlook", "run_notes"]
    assert list(item.topic for item in brief.insights.findings) == ["Skills", "Demand", "Compensation"]
    with pytest.raises(ValidationError):
        MarketBrief.model_validate({**data, "extra_section": []})
    with pytest.raises(ValidationError):
        MarketBrief.model_validate({**data, "hiring_outlook": {"rating": "Easy", "reason": "Unverified"}})
    data["insights"]["findings"][0]["evidence_ids"][0] = "adzuna:fake"
    with pytest.raises(ValidationError, match="Finding evidence"):
        MarketBrief.model_validate(data)
    with pytest.raises(ValidationError):
        BriefDraft.model_validate({"summary_facts": ["sample"], "insight_order": [], "suggested_title": None})


def test_json_and_markdown_use_same_findings_salary_and_recommendations(tmp_path):
    brief = demo_brief()
    structured = to_json(brief)
    markdown = to_markdown(brief)
    assert MarketBrief.model_validate_json(structured) == brief
    assert json.loads(structured)["insights"]["statistics"]["skills"][0]["count"] == 5
    assert markdown.count("\n## ") == 4 and markdown.startswith("## Summary")
    assert "USD 52,000.00" in markdown
    assert "USD 51,000.00–53,000.00" in markdown
    assert "Priority skills · SQL" in markdown
    for finding in brief.insights.findings:
        assert f"{finding.confidence} confidence" in markdown
        assert f"{finding.supporting_count} supporting postings" in markdown
    assert "https://example.com/jobs/0" in markdown
    save_brief(brief, tmp_path)
    assert (tmp_path / "market-brief.md").read_text(encoding="utf-8") == markdown


def test_empty_and_invalid_writer_produce_evidence_limited_reports():
    assert demo_brief(empty=True).run_notes.relevant_postings == 0
    assert demo_brief(empty=True).recommendations.salary_band is None
    brief = demo_brief(broken=True)
    assert brief.recommendations.priority_skills == ["SQL"]
    assert "verified default wording" in brief.run_notes.failures[-1]
