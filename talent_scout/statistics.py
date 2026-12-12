import math
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from statistics import median, quantiles
from typing import Literal

from pydantic import BaseModel, Field, computed_field

from .analysis import SkillAnalysis
from .models import CurrencyCode, Posting
from .relevance import normalize

Confidence = Literal["High", "Medium", "Low"]
PERIOD_FACTORS = {"annual": 1, "monthly": 12, "hourly": 2080}
MIN_SALARY_SAMPLE = 3


class Frequency(BaseModel):
    label: str
    supporting_ids: list[str]
    percent: float | None = None

    @computed_field
    @property
    def count(self) -> int:
        return len(self.supporting_ids)


class Compensation(BaseModel):
    currency: CurrencyCode | None
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    supporting_ids: list[str]
    disclosed_count: int
    disclosure_percent: float | None
    estimated_count: int
    exclusions: dict[str, int]

    @computed_field
    @property
    def valid_count(self) -> int:
        return len(self.supporting_ids)


class MarketStatistics(BaseModel):
    collected: int
    analysed: int
    analysis_percent: float | None
    as_of: date
    recent_count: int
    date_distribution: dict[str, int]
    employers: list[Frequency]
    skills: list[Frequency]
    compensation: Compensation
    dated_ids: list[str]
    employer_count: int
    employer_label_count: int
    analysed_ids: list[str] = Field(default_factory=list)


def percentage(count: int, total: int) -> float | None:
    return round(100 * count / total, 1) if total else None


def confidence(count: int, coverage: float, consistency: float) -> Confidence:
    if count >= 20 and coverage >= 75 and consistency >= 60:
        return "High"
    if count >= 5 and coverage >= 40 and consistency >= 30:
        return "Medium"
    return "Low"


def compensation_confidence(compensation: Compensation, collected: int) -> Confidence:
    valid_coverage = percentage(compensation.valid_count, collected) or 0
    disclosure = compensation.disclosure_percent or 0
    if compensation.p25 is None or compensation.p75 is None:
        return "Low"
    spread = compensation.p75 / compensation.p25
    if compensation.valid_count >= 15 and disclosure >= 50 and valid_coverage >= 40 and spread <= 1.75:
        return "High"
    if compensation.valid_count >= 5 and disclosure >= 25 and valid_coverage >= 20 and spread <= 2.5:
        return "Medium"
    return "Low"


def compensation_stats(postings: dict[str, Posting], currency: str | None) -> Compensation:
    exclusions: Counter[str] = Counter()
    annual_values = {}
    disclosed = estimated = 0
    for key, posting in postings.items():
        if posting.salary_provenance == "employer_disclosed":
            disclosed += 1
        elif posting.salary_provenance == "estimated":
            estimated += 1
        bounds = [value for value in (posting.salary_min, posting.salary_max) if value is not None]
        if posting.salary_invalid or any(not math.isfinite(value) or value <= 0 for value in bounds):
            exclusions["invalid_amount"] += 1
        elif len(bounds) == 2 and bounds[0] > bounds[1]:
            exclusions["reversed_range"] += 1
        elif not bounds:
            exclusions["missing_amount"] += 1
        elif posting.salary_provenance != "employer_disclosed":
            exclusions[posting.salary_provenance] += 1
        elif not currency or posting.salary_currency != currency:
            exclusions["currency_unavailable_or_incompatible"] += 1
        elif posting.salary_period not in PERIOD_FACTORS:
            exclusions["unknown_period"] += 1
        else:
            annual = (sum(value / len(bounds) for value in bounds) * PERIOD_FACTORS[posting.salary_period])
            if math.isfinite(annual) and annual >= 0.01:
                annual_values[key] = annual
            else:
                exclusions["invalid_amount"] += 1
    result = Compensation(
        currency=currency, supporting_ids=list(annual_values), disclosed_count=disclosed,
        disclosure_percent=percentage(disclosed, len(postings)), estimated_count=estimated,
        exclusions=dict(sorted(exclusions.items())),
    )
    if len(annual_values) >= MIN_SALARY_SAMPLE:
        values = list(annual_values.values())
        lower, _, upper = quantiles(values, n=4, method="inclusive")
        result.median, result.p25, result.p75 = round(median(values), 2), round(lower, 2), round(upper, 2)
    return result


def aggregate(
    postings: dict[str, Posting], analysis: SkillAnalysis, currency: str | None, *, today: date | None = None,
) -> MarketStatistics:
    today = today or datetime.now(UTC).date()
    dates: Counter[str] = Counter()
    dated = []
    recent = 0
    employers = defaultdict(list)
    employer_names = {}
    for key, posting in postings.items():
        if posting.posted_at:
            timestamp = posting.posted_at
            day = (timestamp.astimezone(UTC) if timestamp.tzinfo else timestamp).date()
            if day <= today:
                dated.append(key)
                dates[day.isoformat()] += 1
                recent += (today - day).days < 30
        company = normalize(posting.company or "")
        if company:
            employers[company].append(key)
            employer_names.setdefault(company, posting.company)
    skills = defaultdict(list)
    analysed_ids = [key for key in postings if key in analysis.skills_by_posting]
    for key in analysed_ids:
        for skill in set(analysis.skills_by_posting[key]):
            skills[skill].append(key)
    return MarketStatistics(
        collected=len(postings), analysed=len(analysed_ids), analysis_percent=percentage(len(analysed_ids), len(postings)),
        as_of=today, date_distribution=dict(sorted(dates.items())), recent_count=recent, dated_ids=dated,
        employer_count=len(employers), employer_label_count=sum(map(len, employers.values())),
        employers=[
            Frequency(label=employer_names[name], supporting_ids=ids)
            for name, ids in sorted(employers.items(), key=lambda pair: (-len(pair[1]), pair[0]))[:10]
        ],
        skills=[
            Frequency(label=name, supporting_ids=ids, percent=percentage(len(ids), len(analysed_ids)))
            for name, ids in sorted(skills.items(), key=lambda pair: (-len(pair[1]), pair[0].casefold()))
        ],
        compensation=compensation_stats(postings, currency), analysed_ids=analysed_ids,
    )
