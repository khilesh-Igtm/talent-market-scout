from datetime import datetime
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field, SecretStr, StringConstraints, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

NonemptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CountryCode = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^[A-Za-z]{2}$")]
CurrencyCode = Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z]{3}$")]

# Adzuna market codes and their local currencies.
MARKETS = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", str_strip_whitespace=True)

    google_api_key: SecretStr = Field(min_length=1)
    gemini_model: str = Field(min_length=1)
    adzuna_app_id: SecretStr = Field(min_length=1)
    adzuna_app_key: SecretStr = Field(min_length=1)
    search_days: int = Field(30, ge=1, le=180)
    search_max_days: int = Field(90, ge=1, le=365)
    target_postings: int = Field(12, ge=1, le=100)
    adzuna_page_size: int = Field(20, ge=1, le=50)
    adzuna_max_pages: int = Field(2, ge=1, le=3)
    adzuna_timeout: float = Field(10, gt=0, le=60)
    adzuna_http_retries: int = Field(1, ge=0, le=2)
    analysis_batch_size: int = Field(16, ge=1, le=40)
    analysis_description_chars: int = Field(2500, ge=200, le=3500)
    analysis_retries: int = Field(1, ge=0, le=2)

    @field_validator("google_api_key", "adzuna_app_id", "adzuna_app_key", mode="before")
    @classmethod
    def strip_credentials(cls, value):
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def validate_search_window(self):
        if self.search_max_days < self.search_days:
            raise ValueError("SEARCH_MAX_DAYS must be at least SEARCH_DAYS")
        return self


class HiringRequirements(BaseModel):
    role: NonemptyText | None = None
    location: NonemptyText | None = None
    country: CountryCode | None = None
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "executive"] | None = None
    work_arrangement: Literal["remote", "hybrid", "onsite"] | None = None
    currency: CurrencyCode | None = None


class IntakeResult(BaseModel):
    requirements: HiringRequirements
    questions: list[NonemptyText] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    title_variants: list[NonemptyText] = Field(min_length=1, max_length=4)
    location: NonemptyText
    country: CountryCode
    max_days: int = Field(ge=1, le=365)
    target_postings: int = Field(ge=1, le=100)


class Posting(BaseModel):
    source: Literal["adzuna"] = "adzuna"
    source_id: str | None = None
    url: str | None = None
    title: NonemptyText
    description: str | None = None
    company: str | None = None
    location: str | None = None
    location_areas: list[str] = Field(default_factory=list)
    posted_at: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: CurrencyCode | None = None
    salary_provenance: Literal["employer_disclosed", "estimated", "unknown"] = "unknown"
    salary_period: Literal["annual", "monthly", "hourly", "unknown"] = "annual"
    salary_invalid: bool = False


class ScoutState(TypedDict, total=False):
    request: str
    requirements: HiringRequirements
    questions: list[str]
    answers: list[str]
    search_plan: SearchPlan
    retrieved_postings: list[Posting]
    postings: list[Posting]
    search_retries: int
    assumptions: list[str]
    errors: list[str]
    run_notes: list[str]
