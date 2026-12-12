from datetime import datetime
from time import sleep
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, FiniteFloat, TypeAdapter, ValidationError

from .models import MARKETS, Posting, Settings

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RETRYABLE_STATUSES = {408, 429, 500, 502, 503, 504}
POSTED_AT = TypeAdapter(datetime)
SALARY = TypeAdapter(FiniteFloat)


class SearchBatch(BaseModel):
    postings: list[Posting]
    errors: list[str]
    run_notes: list[str]
    pages_received: int


def clean_text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def optional_value(adapter: TypeAdapter, value: object):
    if value is not None and not isinstance(value, bool):
        try:
            return adapter.validate_python(value)
        except ValidationError:
            pass
    return None


def evidence_url(value: object, credentials: tuple[str, ...]) -> str | None:
    url = clean_text(value)
    if not url:
        return None
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        return None
    if any(secret in urlunsplit(parsed._replace(query="")) for secret in credentials):
        return None
    query = parse_qsl(parsed.query, keep_blank_values=True)
    public_query = [
        (name, value) for name, value in query
        if name.casefold() not in {"app_id", "app_key"}
        and not any(secret in name or secret in value for secret in credentials)
    ]
    return urlunsplit(parsed._replace(query=urlencode(public_query))) if public_query != query else url


def normalize_posting(raw: object, country: str, *, credentials: tuple[str, ...] = ()) -> Posting | None:
    if not isinstance(raw, dict) or not (title := clean_text(raw.get("title"))):
        return None
    location = raw.get("location")
    location = location if isinstance(location, dict) else {}
    company = raw.get("company")
    areas = location.get("area")
    source_id = raw.get("id")
    if type(source_id) is int:
        source_id = str(source_id)
    salary_min = optional_value(SALARY, raw.get("salary_min"))
    salary_max = optional_value(SALARY, raw.get("salary_max"))
    has_salary = salary_min is not None or salary_max is not None
    raw_period = clean_text(raw.get("salary_period"))
    salary_period = {
        "annual": "annual", "year": "annual", "yearly": "annual",
        "monthly": "monthly", "month": "monthly", "hourly": "hourly", "hour": "hourly",
    }.get(raw_period.casefold(), "unknown") if raw_period else "annual"
    flag = raw.get("salary_is_predicted")
    provenance = "unknown"
    if has_salary and flag in (1, "1"):
        provenance = "estimated"
    elif has_salary and flag in (0, "0"):
        provenance = "employer_disclosed"
    return Posting(
        source_id=clean_text(source_id),
        url=evidence_url(raw.get("redirect_url"), credentials),
        title=title,
        description=clean_text(raw.get("description")),
        company=clean_text(company.get("display_name")) if isinstance(company, dict) else None,
        location=clean_text(location.get("display_name")),
        location_areas=[text for area in areas if (text := clean_text(area))] if isinstance(areas, list) else [],
        posted_at=optional_value(POSTED_AT, raw.get("created")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=MARKETS[country] if has_salary else None,
        salary_provenance=provenance,
        salary_period=salary_period,
        salary_invalid=(
            (raw.get("salary_min") is not None and salary_min is None)
            or (raw.get("salary_max") is not None and salary_max is None)
        ),
    )


def fetch_page(client: httpx.Client, settings: Settings, url: str, params: dict) -> tuple[list | None, str | None]:
    for attempt in range(settings.adzuna_http_retries + 1):
        wait = 0.25 * 2**attempt
        try:
            response = client.get(url, params=params, timeout=settings.adzuna_timeout)
        except httpx.RequestError as exc:
            problem = "Adzuna request timed out" if isinstance(exc, httpx.TimeoutException) else "Adzuna connection failed"
        else:
            status = response.status_code
            if response.is_success:
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                if isinstance(payload, dict) and isinstance(payload.get("results"), list):
                    return payload["results"], None
                return None, "Adzuna returned an invalid search response"
            problem = f"Adzuna returned HTTP {status}"
            if status == 429:
                problem += " (rate limit)"
            if status in {401, 403, 410}:
                problem += " (check Adzuna credentials and API access)"
            if status in {400, 404}:
                problem += " (check the market and location)"
            if status not in RETRYABLE_STATUSES:
                return None, problem
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                # A long cooldown or HTTP-date is reported rather than blocking the CLI.
                if not retry_after.isdecimal() or len(retry_after) > 2 or int(retry_after) > 5:
                    return None, problem + " with a Retry-After header"
                wait = max(wait, int(retry_after))
        if attempt < settings.adzuna_http_retries:
            sleep(wait)
    return None, problem


def make_jobs_tool(client: httpx.Client, settings: Settings):
    app_id = settings.adzuna_app_id.get_secret_value()
    app_key = settings.adzuna_app_key.get_secret_value()

    @tool
    def search_adzuna_jobs(titles: list[str], location: str, country: str, max_days: int) -> SearchBatch:
        """Search Adzuna for the approved job titles, location, country code and lookback in days."""
        batch = SearchBatch(postings=[], errors=[], run_notes=[], pages_received=0)
        if country not in MARKETS:
            batch.errors.append(f"Adzuna does not support the country code {country}.")
            return batch
        skipped = 0
        for title in titles:
            params = {
                "app_id": app_id,
                "app_key": app_key,
                "title_only": title,
                "where": location,
                "max_days_old": max_days,
                "results_per_page": settings.adzuna_page_size,
                "sort_by": "date",
            }
            for page in range(1, settings.adzuna_max_pages + 1):
                rows, error = fetch_page(client, settings, f"{BASE_URL}/{country}/search/{page}", params)
                if rows is None:
                    batch.errors.append(f"{error} for {title} (page {page}).")
                    # Stop this batch after an upstream error and retain any completed pages.
                    break
                batch.pages_received += 1
                for row in rows:
                    posting = normalize_posting(row, country, credentials=(app_id, app_key))
                    if posting is None:
                        skipped += 1
                    else:
                        batch.postings.append(posting)
                if len(rows) < settings.adzuna_page_size:
                    break
            if batch.errors:
                break
        if skipped:
            batch.run_notes.append(f"Skipped {skipped} Adzuna rows without usable titles.")
        return batch

    return search_adzuna_jobs

