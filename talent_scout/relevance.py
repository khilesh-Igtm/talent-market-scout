import re
import unicodedata
from collections.abc import Iterable
from urllib.parse import urlsplit

from .models import HiringRequirements, Posting, SearchPlan

SENIORITY = {
    "intern": r"intern(ship)?|trainee|placement",
    "junior": r"junior|jr|entry level|graduate|associate|level i",
    "mid": r"mid( level)?|intermediate|level ii",
    "senior": r"senior|sr|level iii",
    "lead": r"lead|principal|staff|manager",
    "executive": r"executive|director|head of|chief|vp|vice president",
}
ARRANGEMENT = {
    "remote": r"(?:fully |100% )?remote|work from home|telecommut(?:e|ing)",
    "hybrid": r"hybrid",
    "onsite": r"on[ -]?site|in[ -]office|in[ -]person",
}
LOCATION_ALIASES = {
    "in": (("bangalore", "bengaluru"), ("bombay", "mumbai"), ("madras", "chennai")),
    "us": (("texas", "tx"), ("california", "ca"), ("new york", "ny")),
}


def normalize(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return " ".join(re.findall(r"[^\W_]+", plain))


def includes(haystack: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {haystack} "


def relevant(posting: Posting, requirements: HiringRequirements, plan: SearchPlan) -> bool:
    title = normalize(posting.title)
    if not any(includes(title, normalize(variant)) for variant in plan.title_variants):
        return False
    requested_places = [normalize(part) for part in plan.location.split(",")]
    places = [normalize(value) for value in (posting.location or "", *posting.location_areas)]
    for requested in requested_places:
        aliases = next(
            (group for group in LOCATION_ALIASES.get(plan.country, ()) if requested in group),
            (requested,),
        )
        if not any(includes(place, alias) for alias in aliases for place in places):
            return False
    if requirements.seniority and not re.search(rf"\b(?:{SENIORITY[requirements.seniority]})\b", title):
        return False
    if requirements.work_arrangement:
        evidence = f"{posting.title} {posting.description or ''}".casefold()
        # Remove common negated phrases before looking for an affirmative marker.
        for pattern in ARRANGEMENT.values():
            evidence = re.sub(rf"\b(?:no|not|non[- ]|without)\s*(?:{pattern})\b", "", evidence)
        if re.search(r"\bhybrid\b", evidence):
            return requirements.work_arrangement == "hybrid"
        return bool(re.search(rf"\b(?:{ARRANGEMENT[requirements.work_arrangement]})\b", evidence))
    return True


def deduplicate(postings: Iterable[Posting]) -> list[Posting]:
    seen = set()
    unique = []
    for posting in postings:
        keys = []
        if posting.source_id:
            keys.append(("id", posting.source, posting.source_id))
        if posting.url:
            try:
                url = urlsplit(posting.url)
            except ValueError:
                pass
            else:
                if url.netloc and url.path.strip("/"):
                    keys.append(("url", url.netloc.lower(), url.path.rstrip("/")))
        company, location = normalize(posting.company or ""), normalize(posting.location or "")
        description = normalize(posting.description or "")
        if company and location and description:
            keys.append(("details", normalize(posting.title), company, location, description))
        duplicate = any(key in seen for key in keys)
        seen.update(keys)
        if not duplicate:
            unique.append(posting)
    return unique
