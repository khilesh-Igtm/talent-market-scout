import argparse
import json
import sys
from uuid import uuid4

from httpx import Client
from langgraph.types import Command
from pydantic import ValidationError

from .graph import build_graph
from .models import Settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Adzuna postings for a hiring request.")
    parser.add_argument("request", help="A hiring request with the role and location")
    args = parser.parse_args()
    try:
        settings = Settings()
    except ValidationError as exc:
        # Keep raw environment values out of diagnostic output.
        for error in exc.errors(include_input=False, include_url=False):
            field = ".".join(map(str, error["loc"])).upper() or "SETTINGS"
            print(f"{field}: {error['msg']}", file=sys.stderr)
        return 2
    config = {"configurable": {"thread_id": str(uuid4())}}
    with Client() as client:
        graph = build_graph(settings, client)
        result = graph.invoke({"request": args.request}, config)
        if paused := result.get("__interrupt__"):
            answers = []
            try:
                for question in paused[0].value["questions"]:
                    print(question, file=sys.stderr, flush=True)
                    answers.append(input())
            except (EOFError, KeyboardInterrupt):
                print("Clarification cancelled.", file=sys.stderr)
                return 2
            result = graph.invoke(Command(resume=answers), config)
    report = {
        field: result[field]
        for field in ("request", "questions", "answers", "search_retries", "assumptions", "errors", "run_notes")
    }
    report["requirements"] = result["requirements"].model_dump(mode="json")
    plan = result.get("search_plan")
    report["search_plan"] = plan.model_dump(mode="json") if plan else None
    report["postings"] = [posting.model_dump(mode="json") for posting in result["postings"]]
    print(json.dumps(report, indent=2))
    return 2 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
