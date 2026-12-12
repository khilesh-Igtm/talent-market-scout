import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

from httpx import Client
from langgraph.types import Command
from pydantic import ValidationError

from .graph import build_graph
from .brief import save_brief, to_json
from .models import Settings


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect Adzuna postings for a hiring request.")
    parser.add_argument("request", help="A hiring request with the role and location")
    parser.add_argument("--brief-dir", type=Path, help="Generate the market brief and save JSON and Markdown in this directory")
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
        graph = build_graph(settings, client, market_brief=True) if args.brief_dir else build_graph(settings, client)
        result = graph.invoke({"request": args.request}, config)
        while paused := result.get("__interrupt__"):
            answers = []
            try:
                for question in paused[0].value["questions"]:
                    print(question, file=sys.stderr, flush=True)
                    answers.append(input())
            except (EOFError, KeyboardInterrupt):
                print("Clarification cancelled.", file=sys.stderr)
                return 2
            result = graph.invoke(Command(resume=answers), config)
    if args.brief_dir:
        brief = result["report"]
        try:
            save_brief(brief, args.brief_dir)
        except OSError as exc:
            print(f"Could not save the brief ({type(exc).__name__}).", file=sys.stderr)
            return 2
        print(to_json(brief))
        return 2 if result["errors"] else 0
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
