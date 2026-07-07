"""Command line entrypoint for the core research agent."""

from __future__ import annotations

import argparse
import sys

import weave

from research_agent.agent import build_research_agent
from research_agent.clients import ClaudeClient, TavilySearchClient
from research_agent.config import ConfigurationError, Settings
from research_agent.models import ResearchReport


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="Run the Weave 101 Claude + Tavily research agent.",
    )
    parser.add_argument("question", nargs="+", help="Research question to answer.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full ResearchReport as JSON.",
    )
    parser.add_argument(
        "--agent-ui",
        action="store_true",
        help="Also log this run with Weave Agents UI conversation, LLM, and tool spans.",
    )
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    try:
        settings = Settings.from_env()
    except ConfigurationError as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    weave.init(settings.weave_project_path)

    llm = ClaudeClient(
        api_key=settings.anthropic_api_key,
        model=settings.anthropic_model,
        trace_agent_spans=args.agent_ui,
    )
    search_client = TavilySearchClient(
        api_key=settings.tavily_api_key,
        default_max_results=settings.max_search_results,
        trace_agent_spans=args.agent_ui,
    )
    agent = build_research_agent(
        llm=llm,
        search_client=search_client,
        max_research_rounds=settings.max_research_rounds,
        max_search_results=settings.max_search_results,
        max_sources_for_answer=settings.max_sources_for_answer,
    )

    report = agent.run(
        question,
        use_agent_ui=args.agent_ui,
        agent_name=settings.weave_agent_name,
        model=settings.anthropic_model,
    )
    if args.json:
        print(_report_json(report))
    else:
        _print_report(report)
    return 0


def _print_report(report: ResearchReport) -> None:
    print(report.answer)
    print("\nSources")
    for source in report.sources:
        print(f"[{source.source_id}] {source.title} - {source.url}")

    print("\nResearch queries")
    for query in report.search_queries:
        print(f"- {query}")

    print("\nQuality check")
    print(f"passed: {report.quality_check.passed}")
    if report.quality_check.warnings:
        for warning in report.quality_check.warnings:
            print(f"- {warning}")


def _report_json(report: ResearchReport) -> str:
    if hasattr(report, "model_dump_json"):
        return report.model_dump_json(indent=2)
    return report.json(indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
