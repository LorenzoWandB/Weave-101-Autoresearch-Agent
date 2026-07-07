"""Explicit OOP research loop with Weave ops around each step."""

from __future__ import annotations

import json
import re

import weave
from weave.conversation import Message

from research_agent.clients import ClaudeClient, TavilySearchClient
from research_agent.models import (
    Evidence,
    QualityCheck,
    ResearchPlan,
    ResearchReport,
    SearchResult,
)


class ResearchPlanner:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def __repr__(self) -> str:
        return "ResearchPlanner()"

    def __getstate__(self) -> dict[str, str]:
        return {"component": "ResearchPlanner"}

    @weave.op()
    def plan_research(self, question: str) -> ResearchPlan:
        system = (
            "You plan web research. Return only JSON with keys: "
            "rationale (string), queries (array of 2-4 focused search queries)."
        )
        prompt = (
            "Create a focused web research plan for this question.\n\n"
            f"Question: {question}\n\n"
            "Prefer queries that can find primary sources, docs, or reputable analysis."
        )
        raw = self.llm.complete(
            [{"role": "user", "content": prompt}],
            system=system,
            temperature=0.1,
            max_tokens=700,
        )
        data = _parse_json_object(raw)
        queries = _clean_queries(data.get("queries"), fallback=question, limit=4)
        return ResearchPlan(
            rationale=str(data.get("rationale") or "Initial research plan."),
            queries=queries,
            needs_more_research=True,
        )

    @weave.op()
    def reason_about_gaps(
        self,
        question: str,
        evidence: list[Evidence],
        completed_queries: list[str],
        round_number: int,
    ) -> ResearchPlan:
        system = (
            "You decide whether more web research is needed. Return only JSON with keys: "
            "needs_more_research (boolean), rationale (string), queries (array of 0-3 strings)."
        )
        prompt = (
            f"Question: {question}\n\n"
            f"Completed search queries: {completed_queries}\n\n"
            "Evidence found so far:\n"
            f"{_format_evidence(evidence, max_chars_per_source=500)}\n\n"
            f"This was research round {round_number}. "
            "Ask for more research only if there is a clear evidence gap."
        )
        raw = self.llm.complete(
            [{"role": "user", "content": prompt}],
            system=system,
            temperature=0.1,
            max_tokens=700,
        )
        data = _parse_json_object(raw)
        needs_more = bool(data.get("needs_more_research", False))
        queries = _clean_queries(data.get("queries"), fallback=question, limit=3)
        if not needs_more:
            queries = []
        return ResearchPlan(
            rationale=str(data.get("rationale") or "No additional research needed."),
            queries=queries,
            needs_more_research=needs_more,
        )


class EvidenceReader:
    def __init__(self, search_client: TavilySearchClient, max_sources: int) -> None:
        self.search_client = search_client
        self.max_sources = max_sources

    def __repr__(self) -> str:
        return f"EvidenceReader(max_sources={self.max_sources})"

    def __getstate__(self) -> dict[str, int]:
        return {"max_sources": self.max_sources}

    @weave.op()
    def read_evidence(self, search_results: list[SearchResult]) -> list[Evidence]:
        unique_results = _dedupe_search_results(search_results)
        urls = [result.url for result in unique_results[: self.max_sources]]
        extracted = self.search_client.extract(urls)

        evidence: list[Evidence] = []
        for result in unique_results[: self.max_sources]:
            content = extracted.get(result.url) or result.snippet
            content = _squash_whitespace(content)
            if not content:
                continue
            evidence.append(
                Evidence(
                    source_id=len(evidence) + 1,
                    title=result.title,
                    url=result.url,
                    content=content[:4000],
                    score=result.score,
                )
            )
        return evidence


class AnswerSynthesizer:
    def __init__(self, llm: ClaudeClient) -> None:
        self.llm = llm

    def __repr__(self) -> str:
        return "AnswerSynthesizer()"

    def __getstate__(self) -> dict[str, str]:
        return {"component": "AnswerSynthesizer"}

    @weave.op()
    def answer(self, question: str, evidence: list[Evidence]) -> str:
        if not evidence:
            return (
                "I could not find enough reliable source evidence to answer this confidently. "
                "Try a narrower question or check whether the search/API configuration is working."
            )

        system = (
            "You are a careful research assistant. Answer only from the provided sources. "
            "Use inline citations like [1] that match source IDs. If evidence is weak, say so."
        )
        prompt = (
            f"Question: {question}\n\n"
            "Sources:\n"
            f"{_format_evidence(evidence, max_chars_per_source=1200)}\n\n"
            "Write a concise answer with inline citations. End with a short 'Sources' list."
        )
        return self.llm.complete(
            [{"role": "user", "content": prompt}],
            system=system,
            temperature=0.2,
            max_tokens=1400,
        )


class QualityChecker:
    def __repr__(self) -> str:
        return "QualityChecker()"

    def __getstate__(self) -> dict[str, str]:
        return {"component": "QualityChecker"}

    @weave.op()
    def check_answer(self, answer: str, sources: list[Evidence]) -> QualityCheck:
        source_ids = {source.source_id for source in sources}
        citation_ids = {int(value) for value in re.findall(r"\[(\d+)\]", answer)}
        missing = sorted(citation_ids - source_ids)

        warnings: list[str] = []
        if sources and not citation_ids:
            warnings.append("Answer has sources available but no inline citations.")
        if missing:
            warnings.append(f"Answer cites unknown source IDs: {missing}.")
        if len(answer.strip()) < 80:
            warnings.append("Answer is very short; inspect for low-effort output.")

        passed = not missing and (bool(citation_ids) or not sources)
        return QualityCheck(
            passed=passed,
            has_citations=bool(citation_ids),
            missing_citation_ids=missing,
            warnings=warnings,
        )


class ResearchAgent:
    def __init__(
        self,
        planner: ResearchPlanner,
        search_client: TavilySearchClient,
        reader: EvidenceReader,
        synthesizer: AnswerSynthesizer,
        quality_checker: QualityChecker,
        *,
        max_research_rounds: int = 2,
        max_search_results: int = 5,
        max_sources_for_answer: int = 8,
    ) -> None:
        self.planner = planner
        self.search_client = search_client
        self.reader = reader
        self.synthesizer = synthesizer
        self.quality_checker = quality_checker
        self.max_research_rounds = max_research_rounds
        self.max_search_results = max_search_results
        self.max_sources_for_answer = max_sources_for_answer

    def __repr__(self) -> str:
        return (
            "ResearchAgent("
            f"max_research_rounds={self.max_research_rounds}, "
            f"max_search_results={self.max_search_results})"
        )

    def __getstate__(self) -> dict[str, int]:
        return {
            "max_research_rounds": self.max_research_rounds,
            "max_search_results": self.max_search_results,
            "max_sources_for_answer": self.max_sources_for_answer,
        }

    @weave.op()
    def run(
        self,
        question: str,
        *,
        use_agent_ui: bool = False,
        agent_name: str = "weave-101-autoresearch-agent",
        model: str = "",
    ) -> ResearchReport:
        if use_agent_ui:
            return self._run_with_agent_ui(
                question,
                agent_name=agent_name,
                model=model,
            )
        return self._run_loop(question)

    def _run_with_agent_ui(
        self,
        question: str,
        *,
        agent_name: str,
        model: str,
    ) -> ResearchReport:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        with weave.start_conversation(
            agent_name=agent_name,
            model=model,
            conversation_name=_conversation_name(question),
        ) as conversation:
            with conversation.start_turn(
                user_message=question,
                model=model,
                agent_name=agent_name,
            ) as turn:
                report = self._run_loop(question)
                turn.record(
                    messages=[
                        Message(role="user", content=question),
                        Message(role="assistant", content=report.answer),
                    ],
                    agent_name=agent_name,
                    model=model,
                )
                return report

    def _run_loop(self, question: str) -> ResearchReport:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        plan = self.planner.plan_research(question)
        pending_queries = plan.queries
        completed_queries: list[str] = []
        research_notes = [plan.rationale]
        evidence: list[Evidence] = []

        for round_number in range(1, self.max_research_rounds + 1):
            round_results: list[SearchResult] = []
            for query in pending_queries:
                if _already_completed(query, completed_queries):
                    continue
                completed_queries.append(query)
                round_results.extend(
                    self.search_client.search(
                        query,
                        max_results=self.max_search_results,
                    )
                )

            new_evidence = self.reader.read_evidence(round_results)
            evidence = _merge_evidence(
                evidence,
                new_evidence,
                limit=self.max_sources_for_answer,
            )

            if round_number >= self.max_research_rounds:
                break

            gap_plan = self.planner.reason_about_gaps(
                question=question,
                evidence=evidence,
                completed_queries=completed_queries,
                round_number=round_number,
            )
            research_notes.append(gap_plan.rationale)
            pending_queries = [
                query
                for query in gap_plan.queries
                if not _already_completed(query, completed_queries)
            ]
            if not gap_plan.needs_more_research or not pending_queries:
                break

        answer = self.synthesizer.answer(question, evidence)
        quality_check = self.quality_checker.check_answer(answer, evidence)
        return ResearchReport(
            question=question,
            answer=answer,
            sources=evidence,
            search_queries=completed_queries,
            research_notes=research_notes,
            quality_check=quality_check,
        )


def build_research_agent(
    *,
    llm: ClaudeClient,
    search_client: TavilySearchClient,
    max_research_rounds: int,
    max_search_results: int,
    max_sources_for_answer: int,
) -> ResearchAgent:
    reader = EvidenceReader(search_client, max_sources=max_sources_for_answer)
    return ResearchAgent(
        planner=ResearchPlanner(llm),
        search_client=search_client,
        reader=reader,
        synthesizer=AnswerSynthesizer(llm),
        quality_checker=QualityChecker(),
        max_research_rounds=max_research_rounds,
        max_search_results=max_search_results,
        max_sources_for_answer=max_sources_for_answer,
    )


def _parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return {}
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return {}

    return value if isinstance(value, dict) else {}


def _clean_queries(raw_queries: object, *, fallback: str, limit: int) -> list[str]:
    if not isinstance(raw_queries, list):
        raw_queries = []

    queries: list[str] = []
    for item in raw_queries:
        query = _squash_whitespace(str(item))
        if query and not _already_completed(query, queries):
            queries.append(query)
        if len(queries) >= limit:
            break

    return queries or [fallback]


def _dedupe_search_results(results: list[SearchResult]) -> list[SearchResult]:
    by_url: dict[str, SearchResult] = {}
    for result in results:
        key = _normalize_url(result.url)
        if key and key not in by_url:
            by_url[key] = result
    return list(by_url.values())


def _merge_evidence(
    existing: list[Evidence],
    new_items: list[Evidence],
    *,
    limit: int,
) -> list[Evidence]:
    by_url: dict[str, Evidence] = {}
    for item in [*existing, *new_items]:
        key = _normalize_url(item.url)
        current = by_url.get(key)
        if not current or len(item.content) > len(current.content):
            by_url[key] = item

    merged = list(by_url.values())[:limit]
    return [
        Evidence(
            source_id=index,
            title=item.title,
            url=item.url,
            content=item.content,
            score=item.score,
        )
        for index, item in enumerate(merged, start=1)
    ]


def _format_evidence(evidence: list[Evidence], *, max_chars_per_source: int) -> str:
    if not evidence:
        return "No evidence found yet."

    sections: list[str] = []
    for source in evidence:
        content = _squash_whitespace(source.content)[:max_chars_per_source]
        sections.append(
            f"[{source.source_id}] {source.title}\n"
            f"URL: {source.url}\n"
            f"Evidence: {content}"
        )
    return "\n\n".join(sections)


def _already_completed(query: str, completed_queries: list[str]) -> bool:
    normalized = _squash_whitespace(query).lower()
    return any(_squash_whitespace(item).lower() == normalized for item in completed_queries)


def _normalize_url(url: str) -> str:
    return url.strip().rstrip("/").lower()


def _squash_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _conversation_name(question: str) -> str:
    cleaned = _squash_whitespace(question)
    if len(cleaned) <= 80:
        return cleaned
    return f"{cleaned[:77]}..."
