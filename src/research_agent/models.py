"""Typed data models that make the research loop easy to inspect."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    score: float | None = None


class Evidence(BaseModel):
    source_id: int
    title: str
    url: str
    content: str
    score: float | None = None


class ResearchPlan(BaseModel):
    rationale: str = ""
    queries: list[str] = Field(default_factory=list)
    needs_more_research: bool = True


class QualityCheck(BaseModel):
    passed: bool
    has_citations: bool
    missing_citation_ids: list[int] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ResearchReport(BaseModel):
    question: str
    answer: str
    sources: list[Evidence]
    search_queries: list[str]
    research_notes: list[str]
    quality_check: QualityCheck
