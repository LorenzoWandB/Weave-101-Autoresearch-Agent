"""Core research agent package for the Weave 101 series."""

from research_agent.agent import ResearchAgent
from research_agent.clients import ClaudeClient, TavilySearchClient
from research_agent.config import ConfigurationError, Settings
from research_agent.models import (
    Evidence,
    QualityCheck,
    ResearchPlan,
    ResearchReport,
    SearchResult,
)

__all__ = [
    "ClaudeClient",
    "ConfigurationError",
    "Evidence",
    "QualityCheck",
    "ResearchAgent",
    "ResearchPlan",
    "ResearchReport",
    "SearchResult",
    "Settings",
    "TavilySearchClient",
]
