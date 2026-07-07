"""Environment configuration for the research agent."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration is missing."""


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    anthropic_api_key: str
    tavily_api_key: str
    anthropic_model: str = "claude-haiku-4-5"
    max_research_rounds: int = Field(default=2, ge=1, le=5)
    max_search_results: int = Field(default=5, ge=1, le=10)
    max_sources_for_answer: int = Field(default=8, ge=1, le=20)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        required = {
            "ANTHROPIC_API_KEY": os.getenv("ANTHROPIC_API_KEY"),
            "TAVILY_API_KEY": os.getenv("TAVILY_API_KEY"),
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            names = ", ".join(missing)
            raise ConfigurationError(
                f"Missing required environment variable(s): {names}. "
                "Set them in your shell or .env before running the agent."
            )

        try:
            max_research_rounds = int(os.getenv("MAX_RESEARCH_ROUNDS", "2"))
        except ValueError as error:
            raise ConfigurationError("MAX_RESEARCH_ROUNDS must be an integer.") from error

        return cls(
            anthropic_api_key=required["ANTHROPIC_API_KEY"] or "",
            tavily_api_key=required["TAVILY_API_KEY"] or "",
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
            max_research_rounds=max_research_rounds,
        )
