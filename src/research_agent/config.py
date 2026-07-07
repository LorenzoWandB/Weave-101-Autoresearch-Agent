"""Environment configuration for the research agent."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ConfigurationError(RuntimeError):
    """Raised when required environment configuration is missing."""


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    wandb_entity: str
    weave_project: str
    anthropic_api_key: str
    tavily_api_key: str
    weave_agent_name: str = "weave-101-autoresearch-agent"
    anthropic_model: str = "claude-haiku-4-5"
    max_research_rounds: int = Field(default=2, ge=1, le=5)
    max_search_results: int = Field(default=5, ge=1, le=10)
    max_sources_for_answer: int = Field(default=8, ge=1, le=20)

    @property
    def weave_project_path(self) -> str:
        return f"{self.wandb_entity}/{self.weave_project}"

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()

        required = {
            "WANDB_ENTITY": os.getenv("WANDB_ENTITY"),
            "WEAVE_PROJECT": os.getenv("WEAVE_PROJECT"),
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
            wandb_entity=required["WANDB_ENTITY"] or "",
            weave_project=required["WEAVE_PROJECT"] or "",
            anthropic_api_key=required["ANTHROPIC_API_KEY"] or "",
            tavily_api_key=required["TAVILY_API_KEY"] or "",
            weave_agent_name=os.getenv(
                "WEAVE_AGENT_NAME",
                "weave-101-autoresearch-agent",
            ),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5"),
            max_research_rounds=max_research_rounds,
        )
