"""Thin clients around Claude and Tavily."""

from __future__ import annotations

from typing import Any

import weave
from anthropic import Anthropic
from tavily import TavilyClient

from research_agent.models import SearchResult


class ClaudeClient:
    """Small wrapper around the Anthropic Messages API."""

    def __init__(self, api_key: str, model: str) -> None:
        self.model = model
        self._client = Anthropic(api_key=api_key)

    def __repr__(self) -> str:
        return f"ClaudeClient(model={self.model!r})"

    def __getstate__(self) -> dict[str, str]:
        return {"model": self.model}

    @weave.op()
    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        system: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=messages,
        )
        return self._message_text(response)

    def _message_text(self, response: Any) -> str:
        parts: list[str] = []
        for block in getattr(response, "content", []):
            if getattr(block, "type", None) == "text":
                parts.append(getattr(block, "text", ""))
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()


class TavilySearchClient:
    """Tavily search and extract adapter."""

    def __init__(self, api_key: str, default_max_results: int = 5) -> None:
        self.default_max_results = default_max_results
        self._client = TavilyClient(api_key=api_key)

    def __repr__(self) -> str:
        return f"TavilySearchClient(default_max_results={self.default_max_results})"

    def __getstate__(self) -> dict[str, int]:
        return {"default_max_results": self.default_max_results}

    @weave.op()
    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        response = self._client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results or self.default_max_results,
            include_answer=False,
            include_raw_content=False,
        )
        results = response.get("results", []) if isinstance(response, dict) else []
        return [
            SearchResult(
                title=str(item.get("title") or "Untitled source"),
                url=str(item.get("url") or ""),
                snippet=str(item.get("content") or ""),
                score=item.get("score"),
            )
            for item in results
            if item.get("url")
        ]

    @weave.op()
    def extract(self, urls: list[str]) -> dict[str, str]:
        if not urls:
            return {}

        try:
            response = self._client.extract(urls=urls)
        except TypeError:
            response = self._client.extract(urls)

        if not isinstance(response, dict):
            return {}

        extracted: dict[str, str] = {}
        for item in response.get("results", []):
            url = str(item.get("url") or "")
            content = str(item.get("raw_content") or item.get("content") or "")
            if url and content:
                extracted[url] = content
        return extracted
