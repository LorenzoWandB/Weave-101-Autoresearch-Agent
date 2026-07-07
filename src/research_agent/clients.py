"""Thin clients around Claude and Tavily."""

from __future__ import annotations

import json
from typing import Any

import weave
from anthropic import Anthropic
from tavily import TavilyClient
from weave.conversation import Message, Usage

from research_agent.models import SearchResult


class ClaudeClient:
    """Small wrapper around the Anthropic Messages API."""

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        trace_agent_spans: bool = False,
    ) -> None:
        self.model = model
        self.trace_agent_spans = trace_agent_spans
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
        turn = weave.get_current_turn()
        if not self.trace_agent_spans or turn is None:
            response = self._create_message(
                messages=messages,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return self._message_text(response)

        with turn.llm(
            model=self.model,
            provider_name="anthropic",
            system_instructions=[system],
        ) as llm:
            response = self._create_message(
                messages=messages,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = self._message_text(response)
            llm.record(
                input_messages=_weave_messages(messages),
                output_messages=[Message(role="assistant", content=text)],
                usage=_weave_usage(response),
                response_id=getattr(response, "id", None),
                response_model=getattr(response, "model", None),
                finish_reasons=_finish_reasons(response),
                output_type="text",
            )
            return text

    def _create_message(
        self,
        *,
        messages: list[dict[str, str]],
        system: str,
        temperature: float,
        max_tokens: int,
    ) -> Any:
        return self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=messages,
        )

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

    def __init__(
        self,
        api_key: str,
        default_max_results: int = 5,
        *,
        trace_agent_spans: bool = False,
    ) -> None:
        self.default_max_results = default_max_results
        self.trace_agent_spans = trace_agent_spans
        self._client = TavilyClient(api_key=api_key)

    def __repr__(self) -> str:
        return f"TavilySearchClient(default_max_results={self.default_max_results})"

    def __getstate__(self) -> dict[str, int]:
        return {"default_max_results": self.default_max_results}

    @weave.op()
    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        limit = max_results or self.default_max_results
        turn = weave.get_current_turn()
        if self.trace_agent_spans and turn is not None:
            with turn.tool(
                name="tavily_search",
                arguments=_json_args(
                    {
                        "query": query,
                        "search_depth": "advanced",
                        "max_results": limit,
                    }
                ),
            ) as tool:
                results = self._search(query=query, max_results=limit)
                tool.result = {
                    "query": query,
                    "result_count": len(results),
                    "results": [_compact_search_result(result) for result in results],
                }
                return results

        return self._search(query=query, max_results=limit)

    def _search(self, *, query: str, max_results: int) -> list[SearchResult]:
        response = self._client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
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

        turn = weave.get_current_turn()
        if self.trace_agent_spans and turn is not None:
            with turn.tool(
                name="tavily_extract",
                arguments=_json_args({"urls": urls, "url_count": len(urls)}),
            ) as tool:
                extracted = self._extract(urls)
                tool.result = {
                    "url_count": len(urls),
                    "extracted_count": len(extracted),
                    "results": [
                        {"url": url, "content_chars": len(content)}
                        for url, content in extracted.items()
                    ],
                }
                return extracted

        return self._extract(urls)

    def _extract(self, urls: list[str]) -> dict[str, str]:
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


def _weave_messages(messages: list[dict[str, str]]) -> list[Message]:
    weave_messages: list[Message] = []
    for message in messages:
        role = message.get("role", "user")
        if role not in {"user", "assistant", "system", "tool"}:
            role = "user"
        weave_messages.append(
            Message(
                role=role,  # type: ignore[arg-type]
                content=str(message.get("content", "")),
            )
        )
    return weave_messages


def _weave_usage(response: Any) -> Usage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return Usage(
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        cache_creation_input_tokens=int(
            getattr(usage, "cache_creation_input_tokens", 0) or 0
        ),
        cache_read_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
    )


def _finish_reasons(response: Any) -> list[str] | None:
    reason = getattr(response, "stop_reason", None)
    return [str(reason)] if reason else None


def _json_args(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=True)


def _compact_search_result(result: SearchResult) -> dict[str, Any]:
    return {
        "title": result.title,
        "url": result.url,
        "score": result.score,
    }
