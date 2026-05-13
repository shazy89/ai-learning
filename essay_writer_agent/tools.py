from __future__ import annotations

import logging
from typing import Any

from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class EssayToolRegistry:
    """Central registry for tools used by the essay writer agent."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool
        logger.info("Tool registered | name=%s", tool.name)

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered. Available: {self.names()}")
        return self._tools[name]

    def run(self, name: str, query: str) -> str:
        tool = self.get(name)
        payload: Any = {"query": query}
        return str(tool.invoke(payload))

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def all(self) -> list[BaseTool]:
        return list(self._tools.values())


def build_default_tools() -> EssayToolRegistry:
    """
    Build default search tool registry without Tavily.

    - duckduckgo_search: general web search
    - wikipedia: encyclopedic search
    """
    registry = EssayToolRegistry()
    registry.register(DuckDuckGoSearchRun())
    registry.register(WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2)))
    return registry
