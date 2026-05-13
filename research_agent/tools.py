from __future__ import annotations

import logging

from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Central registry for all agent tools.

    Usage
    -----
    registry = ToolRegistry()
    registry.register(DuckDuckGoSearchRun())
    registry.register(my_custom_tool)

    agent_tools = registry.all()   # pass to LLM.bind_tools()
    tool = registry.get("duckduckgo_search")
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Add a tool to the registry."""
        self._tools[tool.name] = tool
        logger.info("Tool registered | name=%s", tool.name)

    def get(self, name: str) -> BaseTool:
        """Retrieve a tool by name; raises KeyError if not found."""
        if name not in self._tools:
            raise KeyError(
                f"Tool '{name}' not registered. Available: {self.names()}"
            )
        return self._tools[name]

    def all(self) -> list[BaseTool]:
        """Return all registered tools as a list (for LLM binding)."""
        return list(self._tools.values())

    def names(self) -> list[str]:
        """Return names of all registered tools."""
        return list(self._tools.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)


def build_default_tools() -> ToolRegistry:
    """
    Create and return a ToolRegistry pre-loaded with LangChain search tools.

    Registered tools
    ----------------
    - duckduckgo_search  : General web search (no API key required)
    - wikipedia          : Wikipedia article lookup (no API key required)

    To add more tools later::

        registry = build_default_tools()
        registry.register(SomeOtherTool(...))
    """
    registry = ToolRegistry()
    registry.register(DuckDuckGoSearchRun())
    registry.register(
        WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
    )
    return registry
