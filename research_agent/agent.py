from __future__ import annotations

import logging

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .config import AgentConfig
from .state import AgentState
from .tools import ToolRegistry

logger = logging.getLogger(__name__)


class ResearchAgent:
    """
    LangGraph-based research agent.

    Responsibilities
    ----------------
    - Builds and compiles the StateGraph (LLM node → tool node loop).
    - Binds all registered tools to the LLM.
    - Exposes the compiled graph for use by AgentRunner.

    Graph topology
    --------------
    [entry] → llm → (has tool calls?) → action → llm → ...
                  ↘ (no tool calls)  → END
    """

    def __init__(
        self,
        config: AgentConfig,
        registry: ToolRegistry,
        checkpointer,
    ) -> None:
        self._config = config
        self._registry = registry
        self._llm = self._build_llm()
        self.graph = self._build_graph(checkpointer)
        logger.info(
            "ResearchAgent initialised | model=%s tools=%s interrupt_before=%s",
            config.model_name,
            registry.names(),
            config.interrupt_before,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _build_llm(self) -> ChatOpenAI:
        model = ChatOpenAI(
            model=self._config.model_name,
            openai_api_key=self._config.api_key,
            openai_api_base=self._config.api_base,
            temperature=self._config.temperature,
        )
        return model.bind_tools(self._registry.all())

    def _build_graph(self, checkpointer):
        graph = StateGraph(AgentState)
        graph.add_node("llm", self._call_llm)
        graph.add_node("action", self._execute_tools)
        graph.add_conditional_edges(
            "llm",
            self._has_tool_calls,
            {True: "action", False: END},
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=self._config.interrupt_before,
        )

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    def _has_tool_calls(self, state: AgentState) -> bool:
        return bool(state["messages"][-1].tool_calls)

    def _call_llm(self, state: AgentState) -> dict:
        messages = state["messages"]
        if self._config.system_prompt:
            messages = [SystemMessage(content=self._config.system_prompt)] + messages
        response = self._llm.invoke(messages)
        logger.debug("LLM response | tool_calls=%s", response.tool_calls)
        return {"messages": [response]}

    def _execute_tools(self, state: AgentState) -> dict:
        results: list[ToolMessage] = []

        for call in state["messages"][-1].tool_calls:
            tool_name = call["name"]
            logger.info("Executing tool | name=%s args=%s", tool_name, call["args"])

            if tool_name not in self._registry:
                logger.warning("Unknown tool requested: %s", tool_name)
                content = (
                    f"Unknown tool '{tool_name}'. "
                    f"Available: {self._registry.names()}"
                )
            else:
                args = self._normalise_args(call["args"])
                try:
                    content = str(self._registry.get(tool_name).invoke(args))
                except Exception as exc:
                    logger.error(
                        "Tool execution failed | tool=%s error=%s", tool_name, exc
                    )
                    content = f"Tool error: {exc}"

            results.append(
                ToolMessage(
                    tool_call_id=call["id"],
                    name=tool_name,
                    content=content,
                )
            )

        return {"messages": results}

    @staticmethod
    def _normalise_args(args) -> dict:
        """Coerce tool arguments into the expected {'query': str} shape."""
        if isinstance(args, str):
            return {"query": args}
        if isinstance(args, dict) and "query" not in args:
            str_vals = [v for v in args.values() if isinstance(v, str)]
            return {"query": str_vals[0]} if str_vals else {"query": str(args)}
        return args
