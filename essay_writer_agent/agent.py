from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from .config import EssayAgentConfig
from .prompts import (
    PLAN_PROMPT,
    RESEARCH_CRITIQUE_PROMPT,
    RESEARCH_PLAN_PROMPT,
    REFLECTION_PROMPT,
    WRITER_PROMPT,
)
from .schemas import Queries
from .state import EssayAgentState
from .tools import EssayToolRegistry

logger = logging.getLogger(__name__)


class EssayWriterAgent:
    """
    LangGraph-based essay writer agent.

    Flow
    ----
    planner -> research_plan -> generate -> (END or reflect)
    reflect -> research_critique -> generate -> ...
    """

    def __init__(
        self,
        config: EssayAgentConfig,
        tools: EssayToolRegistry,
        checkpointer,
    ) -> None:
        self._config = config
        self._tools = tools
        self._llm = self._build_llm()
        self.graph = self._build_graph(checkpointer)
        logger.info(
            "EssayWriterAgent initialised | model=%s tools=%s interrupt_before=%s",
            config.model_name,
            tools.names(),
            config.interrupt_before,
        )

    @property
    def default_max_revisions(self) -> int:
        return self._config.max_revisions

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            model=self._config.model_name,
            openai_api_key=self._config.api_key,
            openai_api_base=self._config.api_base,
            temperature=self._config.temperature,
        )

    def _build_graph(self, checkpointer):
        builder = StateGraph(EssayAgentState)

        builder.add_node("planner", self._plan_node)
        builder.add_node("research_plan", self._research_plan_node)
        builder.add_node("generate", self._generation_node)
        builder.add_node("reflect", self._reflection_node)
        builder.add_node("research_critique", self._research_critique_node)

        builder.set_entry_point("planner")

        builder.add_edge("planner", "research_plan")
        builder.add_edge("research_plan", "generate")
        builder.add_edge("reflect", "research_critique")
        builder.add_edge("research_critique", "generate")
        
        builder.add_conditional_edges(
            "generate",
            self._should_continue,
            {END: END, "reflect": "reflect"},
        )

        return builder.compile(
            checkpointer=checkpointer,
            interrupt_before=self._config.interrupt_before,
        )

    # ------------------------------------------------------------------
    # Graph nodes
    # ------------------------------------------------------------------

    def _plan_node(self, state: EssayAgentState) -> dict:
        messages = [
            SystemMessage(content=PLAN_PROMPT),
            HumanMessage(content=state["task"]),
        ]
        response = self._llm.invoke(messages)
        return {"plan": str(response.content)}

    def _research_plan_node(self, state: EssayAgentState) -> dict:
        queries = self._generate_queries(RESEARCH_PLAN_PROMPT, state["task"])
        new_content = self._collect_research(queries)
        return {"content": new_content}

    def _generation_node(self, state: EssayAgentState) -> dict:
        content = "\n\n".join(state.get("content", []))

        task_block = f"{state['task']}\n\nHere is my plan:\n\n{state.get('plan', '')}"
        critique = state.get("critique", "").strip()
        if critique:
            task_block += f"\n\nPlease also address this critique:\n{critique}"

        messages = [
            SystemMessage(content=WRITER_PROMPT.format(content=content)),
            HumanMessage(content=task_block),
        ]
        response = self._llm.invoke(messages)

        return {
            "draft": str(response.content),
            "revision_number": state.get("revision_number", 1) + 1,
        }

    def _reflection_node(self, state: EssayAgentState) -> dict:
        messages = [
            SystemMessage(content=REFLECTION_PROMPT),
            HumanMessage(content=state["draft"]),
        ]
        response = self._llm.invoke(messages)
        return {"critique": str(response.content)}

    def _research_critique_node(self, state: EssayAgentState) -> dict:
        queries = self._generate_queries(
            RESEARCH_CRITIQUE_PROMPT,
            state.get("critique", ""),
        )
        new_content = self._collect_research(queries)
        return {"content": new_content}

    def _should_continue(self, state: EssayAgentState):
        if state.get("revision_number", 1) > state.get(
            "max_revisions", self._config.max_revisions
        ):
            return END
        return "reflect"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _generate_queries(self, system_prompt: str, source_text: str) -> list[str]:
        try:
            payload = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=source_text),
            ]
            result = self._llm.with_structured_output(Queries).invoke(payload)
            queries = [q.strip() for q in result.queries if q and q.strip()]
            return queries[:3]
        except Exception as exc:
            logger.warning("Structured query generation failed, using fallback | error=%s", exc)
            lines = [line.strip("- *0123456789. ").strip() for line in source_text.splitlines()]
            lines = [line for line in lines if line]
            if not lines:
                return ["overview and key facts"]
            return lines[:3]

    def _collect_research(self, queries: list[str]) -> list[str]:
        collected: list[str] = []
        for query in queries:
            for tool_name in self._tools.names():
                try:
                    result = self._tools.run(tool_name, query)
                    if result.strip():
                        collected.append(f"[{tool_name}] query={query}\n{result}")
                except Exception as exc:
                    logger.error(
                        "Search failed | tool=%s query=%s error=%s",
                        tool_name,
                        query,
                        exc,
                    )

        if not collected:
            collected.append("No external research results were collected.")

        return collected
