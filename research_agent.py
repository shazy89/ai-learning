"""
Production-grade LangGraph research agent with persistence,
human-in-the-loop (HITL) support, and time-travel state management.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Annotated, Callable, Iterator, Optional
from uuid import uuid4

from dotenv import load_dotenv
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT = (
    "You are a smart research assistant. Use the search engine to look up information. "
    "You are allowed to make multiple calls (either together or in sequence). "
    "Only look up information when you are sure of what you want. "
    "If you need to look up some information before asking a follow-up question, "
    "you are allowed to do that!"
)


@dataclass
class AgentConfig:
    model_name: str = field(
        default_factory=lambda: os.environ["TOGETHER_MODEL"]
    )
    api_key: str = field(
        default_factory=lambda: os.environ["TOGETHER_API_KEY"]
    )
    api_base: str = "https://api.together.xyz/v1"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    interrupt_before: list[str] = field(default_factory=list)
    temperature: float = 0.0

    @classmethod
    def from_env(cls) -> "AgentConfig":
        """Build config entirely from environment variables."""
        return cls(
            model_name=os.environ["TOGETHER_MODEL"],
            api_key=os.environ["TOGETHER_API_KEY"],
            api_base=os.getenv("TOGETHER_API_BASE", "https://api.together.xyz/v1"),
            system_prompt=os.getenv("AGENT_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "0.0")),
        )


# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

def _reduce_messages(
    left: list[AnyMessage], right: list[AnyMessage]
) -> list[AnyMessage]:
    """
    Merge two message lists.
    - Messages without an id get one assigned.
    - Messages whose id already exists in `left` replace the existing entry
      (enables HITL edits to overwrite in-flight tool calls).
    - New messages are appended.
    """
    for msg in right:
        if not msg.id:
            msg.id = str(uuid4())

    merged = left.copy()
    right_by_id = {msg.id: msg for msg in right}

    for i, existing in enumerate(merged):
        if existing.id in right_by_id:
            merged[i] = right_by_id.pop(existing.id)

    merged.extend(right_by_id.values())
    return merged


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], _reduce_messages]


# ---------------------------------------------------------------------------
# Core agent
# ---------------------------------------------------------------------------

class ResearchAgent:
    """
    LangGraph-based research agent.

    Responsibilities
    ----------------
    - Builds and compiles the StateGraph (LLM node → tool node loop).
    - Binds tools to the LLM.
    - Exposes the compiled graph for use by AgentRunner.
    """

    def __init__(
        self,
        config: AgentConfig,
        tools: list,
        checkpointer,
    ) -> None:
        self._config = config
        self._tools: dict[str, object] = {t.name: t for t in tools}
        self._llm = self._build_llm(tools)
        self.graph = self._build_graph(checkpointer)
        logger.info(
            "ResearchAgent initialised | model=%s interrupt_before=%s",
            config.model_name,
            config.interrupt_before,
        )

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    def _build_llm(self, tools: list) -> ChatOpenAI:
        model = ChatOpenAI(
            model=self._config.model_name,
            openai_api_key=self._config.api_key,
            openai_api_base=self._config.api_base,
            temperature=self._config.temperature,
        )
        return model.bind_tools(tools)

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
        logger.debug("LLM response received | tool_calls=%s", response.tool_calls)
        return {"messages": [response]}

    def _execute_tools(self, state: AgentState) -> dict:
        tool_calls = state["messages"][-1].tool_calls
        results: list[ToolMessage] = []

        for call in tool_calls:
            tool_name = call["name"]
            logger.info("Executing tool | name=%s args=%s", tool_name, call["args"])

            if tool_name not in self._tools:
                logger.warning("Unknown tool requested: %s", tool_name)
                content = f"Unknown tool '{tool_name}'. Available: {list(self._tools)}"
            else:
                args = self._normalise_args(call["args"])
                try:
                    content = str(self._tools[tool_name].invoke(args))
                except Exception as exc:
                    logger.error("Tool execution failed | tool=%s error=%s", tool_name, exc)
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


# ---------------------------------------------------------------------------
# Runner — session / HITL / time-travel orchestration
# ---------------------------------------------------------------------------

class AgentRunner:
    """
    High-level interface for interacting with a ResearchAgent.

    Keeps agent logic separate from session management, approval flows,
    and state manipulation.
    """

    def __init__(self, agent: ResearchAgent) -> None:
        self._agent = agent

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream(
        self,
        query: str,
        thread_id: str,
    ) -> Iterator[dict]:
        """
        Stream agent events for a query inside a persistent thread.

        Yields each node's output dict so the caller decides how to
        display / log results.
        """
        config = self._thread_config(thread_id)
        logger.info("Starting stream | thread=%s query=%r", thread_id, query)
        for event in self._agent.graph.stream(
            {"messages": [HumanMessage(content=query)]}, config
        ):
            for node_output in event.values():
                yield node_output

    def resume(self, thread_id: str) -> Iterator[dict]:
        """Resume a thread that is paused at an interrupt."""
        config = self._thread_config(thread_id)
        logger.info("Resuming thread | thread=%s", thread_id)
        for event in self._agent.graph.stream(None, config):
            for node_output in event.values():
                yield node_output

    # ------------------------------------------------------------------
    # Human-in-the-loop
    # ------------------------------------------------------------------

    def run_with_approval(
        self,
        query: str,
        thread_id: str,
        approve_fn: Callable[[object], bool],
    ) -> None:
        """
        Run a query and gate every interrupt behind `approve_fn`.

        Parameters
        ----------
        approve_fn:
            Receives the current graph state snapshot; return ``True`` to
            proceed, ``False`` to abort.
        """
        for output in self.stream(query, thread_id):
            logger.info("Node output: %s", output)

        config = self._thread_config(thread_id)
        while self._agent.graph.get_state(config).next:
            state_snapshot = self._agent.graph.get_state(config)
            if not approve_fn(state_snapshot):
                logger.info("Execution aborted by user | thread=%s", thread_id)
                return
            for output in self.resume(thread_id):
                logger.info("Node output: %s", output)

    def modify_pending_tool_call(
        self,
        thread_id: str,
        new_args: dict,
        call_index: int = 0,
    ) -> None:
        """
        Overwrite the arguments of a pending tool call before resuming.

        Must be called while the graph is interrupted before the action node.
        """
        config = self._thread_config(thread_id)
        state = self._agent.graph.get_state(config)
        last_message = state.values["messages"][-1]

        if not last_message.tool_calls:
            raise ValueError("No pending tool calls found in thread state.")

        call = last_message.tool_calls[call_index]
        last_message.tool_calls[call_index] = {
            "name": call["name"],
            "args": new_args,
            "id": call["id"],
        }
        self._agent.graph.update_state(config, state.values)
        logger.info(
            "Tool call modified | thread=%s index=%d new_args=%s",
            thread_id,
            call_index,
            new_args,
        )

    # ------------------------------------------------------------------
    # Time travel
    # ------------------------------------------------------------------

    def get_state_history(self, thread_id: str) -> list:
        config = self._thread_config(thread_id)
        return list(self._agent.graph.get_state_history(config))

    def replay_from(self, state_config: dict) -> Iterator[dict]:
        """Replay the graph from an arbitrary past state config."""
        logger.info("Replaying from state | config=%s", state_config)
        for event in self._agent.graph.stream(None, state_config):
            for node_output in event.values():
                yield node_output

    def branch_and_edit(
        self,
        past_state,
        new_args: dict,
        call_index: int = 0,
    ) -> Iterator[dict]:
        """
        Create a branch from a past state with modified tool args and run it.
        """
        call = past_state.values["messages"][-1].tool_calls[call_index]
        past_state.values["messages"][-1].tool_calls[call_index] = {
            "name": call["name"],
            "args": new_args,
            "id": call["id"],
        }
        branch_config = self._agent.graph.update_state(
            past_state.config, past_state.values
        )
        logger.info("Branch created from past state | new_args=%s", new_args)
        for event in self._agent.graph.stream(None, branch_config):
            for k, node_output in event.items():
                if k != "__end__":
                    yield node_output

    def inject_tool_result(
        self,
        past_state,
        content: str,
        call_index: int = 0,
    ) -> Iterator[dict]:
        """
        Inject a synthetic ToolMessage into a past state and resume from there.
        Useful for testing or overriding tool results without re-running tools.
        """
        call = past_state.values["messages"][-1].tool_calls[call_index]
        state_update = {
            "messages": [
                ToolMessage(
                    tool_call_id=call["id"],
                    name=call["name"],
                    content=content,
                )
            ]
        }
        branch_config = self._agent.graph.update_state(
            past_state.config,
            state_update,
            as_node="action",
        )
        logger.info("Injected synthetic tool result | content=%r", content)
        for event in self._agent.graph.stream(None, branch_config):
            for node_output in event.values():
                yield node_output

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _thread_config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_agent(
    config: Optional[AgentConfig] = None,
    hitl: bool = False,
) -> tuple[ResearchAgent, AgentRunner]:
    """
    Convenience factory that wires up a ResearchAgent and AgentRunner.

    Parameters
    ----------
    config:
        Agent configuration. Defaults to ``AgentConfig.from_env()``.
    hitl:
        When ``True`` the agent will pause before every tool call,
        enabling human-in-the-loop approval.
    """
    cfg = config or AgentConfig.from_env()
    if hitl:
        cfg.interrupt_before = ["action"]

    checkpointer = MemorySaver()
    tools = [DuckDuckGoSearchRun()]
    agent = ResearchAgent(config=cfg, tools=tools, checkpointer=checkpointer)
    runner = AgentRunner(agent)
    return agent, runner


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    # ── Standard agent (no HITL) ─────────────────────────────────────────────
    _, runner = create_agent()

    logger.info("=== Thread 1: SF weather ===")
    for output in runner.stream("What is the weather in sf?", thread_id="1"):
        logger.info(output)

    logger.info("=== Thread 1: LA weather (same thread, context retained) ===")
    for output in runner.stream("What about in la?", thread_id="1"):
        logger.info(output)

    logger.info("=== Thread 1: Which is warmer? ===")
    for output in runner.stream("Which one is warmer?", thread_id="1"):
        logger.info(output)

    logger.info("=== Thread 2: Which is warmer? (no context) ===")
    for output in runner.stream("Which one is warmer?", thread_id="2"):
        logger.info(output)

    # ── HITL agent ───────────────────────────────────────────────────────────
    _, hitl_runner = create_agent(hitl=True)

    def cli_approve(state_snapshot) -> bool:
        pending = state_snapshot.values["messages"][-1].tool_calls
        logger.info("Pending tool calls: %s", pending)
        answer = input("Approve tool execution? (y/n): ").strip().lower()
        return answer == "y"

    logger.info("=== Thread 3: HITL with CLI approval ===")
    hitl_runner.run_with_approval(
        "What's the weather in SF?",
        thread_id="3",
        approve_fn=cli_approve,
    )

    # ── Time travel demo ─────────────────────────────────────────────────────
    logger.info("=== Thread 5: Stream, modify pending args, resume ===")
    for output in hitl_runner.stream("What's the weather in LA?", thread_id="5"):
        logger.info(output)

    hitl_runner.modify_pending_tool_call(
        thread_id="5",
        new_args={"query": "current weather in Louisiana"},
    )
    for output in hitl_runner.resume("5"):
        logger.info(output)

    history = hitl_runner.get_state_history("5")
    if len(history) >= 3:
        past_state = history[-3]

        logger.info("=== Branch and edit from past state ===")
        for output in hitl_runner.branch_and_edit(
            past_state, new_args={"query": "current weather in LA, accuweather"}
        ):
            logger.info(output)

        logger.info("=== Inject synthetic tool result ===")
        for output in hitl_runner.inject_tool_result(past_state, content="54 degree celsius"):
            logger.info(output)


if __name__ == "__main__":
    main()
