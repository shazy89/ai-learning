from __future__ import annotations

import logging
from typing import Callable, Iterator

from langchain_core.messages import HumanMessage, ToolMessage

from .agent import ResearchAgent

logger = logging.getLogger(__name__)


class AgentRunner:
    """
    High-level interface for interacting with a ResearchAgent.

    Keeps agent logic separate from session management, approval flows,
    and state manipulation.

    Methods
    -------
    stream()                  — Stream agent events for a new query.
    resume()                  — Resume a paused (interrupted) thread.
    run_with_approval()       — Gate every interrupt behind a user-supplied fn.
    modify_pending_tool_call()— Overwrite pending tool args before resuming.
    get_state_history()       — Retrieve full state history for a thread.
    replay_from()             — Replay graph from an arbitrary past state.
    branch_and_edit()         — Fork past state with new tool args and run it.
    inject_tool_result()      — Inject a synthetic ToolMessage and resume.
    """

    def __init__(self, agent: ResearchAgent) -> None:
        self._agent = agent

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream(self, query: str, thread_id: str) -> Iterator[dict]:
        """
        Stream agent events for a query inside a persistent thread.

        Yields each node's output dict so the caller decides how to
        display or log results.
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
        """Return full state history list for a thread."""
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
