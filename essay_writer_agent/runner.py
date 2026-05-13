from __future__ import annotations

import logging
from typing import Callable, Iterator

from .agent import EssayWriterAgent

logger = logging.getLogger(__name__)


class EssayWriterRunner:
    """High-level orchestration layer for running the essay writer agent."""

    def __init__(self, agent: EssayWriterAgent) -> None:
        self._agent = agent

    def stream(
        self,
        task: str,
        thread_id: str,
        max_revisions: int | None = None,
        revision_number: int = 1,
    ) -> Iterator[dict]:
        config = self._thread_config(thread_id)
        payload = {
            "task": task,
            "plan": "",
            "draft": "",
            "critique": "",
            "content": [],
            "revision_number": revision_number,
            "max_revisions": max_revisions or self._agent.default_max_revisions,
        }

        logger.info(
            "Starting essay stream | thread=%s max_revisions=%s",
            thread_id,
            payload["max_revisions"],
        )

        for event in self._agent.graph.stream(payload, config):
            for node_output in event.values():
                yield node_output

    def resume(self, thread_id: str) -> Iterator[dict]:
        config = self._thread_config(thread_id)
        logger.info("Resuming thread | thread=%s", thread_id)
        for event in self._agent.graph.stream(None, config):
            for node_output in event.values():
                yield node_output

    def run_with_approval(
        self,
        task: str,
        thread_id: str,
        approve_fn: Callable[[object], bool],
        max_revisions: int | None = None,
    ) -> None:
        for output in self.stream(task, thread_id, max_revisions=max_revisions):
            logger.info("Node output: %s", output)

        config = self._thread_config(thread_id)
        while self._agent.graph.get_state(config).next:
            state_snapshot = self._agent.graph.get_state(config)
            if not approve_fn(state_snapshot):
                logger.info("Execution aborted by user | thread=%s", thread_id)
                return
            for output in self.resume(thread_id):
                logger.info("Node output: %s", output)

    def get_latest_state(self, thread_id: str):
        return self._agent.graph.get_state(self._thread_config(thread_id))

    def get_latest_draft(self, thread_id: str) -> str:
        state = self.get_latest_state(thread_id)
        return state.values.get("draft", "")

    def get_state_history(self, thread_id: str) -> list:
        return list(self._agent.graph.get_state_history(self._thread_config(thread_id)))

    def replay_from(self, state_config: dict) -> Iterator[dict]:
        logger.info("Replaying from state | config=%s", state_config)
        for event in self._agent.graph.stream(None, state_config):
            for node_output in event.values():
                yield node_output

    def branch_with_updates(
        self,
        past_state,
        updates: dict,
        as_node: str | None = None,
    ) -> Iterator[dict]:
        branch_config = self._agent.graph.update_state(
            past_state.config,
            updates,
            as_node=as_node,
        )
        logger.info("Branch created from past state | as_node=%s", as_node)

        for event in self._agent.graph.stream(None, branch_config):
            for node_name, node_output in event.items():
                if node_name != "__end__":
                    yield node_output

    @staticmethod
    def _thread_config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}
