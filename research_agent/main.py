"""
Entry point for the research agent.

Run with:
    python -m research_agent
or:
    python research_agent/main.py
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from .config import AgentConfig
from .tools import build_default_tools
from .agent import ResearchAgent
from .runner import AgentRunner

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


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

    registry = build_default_tools()
    checkpointer = MemorySaver()
    agent = ResearchAgent(config=cfg, registry=registry, checkpointer=checkpointer)
    runner = AgentRunner(agent)
    return agent, runner


# ---------------------------------------------------------------------------
# Demo entry point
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

    logger.info("=== Thread 2: Which is warmer? (no context — new thread) ===")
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
        for output in hitl_runner.inject_tool_result(
            past_state, content="54 degree celsius"
        ):
            logger.info(output)


if __name__ == "__main__":
    main()
