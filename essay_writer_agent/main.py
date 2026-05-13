"""
Entry point for the essay writer agent.
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

from .agent import EssayWriterAgent
from .config import EssayAgentConfig
from .runner import EssayWriterRunner
from .tools import build_default_tools

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def create_agent(
    config: Optional[EssayAgentConfig] = None,
    hitl: bool = False,
) -> tuple[EssayWriterAgent, EssayWriterRunner]:
    """
    Build an essay writer agent and runner.

    If hitl=True, execution pauses before each research step.
    """
    cfg = config or EssayAgentConfig.from_env()
    if hitl:
        cfg.interrupt_before = ["research_plan", "research_critique"]

    tools = build_default_tools()
    checkpointer = MemorySaver()
    agent = EssayWriterAgent(config=cfg, tools=tools, checkpointer=checkpointer)
    runner = EssayWriterRunner(agent)
    return agent, runner


def main() -> None:
    _, runner = create_agent()

    thread_id = "essay-1"
    task = "What is the difference between LangChain and LangSmith?"

    logger.info("=== Essay Writer: Standard run ===")
    for output in runner.stream(task=task, thread_id=thread_id, max_revisions=2):
        logger.info(output)

    final_draft = runner.get_latest_draft(thread_id)
    logger.info("=== Final Draft ===\n%s", final_draft)

    _, hitl_runner = create_agent(hitl=True)

    def cli_approve(state_snapshot) -> bool:
        logger.info("Paused before node(s): %s", state_snapshot.next)
        answer = input("Approve next step? (y/n): ").strip().lower()
        return answer == "y"

    logger.info("=== Essay Writer: HITL run ===")
    hitl_runner.run_with_approval(
        task="Explain why retrieval quality matters in RAG systems.",
        thread_id="essay-2",
        approve_fn=cli_approve,
        max_revisions=1,
    )


if __name__ == "__main__":
    main()
