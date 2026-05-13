from __future__ import annotations

import os
from dataclasses import dataclass, field


DEFAULT_MAX_REVISIONS = 2


@dataclass
class EssayAgentConfig:
    model_name: str = field(default_factory=lambda: os.environ["TOGETHER_MODEL"])
    api_key: str = field(default_factory=lambda: os.environ["TOGETHER_API_KEY"])
    api_base: str = "https://api.together.xyz/v1"
    temperature: float = 0.0
    max_revisions: int = DEFAULT_MAX_REVISIONS
    search_results_per_query: int = 2
    interrupt_before: list[str] = field(default_factory=list)

    @classmethod
    def from_env(cls) -> "EssayAgentConfig":
        return cls(
            model_name=os.environ["TOGETHER_MODEL"],
            api_key=os.environ["TOGETHER_API_KEY"],
            api_base=os.getenv("TOGETHER_API_BASE", "https://api.together.xyz/v1"),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "0.0")),
            max_revisions=int(os.getenv("ESSAY_MAX_REVISIONS", str(DEFAULT_MAX_REVISIONS))),
            search_results_per_query=int(os.getenv("ESSAY_SEARCH_RESULTS", "2")),
        )
