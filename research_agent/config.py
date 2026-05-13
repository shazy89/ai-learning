from __future__ import annotations

import os
from dataclasses import dataclass, field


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
    def from_env(cls) -> AgentConfig:
        """Build config entirely from environment variables."""
        return cls(
            model_name=os.environ["TOGETHER_MODEL"],
            api_key=os.environ["TOGETHER_API_KEY"],
            api_base=os.getenv("TOGETHER_API_BASE", "https://api.together.xyz/v1"),
            system_prompt=os.getenv("AGENT_SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT),
            temperature=float(os.getenv("AGENT_TEMPERATURE", "0.0")),
        )
