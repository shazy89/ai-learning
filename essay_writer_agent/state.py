from __future__ import annotations

import operator
from typing import Annotated

from typing_extensions import TypedDict


class EssayAgentState(TypedDict):
    task: str
    plan: str
    draft: str
    critique: str
    content: Annotated[list[str], operator.add]
    revision_number: int
    max_revisions: int
