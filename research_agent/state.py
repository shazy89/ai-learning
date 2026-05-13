from __future__ import annotations

from typing import Annotated
from uuid import uuid4

from langchain_core.messages import AnyMessage
from typing_extensions import TypedDict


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
