from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class Queries(BaseModel):
    queries: List[str] = Field(default_factory=list, description="A short list of web search queries.")
