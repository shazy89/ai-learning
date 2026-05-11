"""
Lesson 2 – LangGraph Components
Adapted from the DeepLearning.AI notebook to run locally with Together AI.

Tools included (no extra API keys needed):
  - calculate    : evaluates a math expression
  - dog_weight   : returns average weight for a dog breed

To swap in Tavily web search:
  1. Add TAVILY_API_KEY to your .env
  2. pip install langchain-community
  3. Uncomment the Tavily lines near the bottom
"""

import os
import operator
from typing import Annotated

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from typing import TypedDict

load_dotenv()

# ---------------------------------------------------------------------------
# Model – Together AI via its OpenAI-compatible endpoint
# ---------------------------------------------------------------------------

TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
TOGETHER_MODEL = os.getenv("TOGETHER_MODEL", "meta-llama/Llama-3.2-3B-Instruct-Turbo")
TOGETHER_BASE_URL = os.getenv("TOGETHER_BASE_URL", "https://api.together.xyz/v1")

if not TOGETHER_API_KEY:
    raise RuntimeError("Missing TOGETHER_API_KEY – add it to your .env file.")

model = ChatOpenAI(
    model=TOGETHER_MODEL,
    openai_api_key=TOGETHER_API_KEY,
    openai_api_base=TOGETHER_BASE_URL,
    temperature=0,
)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression, e.g. '4 * 7 / 3'."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


@tool
def average_dog_weight(breed: str) -> str:
    """Return the average weight of a dog given its breed name."""
    cleaned = breed.strip().lower()
    weights = {
        "scottish terrier": "A Scottish Terrier weighs 20 lbs",
        "border collie": "A Border Collie weighs 37 lbs",
        "toy poodle": "A Toy Poodle weighs 7 lbs",
        "bulldog": "A Bulldog weighs 51 lbs",
    }
    return weights.get(cleaned, "An average dog weighs 50 lbs")


# To use Tavily instead, uncomment below and add TAVILY_API_KEY to .env:
# from langchain_community.tools.tavily_search import TavilySearchResults
# tavily_tool = TavilySearchResults(max_results=4)
# tools = [tavily_tool]

tools = [calculate, average_dog_weight]

# ---------------------------------------------------------------------------
# Agent state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


# ---------------------------------------------------------------------------
# Agent – mirrors the Lesson 2 class exactly
# ---------------------------------------------------------------------------

class Agent:
    def __init__(self, model, tools, system=""):
        self.system = system

        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_llm)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm",
            self.exists_action,
            {True: "action", False: END},
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")

        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState) -> bool:
        result = state["messages"][-1]
        return len(result.tool_calls) > 0

    def call_llm(self, state: AgentState):
        messages = state["messages"]
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {"messages": [message]}

    def take_action(self, state: AgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Calling: {t}")
            if t["name"] not in self.tools:
                print("  ....bad tool name, asking model to retry....")
                result = "bad tool name, retry"
            else:
                result = self.tools[t["name"]].invoke(t["args"])
            results.append(
                ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result))
            )
        print("Back to the model!")
        return {"messages": results}


# ---------------------------------------------------------------------------
# Prompt & agent setup
# ---------------------------------------------------------------------------

prompt = """You are a helpful assistant with access to two tools:
- calculate: for math expressions
- average_dog_weight: to look up a dog breed's average weight

Use Thought to reason about the question, then call a tool if needed.
Only call tools when necessary. Give a final Answer when you have enough information.
"""

abot = Agent(model, tools, system=prompt)

# ---------------------------------------------------------------------------
# Run some example queries – edit these to play around!
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Query 1: simple dog weight lookup")
    print("=" * 60)
    q1 = [HumanMessage(content="How much does a Bulldog weigh?")]
    result = abot.graph.invoke({"messages": q1})
    print("\nAnswer:", result["messages"][-1].content)

    print()
    print("=" * 60)
    print("Query 2: multi-step (weight + math)")
    print("=" * 60)
    q2 = [HumanMessage(
        content="I have a Border Collie and a Toy Poodle. "
                "What is their combined weight?"
    )]
    result = abot.graph.invoke({"messages": q2})
    print("\nAnswer:", result["messages"][-1].content)
