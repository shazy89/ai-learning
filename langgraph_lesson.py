# Lesson 2: LangGraph Components
# Practice file - run each step sequentially

# ── Step 1: Load environment variables ──────────────────────────────────────
from dotenv import load_dotenv
_ = load_dotenv()

# ── Step 2: Imports ──────────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun

# ── Step 3: Initialize the DuckDuckGo search tool (no API key needed) ─────────
tool = DuckDuckGoSearchRun()
print(type(tool))
print(tool.name)

# ── Step 4: Define the Agent state ──────────────────────────────────────────
# The state holds a list of messages. The Annotated[..., operator.add] means
# new messages are appended (not replaced) each time the state is updated.
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

# ── Step 5: Build the Agent class ───────────────────────────────────────────
# Note: in `take_action`, logic is added to handle hallucinated tool names.
# When the LLM returns a bad tool name the agent simply instructs it to retry.
class Agent:

    def __init__(self, model, tools, system=""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges(
            "llm",
            self.exists_action,
            {True: "action", False: END}
        )
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState):
        """Return True if the last LLM message contains tool calls."""
        result = state['messages'][-1]
        return len(result.tool_calls) > 0

    def call_openai(self, state: AgentState):
        """Call the LLM with the current message history."""
        messages = state['messages']
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {'messages': [message]}

    def take_action(self, state: AgentState):
        """Execute the tool calls requested by the LLM."""
        tool_calls = state['messages'][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Calling: {t}")
            if t['name'] not in self.tools:        # guard against hallucinated tool names
                print("\n ....bad tool name....")
                result = "bad tool name, retry"    # instruct LLM to retry
            else:
                args = t['args']
                # Some models pass args as a plain string instead of a dict
                if isinstance(args, str):
                    args = {'query': args}
                # If the dict is missing 'query', try to salvage a string value
                elif isinstance(args, dict) and 'query' not in args:
                    str_vals = [v for v in args.values() if isinstance(v, str)]
                    args = {'query': str_vals[0]} if str_vals else {'query': str(args)}
                result = self.tools[t['name']].invoke(args)
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        print("Back to the model!")
        return {'messages': results}

# ── Step 6: Create the agent with a system prompt ───────────────────────────
prompt = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

import os
TOGETHER_MODEL = os.getenv("TOGETHER_MODEL", "openai/gpt-oss-20b")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

model = ChatOpenAI(
    model=TOGETHER_MODEL,
    openai_api_key=TOGETHER_API_KEY,
    openai_api_base="https://api.together.xyz/v1",
)
abot = Agent(model, [tool], system=prompt)

# ── Step 7: (Optional) Visualize the graph ──────────────────────────────────
# Uncomment to save or display the graph image.
# from IPython.display import Image
# Image(abot.graph.get_graph().draw_png())

# ── Step 8: Single-city weather query ───────────────────────────────────────
print("\n--- Query 1: Single city ---")
messages = [HumanMessage(content="Who is the president of North Macedonia? What is the weather in Skopje today? For ho wlong has the president been in office?")]
result = abot.graph.invoke({"messages": messages})
print(result['messages'][-1].content)

# ── Step 9: Multi-city weather query (parallel tool calls) ───────────────────
# print("\n--- Query 2: Multiple cities ---")
# messages = [HumanMessage(content="What is the weather in SF and LA?")]
# result = abot.graph.invoke({"messages": messages})
# print(result['messages'][-1].content)

# # ── Step 10: Multi-step reasoning query ─────────────────────────────────────
# print("\n--- Query 3: Multi-step reasoning ---")
# query = (
#     "Who won the super bowl in 2024? In what state is the winning team headquarters located? "
#     "What is the GDP of that state? Answer each question."
# )
# messages = [HumanMessage(content=query)]
# result = abot.graph.invoke({"messages": messages})
# print(result['messages'][-1].content)
