
# Lesson 4: Persistence and Streaming

# ── Step 1: Load environment variables ──────────────────────────────────────
from dotenv import load_dotenv
_ = load_dotenv()

# ── Step 2: Imports ──────────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
from uuid import uuid4
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun

# ── Step 3: Initialize search tool ──────────────────────────────────────────
tool = DuckDuckGoSearchRun()

# ── Step 4: Define Agent state ───────────────────────────────────────────────
# Custom reducer: replaces messages with the same id, appends otherwise.
# Needed so human-in-the-loop edits can overwrite existing messages by id.
def reduce_messages(left: list[AnyMessage], right: list[AnyMessage]) -> list[AnyMessage]:
    for message in right:
        if not message.id:
            message.id = str(uuid4())
    merged = left.copy()
    for message in right:
        for i, existing in enumerate(merged):
            if existing.id == message.id:
                merged[i] = message
                break
        else:
            merged.append(message)
    return merged

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], reduce_messages]

# ── Step 5: Set up SQLite checkpointer for persistence ───────────────────────
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()

# ── Step 6: Build Agent class with checkpointer support ─────────────────────
class Agent:
    def __init__(self, model, tools, checkpointer, system="", interrupt_before=None):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_openai)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges("llm", self.exists_action, {True: "action", False: END})
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile(
            checkpointer=checkpointer,
            interrupt_before=interrupt_before or []
        )
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def exists_action(self, state: AgentState):
        result = state['messages'][-1]
        return len(result.tool_calls) > 0

    def call_openai(self, state: AgentState):
        messages = state['messages']
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.model.invoke(messages)
        return {'messages': [message]}

    def take_action(self, state: AgentState):
        tool_calls = state['messages'][-1].tool_calls
        results = []
        for t in tool_calls:
            print(f"Calling: {t}")
            if t['name'] not in self.tools:
                print("\n ....bad tool name....")
                result = "bad tool name, retry"
            else:
                args = t['args']
                if isinstance(args, str):
                    args = {'query': args}
                elif isinstance(args, dict) and 'query' not in args:
                    str_vals = [v for v in args.values() if isinstance(v, str)]
                    args = {'query': str_vals[0]} if str_vals else {'query': str(args)}
                result = self.tools[t['name']].invoke(args)
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        print("Back to the model!")
        return {'messages': results}

# ── Step 7: Create the agent ─────────────────────────────────────────────────
import os
TOGETHER_MODEL = os.getenv("TOGETHER_MODEL", "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

prompt = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

model = ChatOpenAI(
    model=TOGETHER_MODEL,
    openai_api_key=TOGETHER_API_KEY,
    openai_api_base="https://api.together.xyz/v1",
)
abot = Agent(model, [tool], system=prompt, checkpointer=memory)

# ── Step 8: Stream Query 1 (thread 1) ────────────────────────────────────────
print("\n--- Query 1: SF weather (thread 1) ---")
messages = [HumanMessage(content="What is the weather in sf?")]
thread = {"configurable": {"thread_id": "1"}}
for event in abot.graph.stream({"messages": messages}, thread):
    for v in event.values():
        print(v['messages'])

# ── Step 9: Follow-up in same thread (memory retained) ───────────────────────
print("\n--- Query 2: LA weather (same thread, agent remembers SF) ---")
messages = [HumanMessage(content="What about in la?")]
thread = {"configurable": {"thread_id": "1"}}
for event in abot.graph.stream({"messages": messages}, thread):
    for v in event.values():
        print(v)

# ── Step 10: Comparison question (same thread) ───────────────────────────────
print("\n--- Query 3: Which is warmer? (same thread) ---")
messages = [HumanMessage(content="Which one is warmer?")]
thread = {"configurable": {"thread_id": "1"}}
for event in abot.graph.stream({"messages": messages}, thread):
    for v in event.values():
        print(v)

# ── Step 11: Same question, different thread (no memory) ─────────────────────
# thread_id "2" has no history, so agent won't know what "which one" refers to
print("\n--- Query 4: Which is warmer? (new thread, no context) ---")
messages = [HumanMessage(content="Which one is warmer?")]
thread = {"configurable": {"thread_id": "2"}}
for event in abot.graph.stream({"messages": messages}, thread):
    for v in event.values():
        print(v)

# ════════════════════════════════════════════════════════════════════════════
# Lesson 5: Human in the Loop
# ════════════════════════════════════════════════════════════════════════════

# ── Step 12: Create a HITL agent (pauses before every tool call) ─────────────
hitl_memory = MemorySaver()
abot_hitl = Agent(model, [tool], system=prompt, checkpointer=hitl_memory,
                  interrupt_before=["action"])

# ── Step 13: Manual approval — run until interrupt ───────────────────────────
print("\n--- HITL: Stream until interrupt (thread 3) ---")
messages = [HumanMessage(content="What's the weather in SF?")]
thread3 = {"configurable": {"thread_id": "3"}}
for event in abot_hitl.graph.stream({"messages": messages}, thread3):
    for v in event.values():
        print(v)

print("\nState after interrupt:")
print(abot_hitl.graph.get_state(thread3))
print("Next node:", abot_hitl.graph.get_state(thread3).next)

# Resume — pass None to continue from the interrupted state
print("\n--- HITL: Resume after approval ---")
for event in abot_hitl.graph.stream(None, thread3):
    for v in event.values():
        print(v)

print("\nState after completion:")
print(abot_hitl.graph.get_state(thread3))
print("Next node:", abot_hitl.graph.get_state(thread3).next)

# ── Step 14: Interactive approval loop ───────────────────────────────────────
print("\n--- HITL: Interactive approval loop (thread 4) ---")
messages = [HumanMessage(content="What's the weather in LA?")]
thread4 = {"configurable": {"thread_id": "4"}}
for event in abot_hitl.graph.stream({"messages": messages}, thread4):
    for v in event.values():
        print(v)

while abot_hitl.graph.get_state(thread4).next:
    print("\n", abot_hitl.graph.get_state(thread4), "\n")
    _input = input("Proceed? (y/n): ")
    if _input.strip().lower() != "y":
        print("Aborting.")
        break
    for event in abot_hitl.graph.stream(None, thread4):
        for v in event.values():
            print(v)

# ── Step 15: Modify state — change tool args before resuming ─────────────────
print("\n--- HITL: Modify state before resuming (thread 5) ---")
messages = [HumanMessage(content="What's the weather in LA?")]
thread5 = {"configurable": {"thread_id": "5"}}
for event in abot_hitl.graph.stream({"messages": messages}, thread5):
    for v in event.values():
        print(v)

current_values = abot_hitl.graph.get_state(thread5)
print("\nTool calls before modification:", current_values.values['messages'][-1].tool_calls)

# Swap the query to a different location before letting the agent proceed
_id = current_values.values['messages'][-1].tool_calls[0]['id']
current_values.values['messages'][-1].tool_calls = [
    {'name': current_values.values['messages'][-1].tool_calls[0]['name'],
     'args': {'query': 'current weather in Louisiana'},
     'id': _id}
]
abot_hitl.graph.update_state(thread5, current_values.values)
print("Tool calls after modification:", abot_hitl.graph.get_state(thread5).values['messages'][-1].tool_calls)

for event in abot_hitl.graph.stream(None, thread5):
    for v in event.values():
        print(v)

# ── Step 16: Time travel — replay from a past state ──────────────────────────
print("\n--- HITL: Time travel (thread 5 history) ---")
states = []
for state in abot_hitl.graph.get_state_history(thread5):
    print(state)
    print('--')
    states.append(state)

to_replay = states[-3]   # state right after the first LLM call
print("\nReplaying from:", to_replay)
for event in abot_hitl.graph.stream(None, to_replay.config):
    for k, v in event.items():
        print(v)

# ── Step 17: Go back in time and edit, then resume ───────────────────────────
print("\n--- HITL: Edit past state and branch (thread 5) ---")
_id = to_replay.values['messages'][-1].tool_calls[0]['id']
to_replay.values['messages'][-1].tool_calls = [
    {'name': to_replay.values['messages'][-1].tool_calls[0]['name'],
     'args': {'query': 'current weather in LA, accuweather'},
     'id': _id}
]
branch_state = abot_hitl.graph.update_state(to_replay.config, to_replay.values)
for event in abot_hitl.graph.stream(None, branch_state):
    for k, v in event.items():
        if k != "__end__":
            print(v)

# ── Step 18: Inject a ToolMessage directly into a past state ─────────────────
print("\n--- HITL: Inject ToolMessage into past state ---")
_id = to_replay.values['messages'][-1].tool_calls[0]['id']
state_update = {"messages": [ToolMessage(
    tool_call_id=_id,
    name=to_replay.values['messages'][-1].tool_calls[0]['name'],
    content="54 degree celcius",
)]}
branch_and_add = abot_hitl.graph.update_state(
    to_replay.config,
    state_update,
    as_node="action"
)
for event in abot_hitl.graph.stream(None, branch_and_add):
    for k, v in event.items():
        print(v)