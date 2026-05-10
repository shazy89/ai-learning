# Lesson 2 : LangGraph Components

LangGraph Components — Lesson Summary
This lesson teaches you how to build a ReAct-style AI agent using LangGraph. Key concepts covered:

Core Components
StateGraph — the main graph structure that defines how your agent flows between nodes
AgentState — a typed state object using TypedDict that holds the conversation message history, with operator.add for automatic message accumulation
Agent Architecture
Two nodes: llm (calls OpenAI) and action (executes tools)
Conditional edges: after the LLM responds, it checks exists_action — if tool calls are present, route to action; otherwise end
Looping: after executing tools, control returns to the llm node, creating a reasoning loop
Tools & Error Handling
Integrating Tavily search as an external tool
Graceful handling of LLM hallucinated tool names — invalid tool calls return an error message instructing the model to retry
Practical Exercises
Single-query search (SF weather)
Parallel tool calls (SF + LA weather simultaneously)
Multi-step reasoning — a complex query requiring chained searches (Super Bowl → team location → state GDP), demonstrating why more capable models (GPT-4o) handle it better than simpler ones (GPT-3.5-turbo)
The central takeaway is how LangGraph's graph structure enables agentic loops where an LLM can iteratively decide, act, observe, and reason until a task is complete.


```python
from dotenv import load_dotenv
_ = load_dotenv()
```


```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_community.tools.tavily_search import TavilySearchResults
```


```python
tool = TavilySearchResults(max_results=4) #increased number of results
print(type(tool))
print(tool.name)
```

> If you are not familiar with python typing annotation, you can refer to the [python documents](https://docs.python.org/3/library/typing.html).


```python
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
```

> Note: in `take_action` below, some logic was added to cover the case that the LLM returned a non-existent tool name. Even with function calling, LLMs can still occasionally hallucinate. Note that all that is done is instructing the LLM to try again! An advantage of an agentic organization.


```python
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
            if not t['name'] in self.tools:      # check for bad tool name from LLM
                print("\n ....bad tool name....")
                result = "bad tool name, retry"  # instruct LLM to retry if bad
            else:
                result = self.tools[t['name']].invoke(t['args'])
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(result)))
        print("Back to the model!")
        return {'messages': results}
```


```python
prompt = """You are a smart research assistant. Use the search engine to look up information. \
You are allowed to make multiple calls (either together or in sequence). \
Only look up information when you are sure of what you want. \
If you need to look up some information before asking a follow up question, you are allowed to do that!
"""

model = ChatOpenAI(model="gpt-3.5-turbo")  #reduce inference cost
abot = Agent(model, [tool], system=prompt)
```


```python
from IPython.display import Image

Image(abot.graph.get_graph().draw_png())
```


```python
messages = [HumanMessage(content="What is the weather in sf?")]
result = abot.graph.invoke({"messages": messages})
```


```python
result
```


```python
result['messages'][-1].content
```


```python
messages = [HumanMessage(content="What is the weather in SF and LA?")]
result = abot.graph.invoke({"messages": messages})
```


```python
result['messages'][-1].content
```


```python
# Note, the query was modified to produce more consistent results. 
# Results may vary per run and over time as search information and models change.

query = "Who won the super bowl in 2024? In what state is the winning team headquarters located? \
What is the GDP of that state? Answer each question." 
messages = [HumanMessage(content=query)]

model = ChatOpenAI(model="gpt-4o")  # requires more advanced model
abot = Agent(model, [tool], system=prompt)
result = abot.graph.invoke({"messages": messages})
```


```python
print(result['messages'][-1].content)
```


```python

```
