"""LANGGRAPH: you own the loop. State, nodes and edges are all written down."""
import sys
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from shared import *

if LIVE:
    require_model_id()
    from langchain_aws import ChatBedrockConverse
    llm = ChatBedrockConverse(model=MODEL_ID)
else:
    from fake_models import langchain_fake
    llm = langchain_fake()


@tool
def check_calendar(day: str) -> str:
    """Check free times on a given day."""
    return check_calendar_logic(day)


@tool
def write_email(to: str, content: str) -> str:
    """Send an email."""
    return write_email_logic(to, content)


tools = [check_calendar, write_email]


# 1. STATE: what every node can read, and how updates to each key are merged
class State(TypedDict):
    email: str                                 # no reducer: a new value replaces the old
    label: str
    messages: Annotated[list, add_messages]    # reducer: new messages are appended


# 2. NODES: take the state, return only what changed
def triage(state: State) -> Command[Literal["call_model", "__end__"]]:
    result = llm.with_structured_output(Triage).invoke([
        {"role": "system", "content": TRIAGE_PROMPT},
        {"role": "user", "content": state["email"]},
    ])
    if result.label != "respond":
        return Command(update={"label": result.label}, goto=END)
    return Command(                            # Command = state update + next node
        update={"label": result.label,
                "messages": [{"role": "user",
                              "content": f"Respond to this email:\n{state['email']}"}]},
        goto="call_model",
    )


def call_model(state: State):
    reply = llm.bind_tools(tools).invoke([SystemMessage(AGENT_PROMPT)] + state["messages"])
    return {"messages": [reply]}


def should_continue(state: State) -> Literal["tools", "__end__"]:
    return "tools" if state["messages"][-1].tool_calls else END


# 3. EDGES: call_model <-> tools is the loop Strands runs for you
builder = StateGraph(State)
builder.add_node("triage", triage)
builder.add_node("call_model", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "triage")
builder.add_conditional_edges("call_model", should_continue)
builder.add_edge("tools", "call_model")
graph = builder.compile()


if __name__ == "__main__":
    if "--draw" in sys.argv:
        print(graph.get_graph().draw_mermaid())
        raise SystemExit
    email = EMAILS[sys.argv[1] if len(sys.argv) > 1 else "meeting"]
    # stream_mode="updates" shows what each node returned, one step at a time
    # recursion_limit stops a runaway loop after 12 steps
    for step in graph.stream({"email": email}, {"recursion_limit": 12}, stream_mode="updates"):
        for node, update in step.items():
            print(f"[{node}]")
            for key, value in update.items():
                for v in (value if isinstance(value, list) else [value]):
                    calls = getattr(v, "tool_calls", None)
                    print("   ", key, "|", calls and [(c["name"], c["args"]) for c in calls]
                          or getattr(v, "content", v))
