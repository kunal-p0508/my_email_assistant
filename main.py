"""Email triage: a router node that either ends the run or hands off to a response agent."""
from phoenix.otel import register
register(project_name="email-assistant", auto_instrument=True)

from pathlib import Path
from typing import Literal, cast

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

from prompts import (
    agent_system_prompt,
    notify_user_prompt,
    load_preferences,
    remind_email_prompt,
    remind_todo_prompt,
    response_user_prompt,
    triage_rules_prompt,
    triage_system_prompt,
    triage_user_prompt,
)
from schemas import Router, State
from tools import todo_items, tools, add_todo
from user_profile import profile
from utils import load_sample_emails, parse_email
from past_emails import find_similar

llm = init_chat_model("ollama:qwen3.6:27b", temperature=0, reasoning=False)
llm_router = llm.with_structured_output(Router)
llm_with_tools = llm.bind_tools(tools)

response_agent_instructions = load_preferences(profile["name"])

def triage_router(state: State) -> Command:
    """Classify an email and record the label; the graph's conditional edge does the routing."""
    author, to, subject, email_thread = parse_email(state["email_input"])

    similar_emails = find_similar(f"{subject}\n{email_thread}")
    if similar_emails:
        examples = "\n".join(
            f"- {email.value['label'].upper()}: {email.value['text']}" for email in similar_emails
        )
    else:
        examples = "None yet"

    system_prompt = triage_system_prompt.format(
        **profile,
        triage_rules=triage_rules_prompt.strip().format(**profile),
        examples=examples,
    )
    user_prompt = triage_user_prompt.format(
        author=author, to=to, subject=subject, email_thread=email_thread
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    result = cast(Router, llm_router.invoke(messages))
    print(f"{result.classification.upper()}: {subject}")

    update: dict = {"label": result.classification}
    fields = {"author": author, "to": to, "subject": subject, "email_thread": email_thread}
    if result.classification == "respond":
        update["messages"] = [{"role": "user", "content": response_user_prompt.format(**fields)}]
    elif result.classification == "notify":
        content = notify_user_prompt.format(name=profile["name"], **fields)
        update["messages"] = [{"role": "user", "content": content}]
    else:
        content = f"Ignored, no need to inform {profile['name']}: {subject} (from {author})"
        update["messages"] = [{"role": "assistant", "content": content}]
    return Command(update=update)


def needs_agent(state: State) -> Literal["EA_response_agent", "__end__"]:
    """Only notify and respond emails go on to the response agent."""
    return "EA_response_agent" if state.get("label") in ("notify", "respond") else END


def EA_response_agent(state: State) -> dict:
    """Executive assistant: reply to the sender (respond) or add a todo for John (notify)."""
    system_prompt = agent_system_prompt.format(
        **profile, instructions=response_agent_instructions.format(**profile)
    )
    model = llm_with_tools
    return {"messages": [model.invoke([SystemMessage(system_prompt), *state["messages"]])]}

# The tool each label must end up calling, and what to tell the agent if it did not.
REQUIRED_TOOL = {"respond": "write_email", "notify": "add_todo"}
REMINDERS = {"respond": remind_email_prompt, "notify": remind_todo_prompt}

def after_agent(state: State) -> Literal["approve_email", "tools", "remind", "__end__"]:
    """Run pending tool calls; otherwise remind the agent until its required tool has run."""
    messages = state["messages"]
    calls = getattr(messages[-1], "tool_calls", None)
    if calls:
        return "approve_email" if any(c["name"] == "write_email" for c in calls) else "tools"
    done = any(
        isinstance(m, ToolMessage) and m.name == REQUIRED_TOOL[state["label"]] and m.status != "error"
        for m in messages
    )
    return END if done else "remind"

def save_rejected(state: State) -> dict:
    """Add a todo so that a rejected draft is not forgotten."""
    email = state["email_input"]
    add_todo.func(  # .func: call the tool's own function, outside a tool call
        summary="The draft reply was not approved and was not sent.",
        action="Reply to the sender yourself",
        email={**email, "subject": f"Rejected reply: {email['subject']}"},
    )
    return {}

def approve_email(state: State) -> Command[Literal["tools", "save_rejected"]]:
    """Pause until John answers: "approve" sends the email, anything else saves a todo instead."""
    drafts = [c["args"] for c in state["messages"][-1].tool_calls if c["name"] == "write_email"]
    answer = "approve" if interrupt(drafts) == "approve" else "reject"
    if answer == "approve":
        print("Email approved. Sending email.")
    else:
        print(f"Email not approved. {profile['name']} must review the email draft.")

    return Command(update={"approval": answer}, goto="tools" if answer == "approve" else "save_rejected")

def remind(state: State) -> dict:
    """Tell the agent which tool it still has to call."""
    return {"messages": [HumanMessage(REMINDERS[state["label"]].strip())]}

# Also what stops endless reminders: an agent that keeps ignoring them raises GraphRecursionError.
# Each reminder adds two steps; 14 leaves room for four rounds of tool calls and one reminder.
RECURSION_LIMIT = 14
TODO_DB = Path(__file__).with_name("todos.sqlite")
config = {
    "configurable": {"langgraph_user_id": profile["name"]},
    "recursion_limit": RECURSION_LIMIT
}

builder = StateGraph(State)
builder.add_node("triage_router", triage_router)
builder.add_node("EA_response_agent", EA_response_agent)
builder.add_node("tools", ToolNode(tools))
builder.add_node("remind", remind)
builder.add_edge(START, "triage_router")
builder.add_conditional_edges("triage_router", needs_agent)

builder.add_conditional_edges("EA_response_agent", after_agent)
builder.add_edge("remind", "EA_response_agent")
builder.add_node("approve_email", approve_email)
builder.add_node("save_rejected", save_rejected)
builder.add_edge("tools", "EA_response_agent")
builder.add_edge("save_rejected", END)
graph = builder.compile()  # main() compiles again with the SQLite store

def main():
    with SqliteStore.from_conn_string(str(TODO_DB)) as store:
        store.setup()  # creates the tables; safe to repeat
        graph = builder.compile(store=store, checkpointer=InMemorySaver())
        for name, email in load_sample_emails().items():
            config["configurable"]["thread_id"] = name
            final = graph.invoke({"email_input": email, "messages": []}, config)
            while "__interrupt__" in final:
                for draft in final["__interrupt__"][0].value:
                    print(f"\nTo: {draft['to']}\nSubject: {draft['subject']}\n\nBody: {draft['content']}")
                answer = input("Approve this email? (approve/other): ").strip().lower()
                final = graph.invoke(Command(resume=answer), config)
            print("Final state saved ", final.get("approval"))
        print(f"\n# Todo list for {profile['name']}", *todo_items(store, profile["name"]), sep="\n")

if __name__ == "__main__":
    main()
