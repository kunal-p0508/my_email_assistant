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
    triage_system_prompt,
    triage_user_prompt,
)
from schemas import Router, State
from tools import todo_items, tools
from user_profile import profile
from utils import parse_email
from past_emails import find_similar

llm = init_chat_model("ollama:qwen3.6:27b", temperature=0, reasoning=False)
llm_router = llm.with_structured_output(Router)
llm_with_tools = llm.bind_tools(tools)

response_agent_instructions = load_preferences(profile["name"])

triage_rules = {
    "ignore": (
        "Emails that are not worth responding to or tracking, such as marketing newsletters, "
        "spam emails and mass company announcements"
    ),
    "notify": (
        "Important information that John should know about but that needs no response to the "
        "sender, such as a team member out sick, build system notifications and project status updates"
    ),
    "respond": (
        "Emails that need a direct response from John, such as direct questions from team "
        "members, meeting requests and critical bug reports"
    ),
}

emails = {
    "spam": {
        "author": "Deals Team <deals@shopblast.example>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "80% off developer tools, today only!",
        "email_thread": "Huge flash sale! Click now to claim your discount. Unsubscribe here.",
    },
    "fyi": {
        "author": "Sam Lee <sam.lee@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Staging deployed",
        "email_thread": "Staging was deployed this morning and all checks passed. No action needed.",
    },
    "question": {
        "author": "Alice Smith <alice.smith@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Quick question about API documentation",
        "email_thread": (
            "Hi John,\n\n/auth/refresh and /auth/validate seem to be missing from the docs. "
            "Was that intentional, or should we update them?\n\nThanks!\nAlice"
        ),
    },
    "meeting": {
        "author": "Ravi Patel <ravi.patel@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Cache bug",
        "email_thread": "Hi John, could we meet for 30 minutes on Friday to look at the cache bug?",
    },
    "laptop": {
        "author": "IT Support <it-support@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Your laptop will be replaced on Tuesday",
        "email_thread": "Hi John, we are replacing your laptop on Tuesday morning. Back up your files by Monday evening or they will be lost. No reply needed.",
    },
    "absence": {
        "author": "Omar Diaz <omar.diaz@company.com>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Jury duty next week",
        "email_thread": "Hi John, I have jury duty from Monday to Wednesday next week, so I'll be offline. The report export I'm building will pause until Thursday.",
    },
    "customer": {
        "author": "Grace Lin <grace.lin@harborfoods.example>",
        "to": "John Doe <john.doe@company.com>",
        "subject": "Every order is created twice",
        "email_thread": "Since last night, every order we send through your API is created twice. Our warehouse is now shipping duplicates. What is happening?",
    },
}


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
        triage_rules="\n".join(
            f"{number}. {label.upper()} - {rule}"
            for number, (label, rule) in enumerate(triage_rules.items(), start=1)
        ),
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

def approve_email(state: State) -> Command[Literal["tools", "__end__"]]:
    """Pause until John answers: "approve" sends the email, anything else ends the run."""
    drafts = [c["args"] for c in state["messages"][-1].tool_calls if c["name"] == "write_email"]
    answer = "approve" if interrupt(drafts) == "approve" else "reject"
    if answer == "approve":
        print("Email approved. Sending email.")
    else:
        print(f"Email not approved. {profile['name']} must review the email draft.")

    return Command(update={"approval": answer}, goto="tools" if answer == "approve" else END)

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
builder.add_edge("tools", "EA_response_agent")
graph = builder.compile()  # main() compiles again with the SQLite store

def main():
    with SqliteStore.from_conn_string(str(TODO_DB)) as store:
        store.setup()  # creates the tables; safe to repeat
        graph = builder.compile(store=store, checkpointer=InMemorySaver())
        for name, email in emails.items():
            config["configurable"]["thread_id"] = name
            final = graph.invoke({"email_input": email, "messages": []}, config)
            while "__interrupt__" in final:
                for draft in final["__interrupt__"][0].value:
                    print(f"\nTo: {draft['to']}\nSubject: {draft['subject']}\n\nBody: {draft['content']}")
                answer = input("Approve this email? (approve/other): ").strip()
                final = graph.invoke(Command(resume=answer), config)
            print("Final state saved ", final.get("approval"))
        print(f"\n# Todo list for {profile['name']}", *todo_items(store, profile["name"]), sep="\n")
        print(f"\n# Todo list for Mary", *todo_items(store, "Mary"), sep="\n")

if __name__ == "__main__":
    main()
