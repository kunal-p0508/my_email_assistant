"""Tools for the response agent. Email and calendar are dummies; the todo list is kept in SQLite."""
from typing import Annotated

from langchain_core.tools import tool
from langgraph.config import get_config, get_store
from langgraph.prebuilt import InjectedState
from langgraph.store.base import BaseStore

from utils import parse_email

def todo_namespace(user_id: str) -> tuple[str, ...]:
    return ("email_assistant", user_id, "todos")

# Free slots for each working day (made-up data).
FREE_SLOTS = {
    "monday": ["10:00", "15:00"],
    "tuesday": ["09:00", "14:00", "16:00"],
    "wednesday": ["11:00"],
    "thursday": ["09:30", "13:00"],
    "friday": ["10:30", "14:30"],
}


def _slots(day: str) -> list[str]:
    return FREE_SLOTS.get(day.strip().lower(), [])


@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Send an email to a recipient."""
    return f"Email sent to {to}\nSubject: {subject}\n\n{content}"


@tool
def check_calendar_availability(day: str) -> str:
    """Check the free time slots on a weekday, such as "Tuesday"."""
    slots = _slots(day)
    if not slots:
        return f"No free slots on {day}."
    return f"Free slots on {day}: {', '.join(slots)}"


@tool
def schedule_meeting(
    attendees: list[str], subject: str, duration_minutes: int, preferred_day: str
) -> str:
    """Schedule a meeting in the first free slot on the preferred weekday, such as "Tuesday"."""
    slots = _slots(preferred_day)
    if not slots:
        return f"Nothing booked: no free slots on {preferred_day}."
    return (
        f"Meeting '{subject}' scheduled on {preferred_day} at {slots[0]} "
        f"for {duration_minutes} minutes with {', '.join(attendees)}."
    )

@tool
def add_todo(
    summary: str, action: str, email: Annotated[dict, InjectedState("email_input")]
) -> str:
    """Record an email John needs to know about on John's todo list.

    summary is one sentence on what happened. action is what John should do, or "None".
    """
    author, _, subject, _ = parse_email(email)  # from the real email, not the model
    fields = [" ".join(text.split()) for text in (summary, action, author, subject)]
    item = "- [ ] {0} Action: {1} (from {2}: {3})".format(*fields)
    # One todo per sender and subject: a later one replaces the earlier wording.
    key = " | ".join(fields[2:]).lower()
    namespace = todo_namespace(get_config()["configurable"]["langgraph_user_id"])
    store = get_store()  # the store the graph was compiled with
    existed = store.get(namespace, key) is not None
    store.put(namespace, key, {"item": item})
    return f"{'Updated' if existed else 'Added to'} the todo list: {item}"


def todo_items(store: BaseStore, profile: str) -> list[str]:
    """Return every todo line in the store."""
    # search returns only 10 results unless given a limit.
    TODO_NAMESPACE = todo_namespace(profile)
    entries = store.search(TODO_NAMESPACE, limit=1000)
    return [entry.value["item"] for entry in sorted(entries, key=lambda e: e.created_at)]


# EA_response agent must be able to call all these tools in the same turn
tools = [write_email, schedule_meeting, check_calendar_availability, add_todo]  
