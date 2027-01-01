"""STRANDS: the Agent owns the loop. Your control flow is ordinary Python around it."""
import sys

from strands import Agent, tool

from shared import *

if LIVE:
    require_model_id()
    from strands.models import BedrockModel
    model = BedrockModel(model_id=MODEL_ID)
else:
    from fake_models import strands_fake
    model = strands_fake()


@tool
def check_calendar(day: str) -> str:
    """Check free times on a given day."""
    return check_calendar_logic(day)


@tool
def write_email(to: str, content: str) -> str:
    """Send an email."""
    return write_email_logic(to, content)


def handle(email: str):
    # Fresh agents per email: a Strands Agent keeps its message history on the object.
    triager = Agent(model=model, system_prompt=TRIAGE_PROMPT,
                    structured_output_model=Triage, callback_handler=None)
    triage = triager(email).structured_output
    print("triage ->", triage.label)

    if triage.label != "respond":            # <- the routing is just an if
        return

    responder = Agent(model=model, system_prompt=AGENT_PROMPT,
                      tools=[check_calendar, write_email], callback_handler=None)
    responder(f"Respond to this email:\n{email}")   # <- the whole loop hides in this call
    for m in responder.messages:
        for block in m["content"]:
            print(f"  {m['role']:<9}", next(iter(block)), "|", str(next(iter(block.values())))[:90])


if __name__ == "__main__":
    handle(EMAILS[sys.argv[1] if len(sys.argv) > 1 else "meeting"])
