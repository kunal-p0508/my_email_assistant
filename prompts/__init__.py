"""Load the prompt templates. Edit the text in the .md files beside this one."""
from pathlib import Path


def _load(name: str) -> str:
    return Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")


def load_preferences(name: str) -> str:
    """Read one person's instructions for the response agent from memory/<name>/."""
    path = Path(__file__).parent.parent / "memory" / name.lower() / "preferences.md"
    return path.read_text(encoding="utf-8")


triage_system_prompt = _load("triage")
triage_user_prompt = _load("triage_email")
triage_rules_prompt = _load("triage_rules")
agent_system_prompt = _load("resp_agent")
response_user_prompt = _load("resp_agent_user_prompt")
notify_user_prompt = _load("resp_agent_notify")
remind_email_prompt = _load("resp_agent_remind_email")
remind_todo_prompt = _load("resp_agent_remind_todo")
