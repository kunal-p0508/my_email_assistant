"""Load the prompt templates. Edit the text in the .md files beside this one."""
from pathlib import Path


def _load(name: str) -> str:
    return Path(__file__).with_name(f"{name}.md").read_text(encoding="utf-8")


triage_system_prompt = _load("triage")
triage_user_prompt = _load("triage_email")
agent_system_prompt = _load("resp_agent")
response_agent_instructions = _load("resp_agent_instructions")
response_user_prompt = _load("resp_agent_user_prompt")
notify_user_prompt = _load("resp_agent_notify")
