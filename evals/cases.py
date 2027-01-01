import json
from pathlib import Path


def load_cases(name: str) -> list[dict]:
    """Read one set of test emails, such as "agent_dev", from evals/data/."""
    path = Path(__file__).with_name("data") / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))
