import json
from pathlib import Path


def load_cases(name: str) -> list[dict]:
    """Read one set of test emails, such as "agent_dev", from evals/data/."""
    path = Path(__file__).with_name("data") / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def select_cases(cases: list[dict], ids: list[str] | None) -> list[dict]:
    """Keep the cases named in ids, in file order; no ids means all of them."""
    if not ids:
        return cases
    wanted = {i.upper() for i in ids}
    if unknown := wanted - {case["id"] for case in cases}:
        valid = ", ".join(case["id"] for case in cases)
        raise SystemExit(f"Unknown case ID: {', '.join(sorted(unknown))}. Valid IDs: {valid}")
    return [case for case in cases if case["id"] in wanted]
