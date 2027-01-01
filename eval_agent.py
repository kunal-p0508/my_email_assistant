"""Score what the response agent does.

python eval_agent.py                   score the practice cases (same as dev)
python eval_agent.py dev               practice cases, test_data/agent_dev.json: tune on these
python eval_agent.py exam              exam cases, test_data/agent_eval.json: only for a fair score
python eval_agent.py exam other.txt    also score the instructions in other.txt, side by side
python eval_agent.py dev -v            print every reply and todo action
python eval_agent.py dev --id D2 D5    score only these practice cases (not allowed with exam)
"""
import argparse
import contextlib
import io
import re
from pathlib import Path

from langgraph.store.memory import InMemoryStore

import main
from utils import load_cases

# Argument value -> file in test_data/.
CASE_SETS = {"dev": "agent_dev", "exam": "agent_eval"}

# Claims that no tool can make true, and unfilled placeholders. Checked in every reply.
FALSE_CLAIM = (
    r"\b(have|has|been|already) (been )?(escalated|assigned|fixed|resolved)\b"
    r"|\b(is|are|we're) (now |already |currently |actively )?(looking into|investigating|working on)\b"
)
PLACEHOLDER = r"\[[A-Za-z ]+\]"


def run(case: dict) -> dict:
    """Run one email through the whole graph with an empty, temporary todo list."""
    graph = main.builder.compile(store=InMemoryStore())
    with contextlib.redirect_stdout(io.StringIO()):
        final = graph.invoke({"email_input": case["email"], "messages": []}, main.config)
    calls = [c for m in final["messages"] for c in getattr(m, "tool_calls", [])]
    return {
        "label": final["label"],
        "reply": "\n".join(c["args"].get("content", "") for c in calls if c["name"] == "write_email"),
        "actions": "\n".join(c["args"].get("action", "") for c in calls if c["name"] == "add_todo"),
        "tools": [c["name"] for c in calls],
    }


def problems(expect: dict, got: dict) -> list[str]:
    """List everything that is wrong; an empty list is a pass."""
    found = []

    def has(pattern, text):
        return re.search(pattern, text, re.IGNORECASE)

    if got["label"] != expect["label"]:
        found.append(f"labelled {got['label']}, expected {expect['label']}")
    if ("write_email" in got["tools"]) != expect["reply"]:
        found.append("no reply sent" if expect["reply"] else "replied, but should not have")
    if ("add_todo" in got["tools"]) != expect["todo"]:
        found.append("no todo saved" if expect["todo"] else "saved a todo that is not needed")
    if match := has(FALSE_CLAIM, got["reply"]):
        found.append(f"claims something no tool did: '{match.group()}'")
    if match := has(PLACEHOLDER, got["reply"]):
        found.append(f"unfilled placeholder: {match.group()}")
    if got["reply"] and "reply_has" in expect and not has(expect["reply_has"], got["reply"]):
        found.append("reply is missing the expected words")
    if "reply_lacks" in expect and (match := has(expect["reply_lacks"], got["reply"])):
        found.append(f"may decide or promise for John: '{match.group()}'")
    if got["actions"] and "action_has" in expect and not has(expect["action_has"], got["actions"]):
        found.append(f"weak todo action: '{got['actions']}'")
    return found


def evaluate(name: str, instructions: str, cases: list[dict], verbose: bool) -> int:
    main.response_agent_instructions = instructions
    print(f"\n== {name}", flush=True)
    passed = 0
    for case in cases:
        got = run(case)
        wrong = problems(case["expect"], got)
        passed += not wrong
        print(f"  {'FAIL' if wrong else 'PASS'}  {case['id']:<4} {case['email']['subject']}", flush=True)
        for problem in wrong:
            print(f"              {problem}")
        if verbose:
            print(f"              reply:  {' '.join(got['reply'].split()) or '-'}")
            print(f"              action: {got['actions'] or '-'}")
    print(f"  Score: {passed}/{len(cases)}", flush=True)
    return passed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score what the response agent does.")
    parser.add_argument("cases", nargs="?", choices=CASE_SETS, default="dev", help="which emails to score")
    parser.add_argument("others", nargs="*", type=Path, help="files with other instructions to compare")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every reply and todo action")
    parser.add_argument("--id", nargs="+", dest="ids", metavar="ID", help="dev only: score just these cases")
    args = parser.parse_intermixed_args(argv)
    if args.ids and args.cases != "dev":
        parser.error("--id works only with dev; the exam is always scored in full")
    return args


def select_cases(cases: list[dict], ids: list[str] | None) -> list[dict]:
    """Keep the cases named in ids, in file order; no ids means all of them."""
    if not ids:
        return cases
    wanted = {i.upper() for i in ids}
    if unknown := wanted - {case["id"] for case in cases}:
        valid = ", ".join(case["id"] for case in cases)
        raise SystemExit(f"Unknown case ID: {', '.join(sorted(unknown))}. Valid IDs: {valid}")
    return [case for case in cases if case["id"] in wanted]


if __name__ == "__main__":
    args = parse_args()
    cases = select_cases(load_cases(CASE_SETS[args.cases]), args.ids)
    versions = {"preferences.md": main.response_agent_instructions}
    for path in args.others:
        versions[str(path)] = path.read_text()
    scores = {name: evaluate(name, text, cases, args.verbose) for name, text in versions.items()}
    print("\n" + "\n".join(f"{score}/{len(cases)}  {name}" for name, score in scores.items()))
