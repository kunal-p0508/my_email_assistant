"""Score main.triage_router on evals/data/triage_eval.json and keep the last few runs with the model's reasoning.

python run_tests.py triage                     exam cases, evals/data/triage_eval.json
python run_tests.py triage dev                 practice cases, evals/data/triage_dev.json
python run_tests.py triage dev --id T2 T5      only these practice cases; not saved to the history
python run_tests.py triage dev -v              also print the reasoning for the passes
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from past_emails import PAST_EMAILS

import main
from evals.cases import load_cases, select_cases

# Argument value -> file in evals/data/.
CASE_SETS = {"dev": "triage_dev", "exam": "triage_eval"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score the router.")
    parser.add_argument("cases", nargs="?", choices=CASE_SETS, default="exam", help="which emails to score")
    parser.add_argument("-v", "--verbose", action="store_true", help="print the reasoning for every email")
    parser.add_argument("--id", nargs="+", dest="ids", metavar="ID", help="dev only: score just these cases")
    args = parser.parse_args(argv)
    if args.ids and args.cases != "dev":
        parser.error("--id works only with dev; the exam is always scored in full")
    return args


args = parse_args()
CASE_SET = CASE_SETS[args.cases]
SCORE_FILE = Path(__file__).with_name(f"{CASE_SET}_score.json")
REPORT_FILE = SCORE_FILE.with_name(f"{CASE_SET}_report.md")
KEEP_RUNS = 3
cases = select_cases(load_cases(CASE_SET), args.ids)

def prompt_hash() -> str:
    """Fingerprint everything that shapes what the router asks the model."""
    parts = [
        main.triage_system_prompt,
        main.triage_user_prompt,
        main.triage_rules_prompt,
        main.profile,
        main.Router.model_json_schema(),
        main.llm.model,
        PAST_EMAILS.read_text(encoding="utf-8"),
    ]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]


class Recorder:
    """Pass calls through to the router model and remember its last answer."""

    def __init__(self, model):
        self.model = model
        self.last = None

    def invoke(self, messages):
        self.last = self.model.invoke(messages)
        return self.last


def run_cases() -> list[dict]:
    # triage_router returns only the label, so listen in on the model to get the reasoning.
    ids = [case.get("id") for case in cases]
    if None in ids or len(set(ids)) != len(ids):
        raise SystemExit(f"Every test case needs a unique id, got: {ids}")

    original = main.llm_router
    main.llm_router = recorder = Recorder(original)
    results = []
    try:
        for case in cases:
            command = main.triage_router({"email_input": case["email"], "messages": []})
            results.append(
                {
                    "id": case["id"],
                    "subject": case["email"]["subject"],
                    "expected": case["expected"],
                    "predicted": command.update["label"],
                    "reasoning": recorder.last.reasoning,
                }
            )
    finally:
        main.llm_router = original
    return results


def score(results: list[dict]) -> float:
    """Return the fraction of emails that were labelled correctly."""
    # TODO(human): decide whether some mistakes (such as a missed `respond`) should cost more.
    return sum(r["expected"] == r["predicted"] for r in results) / len(results)


def record(results: list[dict]) -> tuple[dict, dict | None]:
    """Save this run, keeping the newest few; return it and the last run of another prompt."""
    runs = json.loads(SCORE_FILE.read_text()) if SCORE_FILE.exists() else []
    digest = prompt_hash()
    known = next((r["version"] for r in runs if r["hash"] == digest), None)
    previous = next((r for r in reversed(runs) if r["hash"] != digest), None)
    entry = {
        "run_at": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "version": known or max((r["version"] for r in runs), default=0) + 1,
        "hash": digest,
        "model": main.llm.model,
        "score": score(results),
        "results": results,
    }
    runs = (runs + [entry])[-KEEP_RUNS:]
    SCORE_FILE.write_text(json.dumps(runs, indent=2) + "\n")
    REPORT_FILE.write_text(markdown(runs))
    return entry, previous


def cell(text: str) -> str:
    """Make text safe to put in a Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def verdict(result: dict) -> str:
    return "PASS" if result["expected"] == result["predicted"] else "FAIL"


def markdown(runs: list[dict]) -> str:
    newest_first = list(reversed(runs))
    # Run times are "date time"; the newest is labelled so it can't be mistaken.
    titles = [run["run_at"] + (" (latest)" if i == 0 else "") for i, run in enumerate(newest_first)]
    lines = ["# triage_router runs", "", "Newest run first.", "", "| Run time | Prompt | Score |", "|---|---|---|"]
    for title, run in zip(titles, newest_first):
        lines.append(f"| {title} | v{run['version']} | {run['score']:.1%} |")
    for title, run in zip(titles, newest_first):
        lines += [
            "",
            f"## {title}: v{run['version']} ({run['model']})",
            "",
            "| ID | Result | Expected | Predicted | Email | Reasoning |",
            "|---|---|---|---|---|---|",
        ]
        for r in run["results"]:
            lines.append(
                f"| {r['id']} | {verdict(r)} | {r['expected']} | {r['predicted']} | {cell(r['subject'])} "
                f"| {cell(r.get('reasoning', 'not recorded'))} |"
            )
        failed = [r for r in run["results"] if verdict(r) == "FAIL"]
        if failed:
            lines += ["", "### Why the failed emails got their label", ""]
            for r in failed:
                lines.append(
                    f"- **#{r['id']} {r['subject']}** (expected {r['expected']}, got {r['predicted']}): "
                    f"{' '.join(r.get('reasoning', 'not recorded').split())}"
                )
    return "\n".join(lines) + "\n"


def print_results(results: list[dict]) -> None:
    for r in results:
        print(f"  #{r['id']:<3} {verdict(r)}  expected {r['expected']:<7}  predicted {r['predicted']:<7}  {r['subject']}")
        if args.verbose or verdict(r) == "FAIL":
            print(f"        why: {r['reasoning']}")


def report(entry: dict, previous: dict | None) -> None:
    print(f"\nRun {entry['run_at']}: prompt v{entry['version']} ({entry['hash']}, {entry['model']})")
    print_results(entry["results"])
    print(f"Score: {entry['score']:.1%}")
    print(f"Reasoning for every email: {REPORT_FILE.name}")

    if previous is None:
        print("No earlier prompt version to compare with.")
        return

    change = (entry["score"] - previous["score"]) * 100
    print(f"Change from v{previous['version']}: {change:+.1f} points (was {previous['score']:.1%})")
    was_right = {r["id"]: verdict(r) == "PASS" for r in previous["results"]}
    now_right = {r["id"]: verdict(r) == "PASS" for r in entry["results"]}
    shared = [i for i in now_right if i in was_right]
    fixed = [f"#{i}" for i in shared if now_right[i] and not was_right[i]]
    broken = [f"#{i}" for i in shared if was_right[i] and not now_right[i]]
    print(f"Fixed:  {', '.join(fixed) or 'none'}")
    print(f"Broken: {', '.join(broken) or 'none'}")


if __name__ == "__main__":
    if args.ids:  # a partial score would be compared with full runs, so don't record it
        results = run_cases()
        print_results(results)
        print(f"Score: {score(results):.1%} on {len(results)} selected (not saved)")
    else:
        report(*record(run_cases()))
