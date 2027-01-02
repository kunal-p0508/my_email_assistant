"""Run the tests and evaluations from the project root.

python run_tests.py unit      tests in tests/ (pass or fail)
python run_tests.py triage    score the router
python run_tests.py dev       score the agent on the practice emails
python run_tests.py exam      score the agent on the exam emails
python run_tests.py all       unit, triage and dev; the exam only runs when asked for

Anything after the name is passed on, such as: python run_tests.py dev --id D2 D5 -v
or: python run_tests.py triage dev --id T5 -v
"""
import argparse
import subprocess
import sys
from pathlib import Path

# Name -> arguments for "python -m".
SUITES = {
    "unit": ["unittest"],
    "triage": ["evals.eval_triage"],
    "dev": ["evals.eval_agent", "dev"],
    "exam": ["evals.eval_agent", "exam"],
}
ALL = ["unit", "triage", "dev"]
ROOT = Path(__file__).parent


def run(name: str, extra: list[str]) -> int:
    print(f"\n##### {name}", flush=True)
    return subprocess.run([sys.executable, "-m", *SUITES[name], *extra], cwd=ROOT).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=[*SUITES, "all"])
    args, extra = parser.parse_known_args()
    if args.suite != "all":
        return run(args.suite, extra)
    if extra:
        parser.error("all takes no extra arguments")
    failed = [name for name in ALL if run(name, [])]
    print(f"\nFailed to run cleanly: {', '.join(failed)}" if failed else "\nAll ran without errors.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
