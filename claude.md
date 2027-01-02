# Project rules

## Single source of truth
- Every fact, rule, prompt or setting is defined in exactly one place. Everything else imports or references it.
- Before adding a rule or constant, search for an existing one and edit that.
- If you find a duplicate, tell me, say which copy should stay, and remove the other in the same change.
- Triage label definitions live only in `prompts/triage_rules.md`. `prompts/*.md` have structure and placeholders. `schemas.py` has the allowed values and no definitions.

## Working style
- Change one prompt, rule or model setting at a time, then run `python run_tests.py triage`.
- Never change an `expected` label in `evals/data/triage_eval.json` without asking me.