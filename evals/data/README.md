# Test data

| File | Use | Scored by |
|---|---|---|
| `agent_dev.json` | Practice: read the failures and tune the prompts on these. | `run_tests.py dev` |
| `agent_eval.json` | Exam: only for scoring. Never copy their wording into a prompt, and don't tune on their failures. | `run_tests.py exam` |
| `triage_eval.json` | Exam for the router. Decide each `expected` label before running the model. | `run_tests.py triage` |

While developing, `run_tests.py dev --id D2 D5` scores only those practice cases. The exam is always
scored in full.

Agent cases have `expect`: `label`, `reply` (true/false), `todo` (true/false) and optional
regular expressions `reply_has`, `reply_lacks` and `action_has`.
