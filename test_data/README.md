# Test data

| File | Cases | Use | Scored by |
|---|---|---|---|
| `agent_dev.json` | D1-D6 | Practice: read the failures and tune the prompts on these. | `eval_agent.py dev` |
| `agent_eval.json` | E1-E12 | Exam: only for scoring. Never copy their wording into a prompt, and don't tune on their failures. | `eval_agent.py exam` |
| `triage_eval.json` | 12 | Exam for the router. Decide each `expected` label before running the model. | `eval_triage.py` |

Agent cases have `expect`: `label`, `reply` (true/false), `todo` (true/false) and optional
regular expressions `reply_has`, `reply_lacks` and `action_has`.
