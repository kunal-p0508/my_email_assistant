# my_email_assistant
My EA who reads my emails and responds.

A LangGraph assistant that sorts each email into `ignore`, `notify` or `respond`. For `notify` and
`respond` emails, an agent replies or adds an item to a todo list. If it finishes without sending the
reply (`respond`) or saving the todo (`notify`), it is reminded until it does, or until the run hits the recursion limit and stops with an error.

## Setup

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --python .venv/bin/python
ollama pull qwen3.6:27b
ollama pull nomic-embed-text    # for past_emails.py
```

Tracing is optional. `main.py` sends traces to a [Phoenix](https://phoenix.arize.com) server on
`localhost:4317`. The server is not in `requirements.txt`; without it, everything still runs.

## Run

```bash
.venv/bin/python main.py
```

This processes the sample emails in `data/sample_emails.json` and prints the todo list. The list is saved in
`todos.sqlite` and kept between runs, with one item per sender and subject. Delete the file to start
again.

## Change how it behaves

| To change | Edit |
|---|---|
| How one person wants replies and todos handled | `memory/<name>/preferences.md` |
| What counts as ignore, notify or respond | `prompts/triage_rules.md` |
| Who the assistant works for | `profile` in `user_profile.py` |
| The structure of the prompts | `prompts/*.md` |

`<name>` is `profile["name"]` in lower case. In the markdown files, `{name}` is filled in by code, so
write a literal brace as `{{` or `}}`. Files are read at startup.

## Test and evaluate

Tests in `tests/` pass or fail. Evaluations in `evals/` score the model's answers. Run both from the
project root:

```bash
.venv/bin/python run_tests.py unit                 # tests of the graph, routing and todo list
.venv/bin/python run_tests.py triage               # score the router
.venv/bin/python run_tests.py triage dev           # score the router on its practice emails
.venv/bin/python run_tests.py triage dev --id T5 -v  # only this one, with the reasoning
.venv/bin/python run_tests.py dev                  # score the agent on the practice emails
.venv/bin/python run_tests.py dev --id D2 D5 -v    # only these practice emails, with replies
.venv/bin/python run_tests.py exam                 # score the agent on the exam emails
.venv/bin/python run_tests.py all                  # unit, triage and dev
```

Tune on the practice emails only; see [evals/data/README.md](evals/data/README.md). Model output varies
between runs, so an agent score can move by a case or two without any change.
