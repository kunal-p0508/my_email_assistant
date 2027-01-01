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
```

Tracing is optional. `main.py` sends traces to a [Phoenix](https://phoenix.arize.com) server on
`localhost:4317`. The server is not in `requirements.txt`; without it, everything still runs.

## Run

```bash
.venv/bin/python main.py
```

This processes the sample emails in `main.py` and prints the todo list. The list is saved in
`todos.sqlite` and kept between runs, with one item per sender and subject. Delete the file to start
again.

## Change how it behaves

| To change | Edit |
|---|---|
| How one person wants replies and todos handled | `memory/<name>/preferences.md` |
| What counts as ignore, notify or respond | `triage_rules` in `main.py` |
| Who the assistant works for | `profile` in `main.py` |
| The structure of the prompts | `prompts/*.md` |

`<name>` is `profile["name"]` in lower case. In the markdown files, `{name}` is filled in by code, so
write a literal brace as `{{` or `}}`. Files are read at startup.

## Test and evaluate

```bash
.venv/bin/python -m unittest test_triage            # tests of the whole graph and the todo list
.venv/bin/python eval_triage.py                     # score the router
.venv/bin/python eval_agent.py dev                  # score the agent on the practice emails
.venv/bin/python eval_agent.py dev --id D2 D5 -v    # only these practice emails, with replies
.venv/bin/python eval_agent.py exam                 # score the agent on the exam emails
```

Tune on the practice emails only; see [test_data/README.md](test_data/README.md). Model output varies
between runs, so an agent score can move by a case or two without any change.
