"""Triage tests: the router on its own, then the whole graph. Kept apart from the eval set."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.sqlite import SqliteStore

import main
import tools
from schemas import State
from utils import load_sample_emails, load_test_data
main.interrupt = lambda drafts: "approve"
ignore_cases = load_test_data("ignore_cases")  # each borrows a signal of notify or respond
samples = load_sample_emails()

class GraphTests(unittest.TestCase):
    def setUp(self):
        # A fresh database per test, so tests never touch the real todos.sqlite.
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.db = str(Path(folder) / "todos.sqlite")
        store = self.enterContext(SqliteStore.from_conn_string(self.db))
        store.setup()
        self.enterContext(patch.object(main.graph, "store", store))

    def run_graph(self, email):
        """Return the label and the names of the tools the agent called."""
        final = main.graph.invoke(
            {"email_input": email, "messages": []}, main.config
        )
        called = [
            call["name"]
            for message in final["messages"]
            for call in getattr(message, "tool_calls", [])
        ]
        return final["label"], called

    def test_ignore_calls_no_tools(self):
        for case in ignore_cases:
            with self.subTest(id=case["id"], subject=case["email"]["subject"]):
                self.assertEqual(self.run_graph(case["email"]), ("ignore", []))

    def test_notify_adds_todo_and_sends_nothing(self):
        label, called = self.run_graph(samples["absence"])
        self.assertEqual(label, "notify")
        self.assertIn("add_todo", called)
        # Reopen the file: the todo must have reached disk.
        with SqliteStore.from_conn_string(self.db) as reopened:
            self.assertTrue(tools.todo_items(reopened, main.profile["name"]))
        self.assertNotIn("write_email", called)
        self.assertNotIn("schedule_meeting", called)

    def test_respond_writes_a_reply(self):
        label, called = self.run_graph(samples["question"])
        self.assertEqual(label, "respond")
        self.assertIn("write_email", called)


class AfterAgentTests(unittest.TestCase):
    """Routing after the agent, with hand-built messages, so no model is needed."""

    def route(self, label, *messages):
        return main.after_agent({"label": label, "messages": list(messages)})

    def result(self, name, status="success"):
        return ToolMessage("", name=name, tool_call_id="1", status=status)

    def test_pending_tool_calls_run_first(self):
        call = {"name": "write_email", "id": "1", "args": {}}
        self.assertEqual(self.route("respond", AIMessage("", tool_calls=[call])), "approve_email")

    def test_required_tool_depends_on_label(self):
        done = AIMessage("Done")
        self.assertEqual(self.route("respond", self.result("write_email"), done), END)
        self.assertEqual(self.route("respond", self.result("add_todo"), done), "remind")
        self.assertEqual(self.route("notify", self.result("add_todo"), done), END)
        self.assertEqual(self.route("notify", done), "remind")

    def test_failed_tool_call_does_not_count(self):
        failed = self.result("write_email", status="error")
        self.assertEqual(self.route("respond", failed, AIMessage("Sorry")), "remind")

    def test_reminds_again_if_ignored(self):
        reminder = HumanMessage("send it")
        self.assertEqual(self.route("respond", reminder, AIMessage("No")), "remind")

class TodoStoreTests(unittest.TestCase):
    """Calls add_todo through a ToolNode with scripted arguments, so no model is needed."""

    def test_one_todo_per_sender_and_subject(self):
        with SqliteStore.from_conn_string(":memory:") as store:
            store.setup()
            builder = StateGraph(State)
            builder.add_node("tools", ToolNode([tools.add_todo]))
            builder.add_edge(START, "tools")
            graph = builder.compile(store=store)
            first, second = samples["fyi"], samples["question"]
            for email, summary in [(first, "old wording"), (first, "new wording"), (second, "other")]:
                call = {"name": "add_todo", "id": "1", "args": {"summary": summary, "action": "None"}}
                graph.invoke(
                    {"email_input": email, "messages": [AIMessage("", tool_calls=[call])]},
                    main.config,
                )
            items = tools.todo_items(store, main.profile["name"])
        self.assertEqual(len(items), 2)
        self.assertIn("new wording", " ".join(items))
        self.assertNotIn("old wording", " ".join(items))


if __name__ == "__main__":
    unittest.main()
