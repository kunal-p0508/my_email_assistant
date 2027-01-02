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
main.interrupt = lambda drafts: "approve"
JOHN = "John Doe <john.doe@company.com>"

ignore_cases = [
    # ---- Ignore: each borrows a signal that usually means notify or respond ----
    {
        "id": 13,  # newsletter full of John's topics
        "email": {
            "author": "API Weekly <digest@apiweekly.example>",
            "to": JOHN,
            "subject": "Is your authentication broken? 5 token mistakes",
            "email_thread": "This issue: refresh token pitfalls, fixing flaky builds and surviving production outages. You are receiving this because you subscribed. Unsubscribe at any time.",
        },
    },
    {
        "id": 14,  # phishing that imitates an access problem
        "email": {
            "author": "IT Helpdesk <support@c0mpany-secure.example>",
            "to": JOHN,
            "subject": "URGENT: your password expires in 1 hour",
            "email_thread": "Your account will be locked. Click the link below and enter your current password to keep access. Failure to act now will result in permanent suspension.",
        },
    },
    {
        "id": 15,  # cold pitch posing as a follow-up
        "email": {
            "author": "Leo Grant <leo@uptimehq.example>",
            "to": JOHN,
            "subject": "Re: your production outage",
            "email_thread": "Hi John, following up on my last note. When checkout goes down, every minute costs money. Can you do 15 minutes on Wednesday so I can show you our monitoring tool?",
        },
    },
    {
        "id": 16,  # cold recruiter with a direct question
        "email": {
            "author": "Nora Blake <nora@talentbridge.example>",
            "to": JOHN,
            "subject": "Are you open to a new role?",
            "email_thread": "Hi John, your backend experience stood out. I'm hiring a Staff Engineer for a well-funded startup. Could you reply with a good time to talk this week?",
        },
    },
    {
        "id": 17,  # automated marketing that looks like a system notice
        "email": {
            "author": "CloudBox <no-reply@cloudbox.example>",
            "to": JOHN,
            "subject": "Action required: your trial ends tomorrow",
            "email_thread": "Upgrade now to keep your premium features. Plans start at $12 a month. This is an automated message, please do not reply.",
        },
    },
    {
        "id": 18,  # social thread from a teammate
        "email": {
            "author": "Ravi Patel <ravi.patel@company.com>",
            "to": "All Staff <all@company.com>",
            "subject": "Re: Re: Friday lunch order",
            "email_thread": "I'm in for the veggie pizza. Also whoever took my mug, no questions asked if it comes back!",
        },
    },
    {
        "id": 19,  # mass announcement with a deadline
        "email": {
            "author": "People Team <people@company.com>",
            "to": "All Staff <all@company.com>",
            "subject": "Last chance: vote for the team T-shirt color",
            "email_thread": "Voting closes today at 5pm! Pick navy, green or gray using the form. Please don't reply to this email.",
        },
    },
    {
        "id": 20,  # reply-all with nothing to learn
        "email": {
            "author": "Priya Nair <priya.nair@company.com>",
            "to": "All Staff <all@company.com>",
            "subject": "Re: Welcome our new office manager",
            "email_thread": "Welcome aboard, Jordan! So happy to have you here.",
        },
    },
]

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
        label, called = self.run_graph(main.emails["absence"])
        self.assertEqual(label, "notify")
        self.assertIn("add_todo", called)
        # Reopen the file: the todo must have reached disk.
        with SqliteStore.from_conn_string(self.db) as reopened:
            self.assertTrue(tools.todo_items(reopened, main.profile["name"]))
        self.assertNotIn("write_email", called)
        self.assertNotIn("schedule_meeting", called)

    def test_respond_writes_a_reply(self):
        label, called = self.run_graph(main.emails["question"])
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
            first, second = main.emails["fyi"], main.emails["question"]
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
