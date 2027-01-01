"""Scripted stand-ins for an LLM so both versions run with no API key. Skip this file."""
import json
from typing import Any

from shared import fake_agent_step, fake_triage


def langchain_fake():
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langchain_core.runnables import RunnableLambda

    class Fake(BaseChatModel):
        @property
        def _llm_type(self): return "scripted"

        def bind_tools(self, tools, **kw): return self

        def with_structured_output(self, schema, **kw):
            return RunnableLambda(lambda msgs: schema(**fake_triage(msgs[-1]["content"])))

        def _generate(self, messages, stop=None, run_manager=None, **kw):
            n = sum(isinstance(m, ToolMessage) for m in messages)
            step = fake_agent_step(n)
            msg = AIMessage(step) if isinstance(step, str) else AIMessage(
                "", tool_calls=[{"name": step[0], "args": step[1], "id": f"call_{n}"}])
            return ChatResult(generations=[ChatGeneration(message=msg)])

    return Fake()


def strands_fake():
    from strands.models import Model

    class Fake(Model):
        def get_config(self) -> Any: return {}
        def update_config(self, **kw): pass
        async def structured_output(self, output_model, prompt, system_prompt=None, **kw):
            yield {"output": output_model(**fake_triage(str(prompt)))}

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kw):
            names = [t["name"] for t in tool_specs or []]
            blocks = [b for m in messages for b in m["content"]]
            n = sum("toolResult" in b for b in blocks)
            step = (("Triage", fake_triage(str(messages))) if "Triage" in names
                    else fake_agent_step(n))
            yield {"messageStart": {"role": "assistant"}}
            if isinstance(step, str):
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": step}}}
            else:
                yield {"contentBlockStart": {"start": {"toolUse": {
                    "name": step[0], "toolUseId": f"call_{n}"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {
                    "input": json.dumps(step[1])}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn" if isinstance(step, str) else "tool_use"}}

    return Fake()
