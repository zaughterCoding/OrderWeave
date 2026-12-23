"""Deterministic role-loop scripts, with no service or model client."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from agents.agent_loop import LoopError, run_tool_loop
from agents.retail_agent import RetailAgent
from agents.retail_multi_agent import (
    RetailBillingAgent, RetailEscalationAgent, RetailGeneralAgent, RetailTechnicalAgent,
)
from agents.retail_tools import RETAIL_READ_ONLY_TOOLS
from agents.tools import make_tool
from evaluation.retail_budget import BudgetStopExceeded, TurnRequestLimitExceeded


def call(tool, **args):
    return dict(type="tool_use", name=tool, input=args)


def read(i):
    return call("get_order_details", order_id=f"#W{i}")


def write(i):
    return call("cancel_pending_order", order_id=f"#W{i}")


class Script:
    def __init__(self, rounds, role=RetailGeneralAgent, **limits):
        self.executed = []
        replies = []
        tools = {}
        for i, batch in enumerate(rounds):
            blocks = batch if isinstance(batch, list) else [batch]
            replies.append(NS(content=[dict(b, id=f"{i}-{j}") for j, b in enumerate(blocks)]))
            for b in blocks:
                name = b["name"]
                schema = {k: {"type": "string"} for k in b["input"]}
                tools[name] = make_tool(name, "", schema, self.handle)
        replies.append(NS(content=[NS(type="text", text="done")]))
        self.create = AsyncMock(side_effect=replies)
        self.tools = tools
        self.agent = role.__new__(role)
        vars(self.agent).update(agent_type=NS(value="test"), language="en", _model="fake",
                                _client=NS(messages=NS(create=self.create)),
                                profile=NS(max_tokens=50, temperature=0),
                                max_tool_uses_per_response=1,
                                _knowledge_hit_count=lambda *_: 0, **limits)

    def handle(self, req, args):
        self.executed.append(args)
        return {"success": True}

    def run(self, stop_check=lambda *_: False):
        return asyncio.run(run_tool_loop(self.agent, NS(), [], self.tools, [],
                                         system="", stop_check=stop_check))


@pytest.mark.parametrize("first", [call("find_user_id_by_email", email="a@example.org"),
                                   call("list_all_product_types")])
def test_discovery(first):
    s = Script([first, call("get_user_details"), read(1), read(2), read(3),
                call("load_skill", name="orders"),
                *(call("get_product_details", product_id=str(i)) for i in range(7))],
               max_tool_rounds=10)
    assert s.run().content == "done"
    assert len(s.executed) == 13 and s.create.await_count == 14


def test_repeat_is_scoped_to_exact_call():
    s = Script([read(i) for i in (1, 2, 1, 1, 3)])
    result = s.run()
    assert s.executed == [read(i)["input"] for i in (1, 2, 1, 3)]
    trace = result.tool_traces[3]
    assert trace["not_executed"] and trace["blocked_by"] == "repeat_tool_call"
    assert trace["success"] is False and trace["result_success"] is False
    assert "reuse" in trace["error"].lower()
    assert any(x.get("blocked_by") == "repeat_tool_call" for x in result.spans)


def test_canonical_repeat_in_serial_batch():
    a = call("get_order_details", order_id="#W1", detail="item")
    b = call("get_order_details", detail="item", order_id="#W1")
    s = Script([[a, a, b]])
    assert s.run().tool_traces[-1]["blocked_by"] == "repeat_tool_call"
    assert len(s.executed) == 2


@pytest.mark.parametrize("tool,cap,reason", [(write, 6, "max_write_rounds"),
                                             (read, 16, "max_read_only_rounds")])
def test_final_answer_allowed_but_no_borrowing(tool, cap, reason):
    rounds = [tool(i) for i in range(cap)]
    assert Script(rounds).run().content == "done"
    s = Script(rounds + [tool(cap)])
    with pytest.raises(LoopError, match=reason) as err:
        s.run()
    assert len(s.executed) == cap and s.create.await_count == cap + 1
    assert err.value.result.spans[-1]["blocked_by"] == reason


def test_mixed_batch_charged_before_any_execution():
    s = Script([write(1), [read(1), write(2)]], max_write_rounds=1)
    with pytest.raises(LoopError, match="max_write_rounds"):
        s.run()
    assert s.executed == [write(1)["input"]]


def test_total_includes_final_answer():
    rounds = [read(i) for i in range(16)] + [write(i) for i in range(4)]
    assert Script(rounds[:-1]).run().content == "done"
    s = Script(rounds)
    with pytest.raises(LoopError, match="max_total_rounds"):
        s.run()
    assert s.create.await_count == len(s.executed) == 20


@pytest.mark.parametrize("error", [BudgetStopExceeded, TurnRequestLimitExceeded, TimeoutError])
def test_hard_stop(error):
    s = Script([read(1)])
    stop = error("stop")
    s.create.side_effect = stop
    with pytest.raises(error) as caught:
        s.run(lambda req, ex: ex is stop)
    assert caught.value is stop and s.create.await_count == 1 and not s.executed


def test_legacy():
    s = Script([read(1)] * 3, role=NS, max_tool_rounds=3)
    with pytest.raises(LoopError):
        s.run()
    assert len(s.executed) == s.create.await_count == 3


@pytest.mark.parametrize("role", [RetailAgent, RetailGeneralAgent, RetailTechnicalAgent,
                                  RetailBillingAgent, RetailEscalationAgent])
def test_retail_limits(role):
    assert set(role.read_only_tools) == set(RETAIL_READ_ONLY_TOOLS) | {
        "load_skill", "search_knowledge_base"}
    assert (role.max_read_only_rounds, role.max_write_rounds,
            role.max_total_rounds, role.max_repeat_same_call) == (16, 6, 20, 2)
