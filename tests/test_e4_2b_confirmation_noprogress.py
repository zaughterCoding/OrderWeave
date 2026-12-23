"""Offline service tests using the unchanged 3B.1 scripted client and seed."""
import asyncio
import json
import re
from types import SimpleNamespace as NS

import pytest

from agents.retail_confirmation import classify_confirmations
from agents.retail_hooks import ConfirmationStopHook
from core.context_engine import ContextEngine
from test_e3_3b1_no_progress import ARGS, ORDER, REPEAT, SESSION, AgentResponse, AgentType, Fake

NEW = (ORDER, ARGS[1][:1], ARGS[2])
OTHER = "#W1514731"


@pytest.mark.parametrize("category,flag,expected", [
    ("unconditional_approve", False, "unconditional_approve"),
    ("explicit_reject", True, "explicit_reject"),
    ("param_change", True, "param_change"),
    ("conditional_approve", True, "conditional_approve"),
    ("clarification_question", True, "clarification_question"),
    ("ambiguous", True, "ambiguous"),
    (None, True, "unconditional_approve"),
    (None, False, "ambiguous"),
    ("unknown", True, "unconditional_approve"),
    ("unknown", "true", "ambiguous"),
])
def test_categories(category, flag, expected):
    async def create(**kwargs):
        item = dict(op_id="a", approved=flag, reason="why")
        if category:
            item["category"] = category
        return NS(content=[NS(type="text", text=json.dumps({"decisions": [item]}))])

    a, b = asyncio.run(classify_confirmations(NS(messages=NS(create=create)), "fake", "", "",
                                             [{"op_id": "a"}, {"op_id": "b"}]))
    assert a == dict(op_id="a", approved=expected == "unconditional_approve", category=expected, reason="why")
    assert b["category"] == "ambiguous" and b["approved"] is False


class Replay(Fake):
    category = "conditional_approve"
    attempt = False
    answer = "Please confirm the details."

    async def create(self, messages, **kwargs):
        reply = await super().create(messages, **kwargs)
        data = json.loads(reply.content[0].text)
        for item in data.get("decisions", []):
            if item["op_id"] == self.old:
                item.update(category=self.category, approved=True, reason="check fee")
            elif self.approve:
                item.update(category="unconditional_approve", approved=True)
        reply.content[0].text = json.dumps(data)
        return reply

    async def handle(self, request):
        if request.turn <= 2:
            return await super().handle(request)
        self.brief = request.retail_pending
        self.active = self.store.active_pending(*SESSION)
        reply = AgentResponse(AgentType.RETAIL, self.answer, True)
        if self.category in {"param_change", "explicit_reject"}:
            self.stale = self.store.submit_return(*SESSION, *ARGS, "Yes, proceed.")
            if self.category == "param_change":
                self.fresh = self.store.prepare_return(*SESSION, *NEW)
                self.early = self.store.submit_return(*SESSION, *NEW, "Yes, proceed.")
        elif self.attempt:
            result = self.store.submit_return(*SESSION, *ARGS, request.message)
            name = "return_delivered_order_items"
            hook, ctx = ConfirmationStopHook(), NS(state={})
            hook.post_tool(ctx, name, {}, result)
            reply.content = hook.stop_response(ctx) or self.answer
            reply.tool_traces.append(dict(tool_name=name, result=result, result_success=result["success"]))
        elif self.approve:
            self.executed = self.store.submit_return(*SESSION, *NEW, request.message)
        return reply


@pytest.fixture
def replay(tmp_path):
    f = Replay(tmp_path)
    f.start()
    f.old = f.store.active_pending(*SESSION)[0]["op_id"]
    return f


@pytest.mark.parametrize("category", ["param_change", "explicit_reject"])
def test_precise_invalidation(replay, category, monkeypatch):
    f = replay
    other = f.store.write_action(*SESSION, "cancel_pending_order",
                                 {"order_id": OTHER, "reason": "no longer needed"}, "")["op_id"]
    assert f.store.mark_pending_displayed(*SESSION, other, 2, False)
    engine = f.service.context_engine = ContextEngine(f.store)
    states = []
    original = engine.user_blocks

    def capture(turn, state, message):
        states.append(state)
        return original(turn, state, message)

    monkeypatch.setattr(engine, "user_blocks", capture)
    f.category = category
    assert f.send("Only return the first item" if category == "param_change" else "Don't return it").success
    assert [p["op_id"] for p in f.active] == [other]
    assert [p["op_id"] for p in f.brief] == [other]
    assert not f.stale["success"] and "return_requested" not in f.events
    cancelled = [e for e in f.store.list_events(*SESSION) if e["event_type"] == "return_cancelled"]
    assert [e["op_id"] for e in cancelled] == [f.old]
    invalid, = states[-1]["invalidated_pending"]
    assert invalid["op_id"] == f.old and invalid["category"] == category
    if category == "param_change":
        assert f.fresh["op_id"] != f.old and not f.early["success"]
        f.category, f.approve = "ambiguous", True
        assert f.send("Yes, proceed with the revised return.").success
        assert f.executed["action_status"] == "executed" and f.events.count("return_requested") == 1
        assert "invalidated_pending" not in states[-1]
        assert [p["op_id"] for p in f.store.active_pending(*SESSION)] == [other]


@pytest.mark.parametrize("category", ["conditional_approve", "clarification_question"])
def test_defer(replay, category):
    f = replay
    f.category = category
    f.send("What about the fee?")
    item, = f.brief
    assert item["confirmation_approved"] is False
    assert item["confirmation_category"] == category and item["confirmation_reason"] == "check fee"
    assert f.store.confirmation_decision(*SESSION, 3, f.old)["category"] == category
    assert f.store.active_pending(*SESSION)[0]["op_id"] == f.old
    assert "return_requested" not in f.events


def test_rejection_loop(replay):
    f = replay
    before = f.store.business_snapshot()
    f.attempt = True
    turns = [f.send("Only if there is no fee.") for _ in range(3)]
    assert [r.response_guard["no_progress_count"] for r in turns] == [1, 2, 3]
    assert turns[-1].response_guard["no_progress_action"] == "closed_and_handoff"
    assert turns[-1].escalated and f.events.count("return_rejected") == 3
    assert before == f.store.business_snapshot() and "return_requested" not in f.events


@pytest.mark.parametrize("question", ["Which headphones come in blue?", "Do you sell travel bags?"])
def test_switch(tmp_path, question):
    f = Replay(tmp_path, pending=False)
    f.start()
    for i in (1, 2):
        assert f.send("I won't share my address.").response_guard["no_progress_count"] == i
    f.answer = "Let me check the catalog for you."
    result = f.send(question)
    assert result.response == f.answer and not result.escalated
    assert "no_progress_action" not in result.response_guard


@pytest.mark.parametrize("language", ["en", "zh"])
def test_language(tmp_path, language):
    f = Fake(tmp_path, pending=False, language=language)
    f.start()
    for _ in range(3):
        closed = f.send(REPEAT)
    calls = f.calls
    repeated = f.send(REPEAT)
    assert closed.response_guard["no_progress_action"] == "closed_and_handoff"
    assert repeated.response_guard["no_progress_action"] == "already_closed_short_circuit"
    assert calls == f.calls
    for result in (closed, repeated):
        text = result.response.replace(closed.response_guard["handoff_id"], "")
        assert bool(re.search("[一-鿿]", text)) == (language == "zh")
        assert bool(re.search("[a-zA-Z]", text)) == (language == "en")
