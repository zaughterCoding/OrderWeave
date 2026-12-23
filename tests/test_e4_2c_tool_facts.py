"""Offline structured evidence tests with scripted turns and local SQLite."""
import asyncio
import json

import pytest

from core.context_engine import ContextEngine
from test_e3_3b1_no_progress import AgentResponse, AgentType, Fake, ORDER, SESSION


def trace(kind, **row):
    return {"tool_name": f"get_{kind}_details", "success": True, "result_success": True,
            "result": {"success": True, kind: row}}


def order(i=1, owner="u", **fields):
    return trace("order", order_id=f"#W{i}", user_id=owner, status="cancelled",
                 fulfillments=[{"tracking_id": ["286422338955"]}], **fields)


def state(context):
    return json.loads(context["user_content"][0]["text"].split("\n", 1)[1])


def test_turn_twelve_after_elision(tmp_path):
    f = Fake(tmp_path)
    f.service.plan_client = None
    engine = f.service.context_engine = ContextEngine(f.store, budget_tokens=2000, keep_recent_turns=1)
    run = asyncio.run
    first = run(f.service._prepare_turn("look up", *SESSION))
    assert "tool_facts" not in state(first)
    f.store.find_user_by_name_zip(*SESSION, "Sofia", "Ito", "19169")
    read = order(owner=f.store.bound_user_id(*SESSION), blob="x" * 20000)
    first["request"].transcript.append({
        "assistant": [{"type": "tool_use", "name": read["tool_name"], "id": "t", "input": {}}],
        "results": [{"type": "tool_result", "tool_use_id": "t", "content": json.dumps(read["result"])}]})
    response = AgentResponse(AgentType.RETAIL, "OK", True)
    response.tool_traces.append(read)
    run(f.service._finish_turn(first, response))
    for _ in range(10):
        f.send("hello")
    ctx = run(f.service._prepare_turn("Tracking number for the cancelled order?", *SESSION))
    assert ctx["turn"] == 12
    assert f.store.context_state(*SESSION)["elided_upto_turn"] >= 1
    history = json.dumps(engine.history(*SESSION, [read["tool_name"]]))
    assert "elided" in history and "286422338955" not in history
    view = state(ctx)["tool_facts"]
    fact = view["orders"]["#W1"]
    assert fact["status"] == "cancelled" and fact["tracking_ids"] == ["286422338955"]
    assert fact["source_tool"] == read["tool_name"] and fact["turn"] == 1
    assert "authoritative" in view["note"] and "Never override" in view["note"]
    assert "blob" not in str(view) and "user_facts" not in state(ctx)


def test_session_and_summary(tmp_path):
    from memory import tool_facts as tf
    store = Fake(tmp_path).store
    facts = tf.record_tool_traces(tf.empty_tool_facts(), [order()], turn=1, bound_user_id="u")
    summary = {"summary": {"text": "unverified", "upto_turn": 1}}
    store.save_context_state(*SESSION, summary)
    store.save_tool_facts(*SESSION, facts)
    assert store.context_state(*SESSION) == summary
    assert store.task_facts(*SESSION)[0] == []
    store.save_context_state(*SESSION, {})
    assert store.tool_facts(*SESSION) == facts
    assert store.tool_facts("other", SESSION[1]) == store.tool_facts(SESSION[0], "other") == tf.empty_tool_facts()


def test_selective_orders():
    from memory import tool_facts as tf
    facts = tf.empty_tool_facts()
    for i in range(1, 7):
        facts = tf.record_tool_traces(facts, [order(i)], turn=i, bound_user_id="u")

    def select(message="", **kwargs):
        return tf.select_tool_facts(facts, message=message, bound_user_id="u", **kwargs)

    ref = [{"order_id": "#W2"}]
    for view in (select("Track W2"), select(active_goals=ref), select(pending=ref)):
        assert list(view["orders"]) == ["#W2"]
        assert len(json.dumps(view)) < len(json.dumps(facts)) / 2
    assert len(select("canceled", max_orders=2)["orders"]) == 2
    assert list(select("my items")["orders"]) == ["#W6"]
    assert select("hello") is None and select("track #W1234567") is None


@pytest.mark.parametrize("bound", [None, "other"])
def test_private_reads_and_public_counts(bound):
    from memory import tool_facts as tf
    reads = [order(), trace("user", user_id="u"), dict(order(2), result_success=False),
             dict(order(3), success=False), order(4, owner="foreign")]
    reads += [trace("product", product_id=str(i), name="Desk Lamp", user_id="secret",
                    variants={"a": {"available": True}, "b": {"available": False}}) for i in range(5)]
    facts = tf.record_tool_traces(tf.empty_tool_facts(), reads, turn=3, bound_user_id="u")
    assert list(facts["orders"]) == ["#W1"]
    hidden = tf.record_tool_traces(tf.empty_tool_facts(), reads[:2], turn=3, bound_user_id=bound)
    assert not hidden["orders"] and not hidden["users"]
    view = tf.select_tool_facts(facts, message="address #W1 lamp", bound_user_id=bound)
    assert not view.get("orders") and not view.get("users")
    assert len(view["products"]) == 3
    assert view["products"]["0"] == dict(product_id="0", name="Desk Lamp", total_variants=2,
                                         available_count=1, unavailable_count=1,
                                         source_tool="get_product_details", turn=3)


@pytest.mark.parametrize("event", ["return_requested", "exchange_executed", "cancel_executed",
                                   "modify_items_executed", "modify_address_executed",
                                   "modify_payment_executed", "modify_user_address_executed"])
def test_refresh_or_remove(event):
    from memory import tool_facts as tf
    def rows(value):
        return [trace("order", user_id="u", order_id="#W1", status="pending" if value == 1 else "cancelled",
                      address={"zip": value}, items=[{"item_id": str(value), "price": value}],
                      payment_history=[dict(payment_method_id=str(value), amount=value, transaction_type="payment")]),
                trace("user", user_id="u", address={"zip": value}, orders=["#W1"],
                      payment_methods={"gift": {"source": "gift_card", "balance": value}})]

    facts = tf.record_tool_traces(tf.empty_tool_facts(), rows(1) + [order(2)], turn=1, bound_user_id="u")
    oid = None if event == "modify_user_address_executed" else "#W1"
    events = [dict(event_type=event, order_id=oid)]
    live, profile = rows(2)
    updated = tf.sync_after_writes(facts, events, turn=2, bound_user_id="u",
                                   fetch_order=lambda key: live["result"], fetch_user=lambda: profile["result"])
    user = tf.select_tool_facts(updated, message="gift card", bound_user_id="u")["users"]["u"]
    assert user["address"] == {"zip": 2} and user["payment_methods"][0]["balance"] == 2
    assert user["order_ids"] == ["#W1"]
    if oid:
        row = updated["orders"][oid]
        assert row["status"] == "cancelled" and row["address"] == {"zip": 2}
        assert row["items"][0]["item_id"] == "2" and row["payment_methods"] == ["2"]
        assert row["total_paid"] == 2 and row["turn"] == 2
    cleared = tf.sync_after_writes(updated, events, turn=3, bound_user_id="u",
                                   fetch_order=lambda key: order(2)["result"], fetch_user=lambda: 1 / 0)
    assert not cleared["users"] and "#W2" in cleared["orders"]
    assert ("#W1" in cleared["orders"]) == (oid is None)


def test_real_return_event_overrides_read(tmp_path):
    f = Fake(tmp_path)
    f.service.context_engine = ContextEngine(f.store)
    f.start()
    f.read = True
    f.send("Wait while I check.")
    assert f.store.tool_facts(*SESSION)["orders"][ORDER]["status"] == "delivered"
    f.read = False
    f.approve = f.submit = True
    f.send("Yes, please proceed.")
    ctx = asyncio.run(f.service._prepare_turn(ORDER, *SESSION))
    assert state(ctx)["tool_facts"]["orders"][ORDER]["status"] == "return requested"
