import pytest

from agents.retail_plan import apply_ops, empty_plan, plan_view
from test_e4_2a_state_guard import context, prepare, goal


def propose(text, other=None):
    adds = [dict(kind=k, quote=text, order_id="#W1") for k in ("modify_payment", other) if k]
    return apply_ops(empty_plan(), {"add": adds}, text, "#W1", 1, 0)


@pytest.mark.parametrize("kind,text", [
    ("modify_items", "PayPal for the price difference"),
    ("modify_items", "gift card for any extra charges"),
    ("exchange", "charge the difference to my card"),
    ("return", "refund to my card"),
])
def test_ancillary(kind, text):
    result = propose(text, kind)
    assert result["rejected"][0]["reason"] == "ancillary_payment_parameter"
    assert [g["kind"] for g in result["plan"]["goals"]] == [kind]
    assert prepare(context(result["plan"]["goals"]), kind) is None


@pytest.mark.parametrize("other", ["modify_items", "exchange", "return"])
def test_ambiguous(other):
    plan = propose("prefer PayPal instead of gift card", other)["plan"]
    payment = plan["goals"][0]
    assert payment["needs_clarification"] and not payment["independent_intent"]
    assert plan_view(plan)["constraints"][0]["type"] == "scope_ambiguity"
    ctx = context(plan["goals"])
    hint = prepare(ctx, other)
    assert "difference" in hint and "complete modify_payment" not in hint
    assert prepare(ctx, other) is None


@pytest.mark.parametrize("other", [None, "modify_items"])
def test_independent(other):
    goals = propose("change payment for the entire order", other)["plan"]["goals"]
    assert goals[0]["scope"] == "standalone_order_payment" and goals[0]["independent_intent"]
    assert prepare(context(goals), "modify_payment") is None
    assert "modify_address" in prepare(context([goal("modify_address")]), "modify_items")
