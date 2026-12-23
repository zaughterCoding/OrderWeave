from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents import retail_hooks as hooks
from agents.retail_agent import RetailService
from agents.retail_plan import plan_view
from agents.retail_tools import is_execution_attempt
from mcp_tools.retail_domain import WRITE_KINDS, canonical_args

TOOLS = {kind: name for name, kind in WRITE_KINDS.items()}


def goal(kind, order="#W1", status="open"):
    return dict(id=f"{order}-{kind}", kind=kind, order_id=order, status=status)


def context(goals, status="pending"):
    req = SimpleNamespace(retail_plan=goals, retail_pending=[], plan_dependency_nudged=[],
                          retail_orders_by_id={"#W1": {"status": status}})
    return SimpleNamespace(req=req, state={}, agent=SimpleNamespace(language="en"))


def prepare(ctx, kind, **args):
    return hooks.OperationDependencyHook().pre_tool(ctx, TOOLS[kind], {"order_id": "w1", **args})


@pytest.mark.parametrize("first", ["modify_address", "modify_payment"])
def test_ordering(first):
    goals = [goal(first, status="awaiting_confirmation"), goal("modify_items")]
    ctx = context(goals)
    assert prepare(ctx, first) is None
    message = prepare(ctx, "modify_items")
    assert message.index(first) < message.index("modify_items")
    assert plan_view(dict(goals=goals))["constraints"][0]["type"] == "ordered_dependency"
    goals[0]["status"] = "done"
    assert prepare(context(goals), "modify_items") is None


@pytest.mark.parametrize("left,right,status", [
    ("return", "exchange", "delivered"), ("cancel", "modify_address", "pending"),
    ("cancel", "modify_items", "pending"), ("cancel", "modify_payment", "pending"),
])
def test_exclusion(left, right, status):
    goals = [goal(left), goal(right)]
    assert [c["type"] for c in plan_view(dict(goals=goals))["constraints"]] == ["mutually_exclusive"]
    ctx = context(goals, status)
    assert "clarify" in prepare(ctx, right).lower()
    assert prepare(ctx, right) is None
    ctx.state.clear()
    assert prepare(ctx, left) is None
    goals[0]["status"] = "dropped"
    assert prepare(context(goals, status), right) is None


def test_pending_exchange():
    row, = plan_view(dict(goals=[goal("exchange")]), {"#W1": {"status": "pending"}})["constraints"]
    assert row["type"] == "precondition_mismatch"
    assert all(term in str(row) for term in ("pending", "delivered", "modify_pending_order_items"))


@pytest.mark.parametrize("other", [goal("modify_address", "#W2"), goal("modify_user_address"),
                                   goal("modify_payment", status="expired"), goal("cancel", status="stopped")])
def test_independent(other):
    goals = [goal("modify_items"), other]
    assert prepare(context(goals), "modify_items") is None
    assert "constraints" not in plan_view(dict(goals=goals))


def test_execution_bypass():
    args = dict(order_id="#W1", reason="ordered by mistake")
    ctx = context([goal("cancel"), goal("modify_address")])
    ctx.req.retail_pending = [dict(kind="cancel", status="displayed", args=canonical_args("cancel", args))]
    assert is_execution_attempt(TOOLS["cancel"], args, ctx.req.retail_pending)
    assert prepare(ctx, "cancel", **args) is None
    assert not ctx.req.plan_dependency_nudged


def test_single_goal_and_payment_history():
    plan = dict(goals=[goal("modify_payment")])
    assert plan_view(plan, {"#W1": dict(status="pending", payment_history=[{}])}) == plan_view(plan)
    assert "constraints" not in plan_view(plan)
    order = dict(status="pending (item modified)", payment_history=[{}, {}])
    assert "payment_history" in str(plan_view(plan, {"#W1": order})["constraints"])
    assert prepare(context(plan["goals"], order["status"]), "modify_items") is None


def test_refresh_after_execution():
    service = object.__new__(RetailService)
    store = service.store = Mock()
    other = goal("exchange", "#W2")
    plan = dict(goals=[goal("return"), goal("exchange"), other])
    store.request_plan.return_value = plan, 3
    store.list_events.return_value = [dict(event_id=1, event_type="return_requested", order_id="#W1", op_id="op")]
    store.bound_user_id.return_value = "owner"
    store.get_order_details.side_effect = [
        dict(success=True, order=dict(user_id="owner", status="return requested")),
        dict(success=True, order=dict(user_id="owner", status="delivered"))]
    result = service._refresh_plan("client", "conv", [], dependency_nudged=["sig"])
    assert result["dependency_nudged"] == ["sig"]
    assert result["goals"][0]["status"] == "done"
    assert result["goals"][2] == other
    assert plan_view(result)["items"][1]["blocked_by_status"] == "return requested"
    store.save_request_plan.assert_called_once_with("client", "conv", result, 3)
    from agents.retail_state_guard import reverify_plan_goals
    updated = reverify_plan_goals(result, {"#W1": {"status": "delivered"}})
    assert "blocked_by_status" not in updated["goals"][1]


def test_bound_scope():
    service = object.__new__(RetailService)
    store = service.store = Mock()
    plan = dict(goals=[goal("exchange"), goal("return", "#W2", "done"), goal("modify_user_address", "#W3")])
    assert not service._known_orders_by_id("client", "conv", None, plan)
    store.get_order_details.assert_not_called()
    store.bound_user_id.return_value = "owner"
    store.get_order_details.return_value = dict(success=True, order=dict(user_id="other", status="pending"))
    assert not service._known_orders_by_id("client", "conv", "owner", plan)
    store.get_order_details.assert_called_once_with("client", "conv", "#W1")


@pytest.mark.parametrize("factory", [hooks.single_agent_hooks, hooks.role_hooks])
def test_registration(factory):
    chain = factory()
    guard = next(h for h in chain if isinstance(h, hooks.OperationDependencyHook))
    assert guard.advisory and isinstance(chain[chain.index(guard) - 1], hooks.SkillGateHook)
