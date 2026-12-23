"""Advisory ordering only. Authorization and execution stay in the retail tools."""
import re
from itertools import combinations

from mcp_tools.retail_domain import WRITE_KINDS
from mcp_tools.retail_store import normalize_order_id

ACTIVE = ("open", "awaiting_confirmation")
PENDING = {"pending", "pending (item modified)"}
EDITS = {"modify_address", "modify_payment", "modify_items"}
WRITE_TRANSITIONS = {
    "return": dict(required_statuses={"delivered"}, next_status="return requested",
                   mutually_exclusive={"exchange"}, invalidates={"return", "exchange"}),
    "exchange": dict(required_statuses={"delivered"}, next_status="exchange requested",
                     mutually_exclusive={"return"}, invalidates={"return", "exchange"}),
    "cancel": dict(required_statuses={"pending"}, next_status="cancelled",
                   mutually_exclusive=EDITS, invalidates=EDITS | {"cancel"}),
    "modify_items": dict(required_statuses={"pending"}, next_status="pending (item modified)",
                         recommends_after={"modify_address", "modify_payment"},
                         invalidates={"cancel", "modify_payment", "modify_items"}),
    "modify_address": dict(required_statuses=PENDING, next_status=None,
                           mutually_exclusive={"cancel"}, invalidates=set()),
    "modify_payment": dict(required_statuses=PENDING, next_status=None, single_payment=True,
                           mutually_exclusive={"cancel"}, invalidates={"modify_payment"}),
    "modify_user_address": dict(required_statuses=None, next_status=None, entity_scope="user", invalidates=set()),
}


def classify_payment_scope(quote, summary, message, active_order_kinds):
    """Planner summaries may narrow scope but cannot establish independent intent."""
    kinds = set(active_order_kinds)
    evidence = f"{quote} {message}".casefold()
    if re.search(r"(?:whole|entire|full) order|original payment method for (?:the|this) order|整单|整笔订单", evidence):
        return "standalone_order_payment"
    text = f"{evidence} {summary}".casefold()
    if re.search(r"difference|(?:additional|extra) (?:fees?|costs?|charges?|amount)|差价|额外费用", text):
        return ("exchange_difference" if "exchange" in kinds or "exchange" in text or "换货" in text
                else "item_change_difference")
    if re.search(r"refund|reimburse|money back|退款", text):
        return "refund_destination"
    if kinds & {"modify_items", "exchange", "return"}:
        return "ambiguous"
    return "standalone_order_payment"


def active_order_goals(goals):
    for goal in goals:
        kind = goal.get("kind")
        oid = normalize_order_id(goal.get("order_id"))
        if (oid and goal.get("status") in ACTIVE and kind in WRITE_TRANSITIONS
                and WRITE_TRANSITIONS[kind].get("entity_scope") != "user"):
            yield oid, kind, goal


def _mismatch(kind, order):
    spec = WRITE_TRANSITIONS[kind]
    status = order.get("status")
    if status and status not in spec["required_statuses"]:
        reason = f"Order is {status}. Expected {', '.join(sorted(spec['required_statuses']))}."
        if kind == "exchange" and status == "pending":
            reason += " Use modify_pending_order_items for pending item changes."
        return reason
    history = order.get("payment_history")
    if spec.get("single_payment") and history is not None:
        if len(history) != 1 or history[0].get("transaction_type", "payment") != "payment":
            return "payment_history must contain exactly one payment."
    return None


def analyze_entity_goals(plan, orders_by_id=None):
    groups = {}
    rows = []
    for oid, kind, goal in active_order_goals(plan.get("goals") or []):
        if kind == "modify_payment" and (goal.get("needs_clarification")
                                         or goal.get("independent_intent") is False):
            rows.append(dict(type="scope_ambiguity", order_id=oid, kind=kind,
                             guidance="Clarify difference or refund versus whole order payment."))
            continue
        groups.setdefault(oid, set()).add(kind)
    for oid, kinds in groups.items():
        order = (orders_by_id or {}).get(oid, {})
        eligible = []
        for kind in sorted(kinds):
            reason = _mismatch(kind, order)
            if reason:
                rows.append(dict(type="precondition_mismatch", order_id=oid, kind=kind, reason=reason))
            else:
                eligible.append(kind)
        for a, b in combinations(eligible, 2):
            for first, second in ((a, b), (b, a)):
                spec = WRITE_TRANSITIONS[second]
                if first in spec.get("mutually_exclusive", ()):
                    rows.append(dict(type="mutually_exclusive", order_id=oid, kinds=[a, b],
                                     guidance="Clarify which one the customer wants."))
                    break
                if first in spec.get("recommends_after", ()):
                    rows.append(dict(type="ordered_dependency", order_id=oid, before=first, after=second))
                    break
    return rows


def check_prepare_dependency(tool_name, args, active_goals, orders_by_id=None, nudged_signatures=(), *, english=True):
    kind = WRITE_KINDS.get(tool_name)
    oid = normalize_order_id(args.get("order_id"))
    if not oid or not kind or kind == "modify_user_address":
        return None, None
    goals = [g for key, _, g in active_order_goals(active_goals) if key == oid]
    if not goals:
        return None, None
    # The proposed prepare may not yet be on the checklist.
    goals.append(dict(order_id=oid, kind=kind, status="open"))
    rows = analyze_entity_goals({"goals": goals}, orders_by_id)
    for row in rows:
        if kind in row.get("kinds", ()):
            a, b = row["kinds"]
            signature = f"{oid}:exclusive:{a}:{b}"
            if signature in nudged_signatures:
                return None, None
            return signature, (f"Clarify with the customer which to keep for {oid}. {a} and {b} are mutually exclusive."
                               if english else f"{oid} 的 {a} 与 {b} 互斥，请先向用户确认保留哪一项。")
    if kind in {"modify_items", "exchange", "return", "modify_payment"} and any(
            r["type"] == "scope_ambiguity" for r in rows):
        signature = f"{oid}:scope_ambiguity"
        if signature not in nudged_signatures:
            return signature, (f"Clarify whether {oid} concerns only the difference or refund, or the whole "
                               "order payment. Do not prepare a whole order change without explicit intent."
                               if english else f"请澄清 {oid} 仅涉及差价或退款，还是整单支付。未明确前不要准备整单支付变更。")
    prior = [r["before"] for r in rows if r.get("after") == kind]
    if prior:
        signature = f"{oid}:before:{','.join(prior)}:{kind}"
        if signature not in nudged_signatures:
            names = ", ".join(prior)
            return signature, (f"For {oid}, complete {names} before preparing {kind}."
                               if english else f"请先完成 {oid} 的 {names}，再准备 {kind}。")
    return None, None


def reverify_plan_goals(plan, orders_by_id):
    goals = [dict(g) for g in plan.get("goals", [])]
    for oid, kind, goal in active_order_goals(goals):
        order = orders_by_id.get(oid)
        if order and order.get("status"):
            if _mismatch(kind, order):
                goal["blocked_by_status"] = order["status"]
            else:
                goal.pop("blocked_by_status", None)
    return {**plan, "goals": goals}
