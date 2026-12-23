"""Deterministic, session-local projections of verified retail reads."""
import re
from decimal import Decimal
from typing import Optional

NOTE = ("Verified structured facts from business tool results; authoritative over summaries or assumptions. "
        "Never override these values with guesses (e.g. report recorded tracking_ids even on cancelled orders).")


def empty_tool_facts() -> dict:
    return {"orders": {}, "users": {}, "products": {}}


def _order(row):
    tracking = []
    for shipment in row.get("fulfillments") or []:
        ids = shipment.get("tracking_id") or []
        for value in [ids] if isinstance(ids, str) else ids:
            if isinstance(value, str) and value.strip():
                tracking.append(value.strip())
    items = [{k: item.get(k) for k in ("item_id", "name", "price", "options")}
             for item in row.get("items") or []]
    history = row.get("payment_history") or []
    paid = sum(Decimal(str(p["amount"])) * (-1 if p["transaction_type"] == "refund" else 1)
               for p in history if p.get("transaction_type") in ("payment", "refund"))
    return dict(order_id=row["order_id"], status=row.get("status"), address=row.get("address"),
                items=items, item_count=len(items), total_paid=float(paid),
                payment_methods=list(dict.fromkeys(p["payment_method_id"] for p in history
                                                   if p.get("payment_method_id"))),
                tracking_ids=list(dict.fromkeys(tracking)))


def _user(row):
    methods = [{"id": key, **{k: method[k] for k in ("source", "balance", "last_four") if k in method}}
               for key, method in (row.get("payment_methods") or {}).items()]
    return dict(user_id=row["user_id"], address=row.get("address"), payment_methods=methods,
                order_ids=row.get("orders") or [])


def _product(row):
    variants = row.get("variants") or {}
    available = sum(v.get("available") is True for v in variants.values())
    return dict(product_id=row["product_id"], name=row.get("name"), total_variants=len(variants),
                available_count=available, unavailable_count=len(variants) - available)


_READS = {"get_order_details": ("order", _order), "get_user_details": ("user", _user),
          "get_product_details": ("product", _product)}


def _record(facts, tool, result, turn, bound, expected=None):
    if tool not in _READS or not isinstance(result, dict) or result.get("success") is not True:
        return
    kind, project = _READS[tool]
    row = result.get(kind)
    if not isinstance(row, dict):
        return
    key = row.get(kind + "_id")
    if not key or (expected is not None and key != expected):
        return
    private = kind != "product"
    if private and (not bound or row.get("user_id") != bound):
        return
    fact = project(row)
    if kind == "product" and result.get("unavailable_variants_omitted"):
        for field in ("total_variants", "available_count", "unavailable_count"):
            fact[field] = result["summary"][field]
    if private:
        fact["owner_user_id"] = bound
    facts[kind + "s"][key] = dict(fact, source_tool=tool, turn=turn)


def record_tool_traces(facts, tool_traces, *, turn, bound_user_id) -> dict:
    for trace in tool_traces:
        if trace.get("success") is False or trace.get("result_success") is False:
            continue
        _record(facts, trace.get("tool_name") or trace.get("name"), trace.get("result"), turn, bound_user_id)
    return facts


def sync_after_writes(facts, events, *, turn, bound_user_id, fetch_order=None, fetch_user=None) -> dict:
    writes = [e for e in events if e.get("event_type") == "return_requested"
              or e.get("event_type", "").endswith("_executed")]
    if not writes:
        return facts

    def refresh(kind, key, fetch, *args):
        facts[kind + "s"].pop(key, None)
        if fetch and bound_user_id:
            try:
                result = fetch(*args)
            except Exception:
                # A committed write must never fall back to its pre-write snapshot.
                return
            _record(facts, f"get_{kind}_details", result, turn, bound_user_id, key)

    for oid in dict.fromkeys(e["order_id"] for e in writes if e.get("order_id")):
        refresh("order", oid, fetch_order, oid)
    refresh("user", bound_user_id, fetch_user)
    return facts


_STATUS = {"cancel": {"cancel", "cancelled", "canceled"}, "pending": {"pending"},
           "delivered": {"delivered"}, "return": {"return", "returns", "returned"},
           "exchange": {"exchange", "exchanges", "exchanged"}}


def select_tool_facts(facts, *, message, active_goals=(), pending=(), bound_user_id=None,
                      max_orders=4, max_products=3) -> Optional[dict]:
    words = set(re.findall(r"\w+", message.casefold()))
    view = {}
    orders = sorted((o for o in facts["orders"].values()
                     if bound_user_id and o["owner_user_id"] == bound_user_id),
                    key=lambda o: -o["turn"])
    refs = {str(g["order_id"]).lstrip("#").casefold() for g in (*active_goals, *pending) if g.get("order_id")}
    named = {o["order_id"].lstrip("#").casefold() for o in orders} & words
    explicit = named | refs | {w for w in words if re.fullmatch(r"w\d+", w)}
    if explicit:
        selected = [o for o in orders if o["order_id"].lstrip("#").casefold() in explicit]
        selected.sort(key=lambda o: o["order_id"].lstrip("#").casefold() not in named)
    else:
        statuses = tuple(s for s, terms in _STATUS.items() if words & terms)
        tracking = words & {"tracking", "track", "shipment"}
        if statuses:
            selected = [o for o in orders if o["status"] and o["status"].casefold().startswith(statuses)]
            if tracking:
                selected.sort(key=lambda o: not o["tracking_ids"])
        elif tracking:
            selected = [o for o in orders if o["tracking_ids"]]
        else:
            selected = orders[:1] if words & {"order", "orders", "item", "items"} else []
    if selected and max_orders > 0:
        view["orders"] = {o["order_id"]: o for o in selected[:max_orders]}

    user = facts["users"].get(bound_user_id)
    if (bound_user_id and user and user["owner_user_id"] == bound_user_id
            and words & {"address", "account", "profile", "payment", "payments", "card", "cards",
                         "gift", "balance", "paypal", "orders"}):
        view["users"] = {bound_user_id: user}

    products = facts["products"]
    matches = [pid for pid, p in products.items() if pid.casefold() in words
               or words.intersection(re.findall(r"\w+", (p["name"] or "").casefold()))]
    matches.sort(key=lambda pid: (pid.casefold() not in words, -products[pid]["turn"]))
    if matches and max_products > 0:
        view["products"] = {pid: products[pid] for pid in matches[:max_products]}
    return {"note": NOTE, **view} if view else None
