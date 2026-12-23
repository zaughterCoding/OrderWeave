"""Offline retail previews using a small synthetic seed."""
import hashlib
import json
from decimal import Decimal

import pytest

from mcp_tools import retail_store

RETURN = "return_delivered_order_items"
EXCHANGE = "exchange_delivered_order_items"
MODIFY = "modify_pending_order_items"
GIFT = "gift_card_1"
CARD = "credit_card_1"
OLD = {"color": "blue", "size": "M"}


@pytest.fixture
def build(tmp_path, monkeypatch):
    def create(status="delivered", available=True, refund=False):
        user = {"user_id": "u", "email": "u@example.org", "address": {"zip": "12345"},
                "payment_methods": {
            CARD: {"source": "credit_card"}, GIFT: {"source": "gift_card", "balance": 50.10}}}
        variants = {
            key: dict(item_id=key, price=price, available=available and key != "d",
                      options={"color": color, "size": "M"})
            for key, price, color in [("a", 10.10, "blue"), ("b", 12.30, "red"),
                                      ("c", 8.80, "green"), ("d", 0.01, "white")]
        }
        product = dict(product_id="p", name="Shirt", variants=variants)
        items = [dict(product_id="p", name="Shirt", item_id=key, price=variants[key]["price"],
                      options=variants[key]["options"]) for key in ("a", "b")]
        history = [dict(transaction_type="payment", amount=22.40, payment_method_id=CARD)]
        if refund:
            history.append(dict(transaction_type="refund", amount=10.10, payment_method_id=CARD))
        order = dict(order_id="#W1", user_id="u", status=status, items=items, payment_history=history)
        data = dict(users={"u": user}, products={"p": product}, orders={"#W1": order})
        monkeypatch.setattr(retail_store, "EXPECTED_SEED_COUNTS", {k: 1 for k in data})
        path = tmp_path / "seed.json"
        path.write_text(json.dumps(data), encoding="utf8")
        store = retail_store.RetailStore(tmp_path / "test.db", path,
                                         hashlib.sha256(path.read_bytes()).hexdigest(), "en")
        store.begin_turn("u", "c")
        assert store.find_user_by_email("u", "c", user["email"])["success"]
        return store, product, order
    return create


@pytest.mark.parametrize("available,count,low,high", [(True, 3, 8.80, 12.30), (False, 0, None, None)])
def test_product(build, available, count, low, high):
    store, product, _ = build(available=available)
    result = store.get_product_details("u", "c", "p")
    assert result["success"] and result["product"] == product
    assert result["summary"] == dict(total_variants=4, available_count=count,
                                     unavailable_count=4 - count, min_available_price=low,
                                     max_available_price=high)


def test_order(build):
    store, _, order = build(refund=True)
    result = store.get_order_details("u", "c", "#W1")
    assert result["success"] and result["order"] == order
    assert result["summary"] == dict(item_count=2, items_total=22.40, net_paid=12.30)


def check_gift(preview, after):
    assert preview["payment_check"] == dict(payment_method_id=GIFT, source="gift_card",
                                            is_original_payment=False, balance_before=50.10,
                                            projected_balance_after=after)


def confirm(store, prepared, tool, args):
    assert prepared["action_status"] == "pending_confirmation"
    assert store.mark_pending_displayed("u", "c", prepared["op_id"], 1, False)
    store.begin_turn("u", "c")
    done = store.write_action("u", "c", tool, args, "Yes, please proceed.")
    assert done["success"] and done["action_status"] == "executed"


@pytest.mark.parametrize("full", [False, True])
def test_return(build, full):
    store, _, _ = build()
    args = dict(order_id="#W1", item_ids=["a", "b"] if full else ["a"], payment_method_id=GIFT)
    result = (store.prepare_return("u", "c", **args) if full else
              store.write_action("u", "c", RETURN, args, ""))
    preview = result["preview"]
    assert preview["order_items_total"] == 22.40
    assert preview["refund_amount"] == (22.40 if full else 10.10)
    assert preview["remaining_item_count"] == (0 if full else 1)
    remaining = Decimal("22.40") - Decimal(str(preview["refund_amount"]))
    assert Decimal(str(preview["remaining_items_total"])) == remaining
    assert f"Remaining items total: ${remaining:.2f}" in result["display_text"]
    assert f"Estimated refund amount: ${preview['refund_amount']:.2f}" in result["display_text"]
    check_gift(preview, 72.50 if full else 60.20)
    confirm(store, result, RETURN, args)


@pytest.mark.parametrize("tool", [EXCHANGE, MODIFY])
@pytest.mark.parametrize("key,color,after", [("b", "red", 47.90), ("c", "green", 51.40)])
def test_swap(build, tool, key, color, after):
    store, _, _ = build("pending" if tool == MODIFY else "delivered")
    args = dict(order_id="#W1", item_ids=["a"], new_item_ids=[key], payment_method_id=GIFT)
    before = store.business_snapshot()
    result = store.write_action("u", "c", tool, args, "")
    assert store.business_snapshot() == before
    preview = result["preview"]
    item = preview["new_items"][0]
    assert item["old_item_id"] == "a" and item["old_options"] == OLD
    assert item["changed_options"] == {"color": {"from": "blue", "to": color}}
    assert item["same_item_swap"] is False and not preview.get("warnings")
    check_gift(preview, after)
    confirm(store, result, tool, args)
    balance = store.business_snapshot()["users"]["u"]["payment_methods"][GIFT]["balance"]
    assert balance == (after if tool == MODIFY else 50.10)


@pytest.mark.parametrize("tool", [EXCHANGE, MODIFY])
def test_identical(build, tool):
    store, _, _ = build("pending" if tool == MODIFY else "delivered")
    args = dict(order_id="#W1", item_ids=["a"], new_item_ids=["a"], payment_method_id=CARD)
    result = store.write_action("u", "c", tool, args, "")
    if tool == MODIFY:
        assert not result["success"]
        assert result["error"] == "The new item id should be different from the old item id"
        return
    preview = result["preview"]
    item = preview["new_items"][0]
    assert item["same_item_swap"] is True and item["changed_options"] == {}
    assert "identical variant" in preview["warnings"][0].lower()
    assert preview["warnings"][0] in result["display_text"]
    assert preview["payment_check"] == dict(payment_method_id=CARD, source="credit_card",
                                            is_original_payment=True)
    confirm(store, result, tool, args)


def test_modify_payment(build):
    store, _, _ = build("pending")
    args = dict(order_id="#W1", payment_method_id=GIFT)
    result = store.write_action("u", "c", "modify_pending_order_payment", args, "")
    check_gift(result["preview"], 27.70)
