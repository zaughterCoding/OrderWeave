from test_e4_2e_deterministic_checks import build, RETURN, GIFT


def test_catalog(build):
    store, product, _ = build()
    compact = store.get_product_details("u", "c", "p", include_unavailable=False)
    assert set(compact["product"]["variants"]) == {"a", "b", "c"}
    assert compact["summary"]["total_variants"] == 4
    assert store.get_product_details("u", "c", "p", include_unavailable=True)["product"] == product


def test_preview(build):
    store, _, _ = build()
    r = store.write_action("u", "c", RETURN, dict(order_id="#W1", item_ids=["a"], payment_method_id=GIFT), "")
    assert len(r["note"]) < 120
    assert r["display_text"] == store.active_pending("u", "c")[0]["display_text"]
