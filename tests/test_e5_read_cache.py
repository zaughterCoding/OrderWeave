"""Tests for F1.1 decoupled read-only cache contract, concurrency, races, isolation and lifecycle."""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from memory.read_cache import ScopedReadCache
from test_e4_2e_deterministic_checks import GIFT, RETURN, build, confirm


def test_default_returns_full_semantic_payload_and_deduplicates_backend():
    """Default compact_refs=False deduplicates backend reads while returning full payloads."""
    cache = ScopedReadCache()
    calls = []

    def fetch_user():
        calls.append("user")
        return {
            "success": True,
            "user": {"user_id": "u1", "payment_methods": {"gift_card_1": {"balance": 50.0}}},
        }

    scope = ("client1", "conv1", "u1")
    first = cache.read(scope, "get_user_details", {}, 1, 0, fetch_user)
    second = cache.read(scope, "get_user_details", {}, 2, 0, fetch_user)
    assert len(calls) == 1
    assert second == first
    assert "user" in second and second["user"]["payment_methods"]["gift_card_1"]["balance"] == 50.0
    assert "cached_ref" not in second
    # Returned dict must be a deep copy so caller mutation cannot corrupt cached state.
    second["user"]["user_id"] = "mutated"
    third = cache.read(scope, "get_user_details", {}, 3, 0, fetch_user)
    assert third["user"]["user_id"] == "u1"
    assert len(calls) == 1


def test_compact_refs_never_returns_empty_summary_and_falls_back_to_full():
    """Even with compact_refs=True, tools without a valid non-empty summary return full payload."""
    cache = ScopedReadCache(compact_refs=True)
    scope = ("c", "v", "u")

    # get_user_details has no summary -> MUST fall back to full payload (Task 45 regression)
    u_calls = 0

    def fetch_user():
        nonlocal u_calls
        u_calls += 1
        return {"success": True, "user": {"user_id": "u", "email": "u@example.com"}}

    cache.read(scope, "get_user_details", {}, 1, 0, fetch_user)
    hit_user = cache.read(scope, "get_user_details", {}, 2, 0, fetch_user)
    assert u_calls == 1
    assert "user" in hit_user and "cached_ref" not in hit_user

    # Tool with empty summary {} -> MUST NOT treat {} as valid business fact
    empty_calls = 0

    def fetch_empty_summary():
        nonlocal empty_calls
        empty_calls += 1
        return {"success": True, "order": {"order_id": "#W1"}, "summary": {}}

    cache.read(scope, "get_order_details", {"order_id": "#W1"}, 1, 0, fetch_empty_summary)
    hit_empty = cache.read(scope, "get_order_details", {"order_id": "#W1"}, 2, 0, fetch_empty_summary)
    assert empty_calls == 1
    assert "order" in hit_empty and "cached_ref" not in hit_empty

    # Tool with valid non-empty summary -> allowed when compact_refs=True and inside window
    def fetch_valid_summary():
        return {"success": True, "order": {"order_id": "#W2"}, "summary": {"item_count": 2, "items_total": 99.0}}

    cache.read(scope, "get_order_details", {"order_id": "#W2"}, 1, 0, fetch_valid_summary)
    hit_valid = cache.read(scope, "get_order_details", {"order_id": "#W2"}, 2, 0, fetch_valid_summary)
    assert hit_valid["cached_ref"] is True and hit_valid["summary"]["item_count"] == 2
    # Post-compaction (cutoff >= first_turn) falls back to full payload
    post_compact = cache.read(scope, "get_order_details", {"order_id": "#W2"}, 3, 1, fetch_valid_summary)
    assert "order" in post_compact and "cached_ref" not in post_compact


@pytest.mark.parametrize("kind", ["modify_address", "modify_items", "return", "exchange", "cancel"])
def test_isolation_invalidation_and_non_cacheable_bypass(kind):
    cache = ScopedReadCache()
    calls = []

    def fetch():
        calls.append(1)
        return {"success": True, "order": {"id": "1"}, "revision": len(calls)}

    def get(name="get_order_details", scope=("a", "c", "u"), oid="1", cutoff=0):
        return cache.read(scope, name, {"order_id": oid}, 1 + cutoff, cutoff, fetch)

    assert get()["revision"] == 1
    assert get()["revision"] == 1
    assert len(calls) == 1
    # Cross-client, cross-conv, cross-bound-user isolation
    for other_scope in [("b", "c", "u"), ("a", "d", "u"), ("a", "c", "v")]:
        res = get(scope=other_scope)
        assert res["revision"] > 1
    get(oid="2")
    get("get_user_details")
    get("get_product_details")
    before = len(calls)
    cache.invalidate_after_writes("a", "c", [{"event_type": f"{kind}_executed", "order_id": "1"}])
    assert get()["revision"] == before + 1
    assert get("get_user_details")["revision"] == before + 2
    # Unrelated order (non-gift-card) and public product remain cached
    n_now = len(calls)
    get(oid="2")
    get("get_product_details")
    assert len(calls) == n_now
    # Authorization / write / identity tools never cached
    for forbidden in ("write_action", "confirmation_decisions", "authorize", "find_user_id_by_email"):
        r1, r2 = get(forbidden), get(forbidden)
        assert r1["revision"] != r2["revision"]


def test_concurrent_same_key_singleflight_sync_and_async():
    cache = ScopedReadCache()
    sync_calls = []

    def slow_sync():
        sync_calls.append(1)
        time.sleep(0.03)
        return {"success": True, "skill": "s", "policy_text": "p" * 200}

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(cache.read(("a", "b", "c"), "load_skill", {"name": "s"}, 1, 0, slow_sync))
        )
        for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(sync_calls) == 1
    assert len(results) == 6 and all(r["policy_text"] == "p" * 200 for r in results)

    # Async singleflight
    async_calls = []

    async def slow_async():
        async_calls.append(1)
        await asyncio.sleep(0.03)
        return {"success": True, "item": {"item_id": "i1"}, "product_id": "p1"}

    async def run():
        args = (("a", "b", "c"), "get_item_details", {"item_id": "i1"}, 1, 0, slow_async)
        return await asyncio.gather(*(cache.aread(*args) for _ in range(6)))

    out = asyncio.run(run())
    assert len(async_calls) == 1
    assert all(r["item"]["item_id"] == "i1" for r in out)


def test_write_invalidation_race_during_miss_prevents_stale_backfill():
    """If a write invalidates the entity while a slow miss is in flight, stale data must not be cached."""
    cache = ScopedReadCache()
    fetch_count = 0

    def racing_fetch():
        nonlocal fetch_count
        fetch_count += 1
        if fetch_count == 1:
            # Simulate concurrent write committing before first read finishes
            cache.invalidate_after_writes("a", "c", [{"event_type": "modify_items_executed", "order_id": "#W1"}])
            return {"success": True, "order": {"status": "stale"}}
        return {"success": True, "order": {"status": "fresh"}}

    res = cache.read(("a", "c", "u"), "get_order_details", {"order_id": "#W1"}, 2, 0, racing_fetch)
    assert res["order"]["status"] == "fresh"
    assert fetch_count == 2
    assert cache.stats()["race_retries"] == 1
    # Subsequent read hits fresh value
    hit = cache.read(("a", "c", "u"), "get_order_details", {"order_id": "#W1"}, 3, 0, lambda: {"success": True, "order": {"status": "unexpected"}})
    assert hit["order"]["status"] == "fresh"


def test_shared_gift_card_balance_invalidation():
    cache = ScopedReadCache()
    args = (("a", "c", "u"), "get_order_details", {"order_id": "#W2"}, 1, 0)
    result = {"success": True, "original_payment_method_id": "gift_card_1", "balance": 44.0}
    cache.read(*args, lambda: result)
    cache.invalidate_after_writes("a", "c", [{"event_type": "cancel_executed", "order_id": "#W1"}])
    updated = cache.read(*args, lambda: {**result, "balance": 153.27})
    assert updated["balance"] == 153.27


def test_bounded_capacity_and_metadata_eviction():
    cache = ScopedReadCache(max_entries=8, max_sessions=16, max_versions=16)
    for i in range(40):
        cache.read((f"c{i}", f"conv{i}", f"u{i}"), "get_user_details", {}, 1, 0, lambda i=i: {"success": True, "user": {"id": i}})
        cache.invalidate_after_writes(f"c{i}", f"conv{i}", [{"event_type": "cancel_executed", "order_id": f"#W{i}"}])
    st = cache.stats()
    assert st["entries"] <= 8
    assert st["sessions"] <= 16
    assert st["versions"] <= 16
    # Explicit session eviction clears entries & metadata
    cache.read(("cx", "convx", "ux"), "get_user_details", {}, 1, 0, lambda: {"success": True, "user": {"id": "x"}})
    assert cache.evict_session("cx", "convx") == 1


def test_async_cancellation_and_exception_recovery():
    cache = ScopedReadCache()
    started = asyncio.Event()
    calls = 0

    async def cancellable_fetch():
        nonlocal calls
        calls += 1
        started.set()
        if calls == 1:
            await asyncio.sleep(5)
        if calls == 2:
            raise RuntimeError("transient backend error")
        return {"success": True, "product_types": {"Shoes": "p1"}}

    async def scenario():
        args = (("a", "c", "u"), "list_all_product_types", {}, 1, 0, cancellable_fetch)
        t1 = asyncio.create_task(cache.aread(*args))
        await started.wait()
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        # Next call raises error -> must not poison cache or lock
        with pytest.raises(RuntimeError, match="transient backend error"):
            await cache.aread(*args)
        # Third call succeeds and populates cache cleanly
        ok = await cache.aread(*args)
        assert ok["product_types"] == {"Shoes": "p1"}
        hit = await cache.aread(*args)
        assert hit["product_types"] == {"Shoes": "p1"}
        assert calls == 3

    asyncio.run(scenario())


def test_store_commit_invalidates_and_preserves_full_contract(build):
    from agents.retail_tools import retail_tools

    store, _, _ = build()
    req = SimpleNamespace(user_id="u", conv_id="c")
    tools = retail_tools(store, None, language="en")
    order = tools["get_order_details"].handler
    user = tools["get_user_details"].handler
    key = {"order_id": "#W1"}
    r1 = order(req, key)
    u1 = user(req, {})
    assert r1["order"]["status"] == "delivered"
    assert "user" in u1
    # Second calls hit backend cache while still returning full semantic payloads (no empty summary)
    r2 = order(req, key)
    u2 = user(req, {})
    assert r2["order"]["status"] == "delivered" and "cached_ref" not in r2
    assert u2["user"] == u1["user"] and "cached_ref" not in u2
    assert store.read_cache.stats()["hits"] == 2
    # Write invalidates both order and user
    args = {**key, "item_ids": ["a"], "payment_method_id": GIFT}
    confirm(store, store.write_action("u", "c", RETURN, args, ""), RETURN, args)
    assert store.read_cache.write_epoch[("u", "c")] == 1
    assert order(req, key)["order"]["status"] == "return requested"
    assert "user" in user(req, {})


def test_bounded_counter_eviction_does_not_cause_version_aba():
    """Evicting an entity's version counter during an in-flight miss must NOT reset its version to 0 (no ABA)."""
    cache = ScopedReadCache(max_entries=16, max_sessions=16, max_versions=16)
    calls = 0

    def slow_fetch():
        nonlocal calls
        calls += 1
        if calls == 1:
            # 1) Write invalidates target entity (#W1) -> version advances.
            cache.invalidate_after_writes("a", "c", [{"event_type": "modify_items_executed", "order_id": "#W1"}])
            # 2) Churn > max_versions other entities to evict #W1 from _BoundedCounter LRU.
            for i in range(25):
                cache.invalidate_after_writes(f"other-{i}", "c", [{"event_type": "cancel_executed", "order_id": f"#WO{i}"}])
            return {"success": True, "order": {"status": "stale-before-eviction"}}
        return {"success": True, "order": {"status": "fresh-after-eviction"}}

    res = cache.read(("a", "c", "u"), "get_order_details", {"order_id": "#W1"}, 1, 0, slow_fetch)
    assert res["order"]["status"] == "fresh-after-eviction"
    assert calls == 2
    assert cache.stats()["race_retries"] == 1


def test_sustained_write_race_exhaustion_falls_back_to_post_invalidation_fetch():
    """When max_race_retries is exhausted, do NOT return the known-raced snapshot and do NOT cache it."""
    cache = ScopedReadCache(max_race_retries=2)
    calls = 0

    def always_racing_until_fallback():
        nonlocal calls
        calls += 1
        if calls <= 3:  # attempts 0, 1, 2 all observe a concurrent write during fetch
            cache.invalidate_after_writes("a", "c", [{"event_type": "modify_items_executed", "order_id": "#W1"}])
            return {"success": True, "order": {"status": f"raced-{calls}"}}
        # Final direct uncached fallback executes after the last observed invalidation
        return {"success": True, "order": {"status": "post-invalidation-fresh"}}

    res = cache.read(("a", "c", "u"), "get_order_details", {"order_id": "#W1"}, 1, 0, always_racing_until_fallback)
    assert res["order"]["status"] == "post-invalidation-fresh"
    assert calls == 4
    assert cache.stats()["race_retries"] == 3
    assert cache.stats()["entries"] == 0

    # Same guarantee for async aread
    acalls = 0

    async def async_racing():
        nonlocal acalls
        acalls += 1
        if acalls <= 3:
            cache.invalidate_after_writes("a", "c2", [{"event_type": "modify_items_executed", "order_id": "#W2"}])
            return {"success": True, "order": {"status": f"araced-{acalls}"}}
        return {"success": True, "order": {"status": "async-post-invalidation-fresh"}}

    ares = asyncio.run(cache.aread(("a", "c2", "u"), "get_order_details", {"order_id": "#W2"}, 1, 0, async_racing))
    assert ares["order"]["status"] == "async-post-invalidation-fresh"
    assert acalls == 4
    assert cache.stats()["entries"] == 0
