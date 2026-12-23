"""Process-local verified read-only cache decoupled from model context pruning.

Design guarantees:
- Explicit read-only allowlist; writes, identity binding and authorization bypass cache.
- Default ``compact_refs=False`` returns full ``deepcopy(value)`` on cache hit so backend
  read deduplication (LRU + striped singleflight + write-epoch/revision validation) never
  strips fields the model needs to complete a task.
- Even when ``compact_refs=True`` is explicitly enabled, tools lacking a non-empty summary
  contract safely fall back to the full result (never returning an empty summary ``{}``).
- Bounded LRU capacity for entries, session epochs and entity versions prevents unbounded
  metadata growth in long-running processes; a monotonic eviction floor prevents version ABA.
- Singleflight lock boundaries:
  * ``read()`` enforces per-stripe Singleflight across sync threads (``threading.Lock``).
  * ``aread()`` enforces per-stripe Singleflight within a single asyncio event loop
    (``asyncio.Lock``) without blocking the event loop.
  * Concurrent mixed ``read()``/``aread()`` or multi-event-loop misses on the same key do not
    share a stripe lock (so redundant fetches may occur across domains), while safety and
    anti-stale backfill remain strictly enforced by ``guard``, monotonic ``write_epoch``/
    ``versions``, and backend ``revision`` checks.
"""
from __future__ import annotations

import asyncio
from collections import OrderedDict
from copy import deepcopy
import inspect
import json
from threading import Lock
from typing import Any, Callable, Dict, Iterable, Optional, Tuple
from weakref import WeakKeyDictionary
import zlib

READS = frozenset({
    "get_order_details",
    "get_user_details",
    "get_product_details",
    "get_item_details",
    "list_all_product_types",
    "load_skill",
})

# Only tools whose backend payload guarantees a structured non-empty summary dict may
# ever participate in optional compact-reference mode.
SUMMARY_TOOLS = frozenset({"get_order_details", "get_product_details"})


def _stripe_index(key: Tuple[Any, ...], count: int) -> int:
    raw = json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")
    return zlib.crc32(raw) % count


def _has_valid_summary(name: str, value: Any) -> bool:
    if name not in SUMMARY_TOOLS or not isinstance(value, dict):
        return False
    summary = value.get("summary")
    return isinstance(summary, dict) and bool(summary)


class _BoundedCounter:
    """LRU-bounded monotonic counter mapping immune to eviction-induced version ABA."""

    def __init__(self, max_items: int):
        self.max_items = max(16, int(max_items))
        self._data: "OrderedDict[Any, int]" = OrderedDict()
        self._seq: int = 0
        self._floor: int = 0

    def __getitem__(self, key: Any) -> int:
        val = self._data.get(key)
        if val is None:
            return self._floor
        self._data.move_to_end(key)
        return val

    def increment(self, key: Any, delta: int = 1) -> int:
        self._seq += max(1, int(delta))
        val = self._seq
        self._data[key] = val
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            _, evicted = self._data.popitem(last=False)
            if evicted > self._floor:
                self._floor = evicted
        return val

    def pop(self, key: Any, default: int = 0) -> int:
        val = self._data.pop(key, None)
        if val is None:
            return default
        if val > self._floor:
            self._floor = val
        return val

    def bump_floor(self) -> int:
        """Advance monotonic floor so in-flight reads from an evicted session cannot backfill."""
        self._seq += 1
        if self._seq > self._floor:
            self._floor = self._seq
        return self._floor

    def remove_matching(self, predicate: Callable[[Any], bool]) -> int:
        removed = 0
        for k in list(self._data.keys()):
            if predicate(k):
                val = self._data.pop(k)
                if val > self._floor:
                    self._floor = val
                removed += 1
        return removed

    def __len__(self) -> int:
        return len(self._data)


class ScopedReadCache:
    """Thread- and async-safe, tenant/session-scoped read-only tool cache."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        max_sessions: int = 4096,
        max_versions: int = 8192,
        stripe_count: int = 64,
        compact_refs: bool = False,
        max_race_retries: int = 3,
    ):
        self.max_entries = max(1, int(max_entries))
        self.stripe_count = max(1, int(stripe_count))
        self.compact_refs = bool(compact_refs)
        self.max_race_retries = max(1, int(max_race_retries))

        self.write_epoch = _BoundedCounter(max_sessions)
        self.versions = _BoundedCounter(max_versions)
        self.entries: "OrderedDict[Tuple[Any, ...], Tuple[int, Dict[str, Any], Tuple[Any, ...], Any]]" = OrderedDict()
        self.guard = Lock()
        self.stripes = [Lock() for _ in range(self.stripe_count)]
        self._async_stripes: "WeakKeyDictionary[asyncio.AbstractEventLoop, list[asyncio.Lock]]" = WeakKeyDictionary()
        self._stats = {"hits": 0, "misses": 0, "invalidations": 0, "evictions": 0, "race_retries": 0}

    def stats(self) -> Dict[str, int]:
        with self.guard:
            return {
                **self._stats,
                "entries": len(self.entries),
                "sessions": len(self.write_epoch),
                "versions": len(self.versions),
            }

    def evict_session(self, client_user_id: str, conv_id: str) -> int:
        """Drop cached entries and version metadata for a closed/expired session."""
        session = (client_user_id, conv_id)
        removed = 0
        with self.guard:
            for key, (_, _, entity, _) in list(self.entries.items()):
                if entity[0] == session:
                    del self.entries[key]
                    removed += 1
            self.write_epoch.pop(session, 0)
            self.write_epoch.bump_floor()
            self.versions.remove_matching(lambda ent: isinstance(ent, tuple) and len(ent) >= 1 and ent[0] == session)
            self.versions.bump_floor()
        return removed

    def invalidate_after_writes(
        self,
        client_user_id: str,
        conv_id: str,
        new_events: Iterable[Dict[str, Any]],
    ) -> None:
        session = (client_user_id, conv_id)
        with self.guard:
            for event in new_events:
                kind = str(event.get("event_type") or "")
                if kind != "return_requested" and not kind.endswith("_executed"):
                    continue
                self.write_epoch.increment(session)
                entities = {(session, "get_user_details", None)}
                if event.get("order_id"):
                    entities.add((session, "get_order_details", event["order_id"]))
                for entity in entities:
                    self.versions.increment(entity)
                for key, (_, value, entity, _) in list(self.entries.items()):
                    # Other orders paid by gift card display this user's live gift-card balance.
                    dependent = entity[0] == session and self._balance(value)
                    if entity in entities or dependent:
                        del self.entries[key]
                        self._stats["invalidations"] += 1

    @classmethod
    def _current(cls, entry: Tuple[int, Dict[str, Any], Tuple[Any, ...], Any], revision: Any) -> bool:
        _, value, entity, saved = entry
        if revision is None or saved is None:
            return revision == saved
        key = "order" if entity[1] == "get_order_details" and not cls._balance(value) else "user"
        return saved.get(key) == revision.get(key)

    @staticmethod
    def _balance(value: Any) -> bool:
        return isinstance(value, dict) and str(value.get("original_payment_method_id") or "").startswith("gift_card")

    def _hit_result(
        self,
        key: Tuple[Any, ...],
        entry: Tuple[int, Dict[str, Any], Tuple[Any, ...], Any],
        name: str,
        turn: int,
        cutoff: int,
        revision: Any,
    ) -> Dict[str, Any]:
        first, value, entity, _ = entry
        self.entries.move_to_end(key)
        self._stats["hits"] += 1
        if self.compact_refs and cutoff < first <= turn and _has_valid_summary(name, value):
            ref: Dict[str, Any] = {
                "success": True,
                "cached": True,
                "cached_ref": True,
                "unchanged_since_turn": first,
                "summary": deepcopy(value["summary"]),
            }
            return ref
        # Default (compact_refs=False), post-compaction, or missing/empty summary:
        # always return the semantically complete result.
        self.entries[key] = (turn, value, entity, revision)
        return deepcopy(value)

    def _store_entry(
        self,
        key: Tuple[Any, ...],
        turn: int,
        value: Any,
        entity: Tuple[Any, ...],
        revision: Any,
    ) -> None:
        if not (isinstance(value, dict) and value.get("success") is True):
            return
        self.entries[key] = (turn, deepcopy(value), entity, revision)
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
            self._stats["evictions"] += 1

    def read(
        self,
        scope: Tuple[Any, ...],
        name: str,
        args: Dict[str, Any],
        turn: int,
        cutoff: int,
        fetch: Callable[[], Dict[str, Any]],
        revision: Any = None,
    ) -> Dict[str, Any]:
        if name not in READS or not turn:
            return fetch()
        key = (*scope, name, json.dumps(args, sort_keys=True, separators=(",", ":")))
        session = scope[:2]
        entity = (session, name, args.get("order_id") if name == "get_order_details" else None)
        stripe = self.stripes[_stripe_index(key, self.stripe_count)]
        with stripe:
            for attempt in range(self.max_race_retries + 1):
                with self.guard:
                    epoch = self.write_epoch[session]
                    version = self.versions[entity]
                    entry = self.entries.get(key)
                    if entry is not None and self._current(entry, revision):
                        return self._hit_result(key, entry, name, turn, cutoff, revision)
                    self._stats["misses"] += 1
                value = fetch()
                with self.guard:
                    raced = version != self.versions[entity] or (
                        self._balance(value) and epoch != self.write_epoch[session]
                    )
                    if raced:
                        self._stats["race_retries"] += 1
                        if attempt < self.max_race_retries:
                            continue
                        # Retry budget exhausted under sustained writes: do NOT return the known-raced
                        # snapshot and do NOT populate cache; fall back to one direct uncached fetch.
                        break
                    self._store_entry(key, turn, value, entity, revision)
                    return deepcopy(value) if isinstance(value, dict) else value
            fresh = fetch()
            return deepcopy(fresh) if isinstance(fresh, dict) else fresh

    def _loop_stripe(self, key: Tuple[Any, ...]) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        with self.guard:
            locks = self._async_stripes.get(loop)
            if locks is None:
                locks = [asyncio.Lock() for _ in range(self.stripe_count)]
                self._async_stripes[loop] = locks
        return locks[_stripe_index(key, self.stripe_count)]

    async def aread(
        self,
        scope: Tuple[Any, ...],
        name: str,
        args: Dict[str, Any],
        turn: int,
        cutoff: int,
        fetch: Callable[[], Any],
        revision: Any = None,
    ) -> Dict[str, Any]:
        if name not in READS or not turn:
            res = fetch()
            return await res if inspect.isawaitable(res) else res

        key = (*scope, name, json.dumps(args, sort_keys=True, separators=(",", ":")))
        session = scope[:2]
        entity = (session, name, args.get("order_id") if name == "get_order_details" else None)
        async_stripe = self._loop_stripe(key)
        async with async_stripe:
            for attempt in range(self.max_race_retries + 1):
                with self.guard:
                    epoch = self.write_epoch[session]
                    version = self.versions[entity]
                    entry = self.entries.get(key)
                    if entry is not None and self._current(entry, revision):
                        return self._hit_result(key, entry, name, turn, cutoff, revision)
                    self._stats["misses"] += 1
                if inspect.iscoroutinefunction(fetch):
                    value = await fetch()
                else:
                    raw = await asyncio.to_thread(fetch)
                    value = await raw if inspect.isawaitable(raw) else raw
                with self.guard:
                    raced = version != self.versions[entity] or (
                        self._balance(value) and epoch != self.write_epoch[session]
                    )
                    if raced:
                        self._stats["race_retries"] += 1
                        if attempt < self.max_race_retries:
                            continue
                        break
                    self._store_entry(key, turn, value, entity, revision)
                    return deepcopy(value) if isinstance(value, dict) else value
            if inspect.iscoroutinefunction(fetch):
                fresh = await fetch()
            else:
                raw = await asyncio.to_thread(fetch)
                fresh = await raw if inspect.isawaitable(raw) else raw
            return deepcopy(fresh) if isinstance(fresh, dict) else fresh
