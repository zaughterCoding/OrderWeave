"""Offline tests for LangGraph workflow write-scope recovery, restart durability, and isolation."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from agents.agent_orchestrator import AgentResponse, AgentType
from agents.retail_agent import RetailService
from agents.retail_workflow import RetailWorkflow
from mcp_tools.retail_store import RetailStore
from test_e3_3b1_no_progress import ARGS, ORDER, _write_synthetic_seed

RETURN_TOOL = "return_delivered_order_items"
RETURN_PARAMS = dict(zip(("order_id", "item_ids", "payment_method_id"), ARGS))
CANCEL_TOOL = "cancel_pending_order"
CANCEL_PARAMS = {"order_id": "#W1514731", "reason": "no longer needed"}
ADDR_TOOL = "modify_pending_order_address"
ADDR_PARAMS = {
    "order_id": "#W1514731",
    "address1": "200 Pine St",
    "address2": "",
    "city": "Philadelphia",
    "state": "PA",
    "country": "USA",
    "zip": "19103",
}


class _ScriptedAgent:
    """Minimal deterministic RetailAgent double for offline RetailWorkflow crash/recovery tests."""

    def __init__(self, store: RetailStore, steps):
        self.store = store
        self.steps = list(steps)
        self.handle_calls = 0

    async def handle(self, req):
        self.handle_calls += 1
        step = self.steps.pop(0) if self.steps else None
        if step is None:
            return AgentResponse(agent_type=AgentType.RETAIL, content="Done.", success=True, latency_ms=0.0)
        mode = step["mode"]
        tool = step.get("tool", RETURN_TOOL)
        params = step.get("params", RETURN_PARAMS)
        if mode == "prepare":
            res = self.store.write_action(req.user_id, req.conv_id, tool, params, req.message)
            assert res["success"], res
            return AgentResponse(
                agent_type=AgentType.RETAIL,
                content=res["display_text"],
                success=True,
                latency_ms=0.0,
                tools_used=[tool],
            )
        if mode == "execute":
            res = self.store.write_action(req.user_id, req.conv_id, tool, params, req.message)
            assert res["success"] and res["action_status"] == "executed", res
            return AgentResponse(
                agent_type=AgentType.RETAIL,
                content="Completed as confirmed.",
                success=True,
                latency_ms=0.0,
                tools_used=[tool],
            )
        if mode == "commit_then_crash":
            res = self.store.write_action(req.user_id, req.conv_id, tool, params, req.message)
            assert res["success"] and res["action_status"] == "executed", res
            raise RuntimeError("simulated crash after SQLite commit and before response delivery")
        if mode == "crash_without_write":
            raise RuntimeError("simulated crash before any write")
        if mode == "try_duplicate":
            res = self.store.write_action(req.user_id, req.conv_id, tool, params, req.message)
            return AgentResponse(
                agent_type=AgentType.RETAIL,
                content=f"status={res.get('action_status', res.get('error', ''))}",
                success=True,
                latency_ms=0.0,
                tools_used=[tool],
            )
        raise ValueError(f"unknown step mode: {mode}")


def _build_env(tmp_path, steps=(), db_path=None, cp_path=None, seed_info=None):
    if seed_info is None:
        seed_path, seed_sha = _write_synthetic_seed(tmp_path)
    else:
        seed_path, seed_sha = seed_info
    db = db_path or (tmp_path / "retail.sqlite")
    cp = cp_path or (tmp_path / "retail.checkpoints.sqlite")
    store = RetailStore(db, seed_path, expected_seed_sha256=seed_sha, language="en")
    agent = _ScriptedAgent(store, steps)
    service = RetailService(store, agent, language="en")
    workflow = RetailWorkflow(service, checkpoint_path=cp)
    service.workflow = workflow
    return store, agent, service, workflow, (seed_path, seed_sha), db, cp


USER_ADDR_TOOL = "modify_user_address"
USER_ADDR_PARAMS = {
    "user_id": "user_pad_0000",
    "address1": "99 Elm St",
    "address2": "",
    "city": "Boston",
    "state": "MA",
    "country": "USA",
    "zip": "02102",
}


def _bind_user(store: RetailStore, client_user: str, conv: str, email: str = "sofia.ito@example.com"):
    res = store.find_user_by_email(client_user, conv, email)
    assert res["success"]


def test_write_committed_response_lost_reconciles_without_replay(tmp_path):
    """Write commits to SQLite then crashes before response returns -> next turn reconciles read-only, 0 replay."""
    store, agent, _, wf, _, _, _ = _build_env(
        tmp_path,
        steps=[
            {"mode": "prepare", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
            {"mode": "commit_then_crash", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
        ],
    )
    session = ("u1", "c-crash")
    _bind_user(store, *session)

    async def scenario():
        try:
            r1 = await wf.handle_turn("Please return both items.", *session)
            assert r1.workflow["waiting_reason"] == "return_confirmation"
            assert store.active_pending(*session)[0]["status"] == "displayed"

            with pytest.raises(RuntimeError, match="simulated crash after SQLite commit"):
                await wf.handle_turn("Yes, I confirm and please submit the return.", *session)

            calls_before_recovery = agent.handle_calls
            r3 = await wf.handle_turn("Did that go through?", *session)
            assert r3.workflow["recovered"] is True
            assert r3.workflow["phase"] == "reconciled"
            assert r3.workflow["reconciliation"] == {
                "verified_operations": 1,
                "operation_counts": {"return": 1},
            }
            assert "return requests × 1" in r3.response
            # Strictly read-only reconciliation: zero agent/tool replay, zero duplicate writes
            assert agent.handle_calls == calls_before_recovery
            events = [e["event_type"] for e in store.list_events(*session)]
            assert events.count("return_requested") == 1
        finally:
            await wf.close()

    asyncio.run(scenario())


def test_service_restart_and_double_crash_recovery(tmp_path):
    """Restarting RetailStore + RetailWorkflow preserves recovery; double-crash mid-recovery stays read-only."""
    store, _, _, wf, seed_info, db, cp = _build_env(
        tmp_path,
        steps=[
            {"mode": "prepare", "tool": ADDR_TOOL, "params": ADDR_PARAMS},
            {"mode": "commit_then_crash", "tool": ADDR_TOOL, "params": ADDR_PARAMS},
        ],
    )
    session = ("u1", "c-restart")
    _bind_user(store, *session)

    async def scenario():
        try:
            r1 = await wf.handle_turn("Please update my shipping address.", *session)
            assert r1.workflow["waiting_reason"] == "return_confirmation"
            with pytest.raises(RuntimeError, match="simulated crash"):
                await wf.handle_turn("Yes, I confirm and please proceed.", *session)
        finally:
            await wf.close()

        # Simulate process restart with fresh store + workflow instances
        store2, agent2, _, wf2, _, _, _ = _build_env(tmp_path, steps=[], db_path=db, cp_path=cp, seed_info=seed_info)
        try:
            await wf2.start()
            # Simulate second crash right after aupdate_state persisted phase="recovering" before ainvoke ran
            cfg = wf2.config(*session)
            await wf2._graph.aupdate_state(cfg, {"phase": "recovering"}, as_node="recover_result")
        finally:
            await wf2.close()

        # Third startup must STILL enter recover_result read-only and verify the committed address write
        store3, agent3, _, wf3, _, _, _ = _build_env(tmp_path, steps=[], db_path=db, cp_path=cp, seed_info=seed_info)
        try:
            r_rec = await wf3.handle_turn("Hello, checking status after restart.", *session)
            assert r_rec.workflow["recovered"] is True
            assert r_rec.workflow["reconciliation"] == {
                "verified_operations": 1,
                "operation_counts": {"modify_address": 1},
            }
            assert "shipping address changes × 1" in r_rec.response
            assert agent3.handle_calls == 0
            events = [e["event_type"] for e in store3.list_events(*session)]
            assert events.count("modify_address_executed") == 1
        finally:
            await wf3.close()

    asyncio.run(scenario())


def test_normal_confirmation_durability_and_no_duplicate_execution(tmp_path):
    """Normal confirm executes once with durability='sync'; repeating confirmation cannot write twice."""
    store, agent, _, wf, _, _, _ = _build_env(
        tmp_path,
        steps=[
            {"mode": "prepare", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
            {"mode": "execute", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
            {"mode": "try_duplicate", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
        ],
    )
    session = ("u1", "c-normal")
    _bind_user(store, *session)
    seen_durability = []

    async def scenario():
        try:
            await wf.start()
            orig_ainvoke = wf._graph.ainvoke

            async def spy_ainvoke(value, config, **kwargs):
                seen_durability.append(kwargs.get("durability"))
                return await orig_ainvoke(value, config, **kwargs)

            wf._graph.ainvoke = spy_ainvoke

            # Turn 1: no displayed pending at entry -> durability='async', pauses at wait_user
            r1 = await wf.handle_turn("Please prepare a return.", *session)
            assert r1.workflow["waiting_reason"] == "return_confirmation"
            assert seen_durability[-1] == "async"

            # Turn 2: displayed pending exists at entry -> durability='sync', resumes & executes once
            r2 = await wf.handle_turn("Yes, I confirm and submit the return.", *session)
            assert r2.workflow["resumed"] is True
            assert seen_durability[-1] == "sync"

            # Turn 3: user repeats confirmation -> cannot execute write twice (at most re-prepares or rejects)
            r3 = await wf.handle_turn("Yes, confirm again!", *session)
            assert seen_durability[-1] == "async"
            events = [e["event_type"] for e in store.list_events(*session)]
            assert events.count("return_requested") == 1
        finally:
            await wf.close()

    asyncio.run(scenario())


def test_verified_operations_scopes_by_turn_event_and_session(tmp_path):
    """verified_operations excludes prior-turn writes, rejects mismatched turns, and isolates sessions."""
    store, _, _, wf, _, _, _ = _build_env(tmp_path, steps=[])
    sess_a = ("u1", "conv-A")
    sess_b = ("u2", "conv-B")
    _bind_user(store, *sess_a, "sofia.ito@example.com")
    _bind_user(store, *sess_b, "user_pad_0000@example.com")

    # Turn 1 in Session A: prepare + display cancel on #W1514731
    t1 = store.begin_turn(*sess_a)
    p_cancel = store.write_action(*sess_a, CANCEL_TOOL, CANCEL_PARAMS, "cancel order")
    store.mark_pending_displayed(*sess_a, p_cancel["op_id"], t1, False)

    # Turn 2 in Session A: execute cancel + prepare return on #W5257743
    t2 = store.begin_turn(*sess_a)
    exec_cancel = store.write_action(*sess_a, CANCEL_TOOL, CANCEL_PARAMS, "Yes, I confirm and please proceed.")
    assert exec_cancel["action_status"] == "executed"
    p_ret = store.write_action(*sess_a, RETURN_TOOL, RETURN_PARAMS, "return delivered order")
    store.mark_pending_displayed(*sess_a, p_ret["op_id"], t2, False)
    after_t2_event_id = int(store.list_events(*sess_a)[-1]["event_id"])

    # Session B (distinct user & session) independently executes modify_user_address
    tb1 = store.begin_turn(*sess_b)
    pb = store.write_action(*sess_b, USER_ADDR_TOOL, USER_ADDR_PARAMS, "update account address")
    store.mark_pending_displayed(*sess_b, pb["op_id"], tb1, False)
    tb2 = store.begin_turn(*sess_b)
    eb = store.write_action(*sess_b, USER_ADDR_TOOL, USER_ADDR_PARAMS, "Yes, I confirm and please proceed.")
    assert eb["action_status"] == "executed"

    # Turn 3 in Session A: before Session A executes return, Session B's write must NOT leak into Session A
    t3 = store.begin_turn(*sess_a)
    assert store.verified_operations(*sess_a, turn=t3, after_event_id=after_t2_event_id, displayed=[p_ret["op_id"], pb["op_id"]]) == {}

    # Session A executes return in Turn 3 -> only Turn 3's return is counted (NOT Turn 2's cancel!)
    exec_ret = store.write_action(*sess_a, RETURN_TOOL, RETURN_PARAMS, "Yes, I confirm and please proceed.")
    assert exec_ret["action_status"] == "executed"
    counts = store.verified_operations(
        *sess_a, turn=t3, after_event_id=after_t2_event_id, displayed=[p_ret["op_id"], p_cancel["op_id"]]
    )
    assert counts == {"return": 1}

    # Advancing turn invalidates stale turn-3 scope (fail-safe empty result)
    store.begin_turn(*sess_a)
    assert store.verified_operations(*sess_a, turn=t3, after_event_id=after_t2_event_id, displayed=[p_ret["op_id"]]) == {}


def test_cross_session_crash_isolation_in_workflow(tmp_path):
    """Session B's committed write never appears in Session A's crash reconciliation."""
    store, _, _, wf, _, _, _ = _build_env(
        tmp_path,
        steps=[
            # Session A prepares return
            {"mode": "prepare", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
            # Session B prepares + commits cancel on #W1514731
            {"mode": "prepare", "tool": CANCEL_TOOL, "params": CANCEL_PARAMS},
            {"mode": "execute", "tool": CANCEL_TOOL, "params": CANCEL_PARAMS},
            # Session A crashes WITHOUT writing
            {"mode": "crash_without_write", "tool": RETURN_TOOL, "params": RETURN_PARAMS},
        ],
    )
    sess_a = ("u1", "iso-A")
    sess_b = ("u2", "iso-B")
    _bind_user(store, *sess_a)
    _bind_user(store, *sess_b)

    async def scenario():
        try:
            await wf.handle_turn("Prepare return", *sess_a)
            await wf.handle_turn("Prepare cancel", *sess_b)
            await wf.handle_turn("Yes, I confirm and please proceed.", *sess_b)
            with pytest.raises(RuntimeError, match="simulated crash before any write"):
                await wf.handle_turn("Yes, I confirm and please proceed.", *sess_a)

            rec = await wf.handle_turn("Status check?", *sess_a)
            assert rec.workflow["recovered"] is True
            assert rec.workflow["reconciliation"] == {"verified_operations": 0, "operation_counts": {}}
            assert "could not verify" in rec.response.lower()
        finally:
            await wf.close()

    asyncio.run(scenario())
