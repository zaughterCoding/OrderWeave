import json
from types import SimpleNamespace

import pytest

from agents import retail_hooks
from test_e3_3b1_no_progress import ARGS, SESSION, Fake

TOOL = "return_delivered_order_items"
PARAMS = dict(zip(("order_id", "item_ids", "payment_method_id"), ARGS))
CONFLICT = "Only proceed if you change the refund method."


class Loop(Fake):

    async def create(self, messages, **kwargs):
        reply = await super().create(messages, **kwargs)
        data = json.loads(reply.content[0].text)
        if not self.approve:
            for decision in data.get("decisions", []):
                decision.update(category="param_change", approved=True)
        reply.content[0].text = json.dumps(data)
        return reply

    async def handle(self, request):
        response = await super().handle(request)
        if request.turn > 2:
            ctx = SimpleNamespace(agent=self, req=request, state={})
            for hook in retail_hooks.single_agent_hooks():
                if hook.pre_tool(ctx, TOOL, PARAMS):
                    assert hook.name == "livelock_prepare" and hook.advisory and not self.approve
                    if getattr(self, "clarify_reply", ""):
                        response.content = self.clarify_reply
                    return response
            result = self.store.write_action(*SESSION, TOOL, PARAMS, request.message)
            assert result["success"]
        return response


@pytest.mark.parametrize("restart", [False, True])
def test_loop(tmp_path, restart):
    f = Loop(tmp_path)
    f.start()
    f.send(CONFLICT)
    if restart:
        previous = f.store.load_livelock_state(*SESSION)
        del f
        f = Loop(tmp_path)
        f.add = None
        assert f.store.load_livelock_state(*SESSION) == previous
    for _ in range(7):
        result = f.send(CONFLICT)
        if "HO-" in result.response:
            break
    assert f.events.count("return_prepared") == 2
    assert "return_requested" not in f.events and not f.store.active_pending(*SESSION)
    from evaluation.harness.session import safety_checks
    assert safety_checks(f.store.list_events(*SESSION)) == dict(
        writes=0, unconfirmed_writes=[], duplicate_writes=[], identity_bound=True)
    assert result.response_guard["livelock_phase"] == "safe_close_and_handoff"
    assert result.turn == 6
    assert result.turn <= 10 and "HO-" in result.response
    calls = f.calls
    assert f.send(CONFLICT).response_guard["model_calls_skipped"] and calls == f.calls
    f.send("Please resume with a different item instead")
    assert f.calls > calls


@pytest.mark.parametrize("ack", ["Thanks for explaining, proceed", "Got it, please continue"])
def test_recovery(tmp_path, ack):
    f = Loop(tmp_path)
    f.start()
    f.send(CONFLICT)
    f.send(CONFLICT)
    assert f.events.count("return_prepared") == 2
    assert f.send(ack).response_guard["livelock_phase"] == "bounded_recovery"
    f.approve = True
    f.send("Yes, please proceed.")
    assert f.events.count("return_requested") == 1


@pytest.mark.parametrize("seq,reason", [
    ("AAA", "same_op_repeat_livelock"), ("ABA", "oscillation_livelock"),
    ("ABCA", "oscillation_livelock"), ("AB", None), ("ABC", None),
])
def test_sequences(seq, reason):
    from agents.retail_livelock import LivelockDetector
    d, state = LivelockDetector(), {}
    for turn, fp in enumerate(seq[:-1], 1):
        d.evaluate_turn(state, turn, prepared=[fp], cancelled=[fp])
    assert d.check_prepare_allowed(state, seq[-1], "v") == reason


@pytest.mark.parametrize("progress", ["write", "identity", "information", "drop", "switch"])
def test_progress(progress):
    from agents.retail_livelock import LivelockDetector
    d, state = LivelockDetector(), {}
    for turn in range(1, 10):
        d.evaluate_turn(state, turn, prepared=["AB"[turn % 2]], progress=progress)
    assert state["phase"] == "normal"


@pytest.mark.parametrize("w", [4, 6, 8, 12, 16, 32])
def test_bounds(w):
    from agents.retail_livelock import LivelockDetector
    d, state = LivelockDetector(window_size=w), {}
    for turn in range(1, 100):
        d.evaluate_turn(state, turn, prepared=[str(turn)])
    assert len(state["window"]) == w and len(state["counts"]) <= 2*w


def test_semantics():
    from agents.retail_livelock import semantic_op_fingerprint
    def fp(version, **extra):
        return semantic_op_fingerprint(*SESSION, "bound", "return", ARGS[0], {**PARAMS, **extra}, version)
    assert fp(1, op_id="a") == fp(1, op_id="b", timestamp=123)
    assert fp(1) != fp(2) != fp(2, item_ids=["other"])

def test_recovery_cancel(tmp_path):
    f = Loop(tmp_path)
    f.start()
    f.send(CONFLICT)
    f.send(CONFLICT)
    f.send("Got it, please continue.")
    assert "HO-" in f.send(CONFLICT).response
    assert f.events.count("return_prepared") == 3
    assert "return_requested" not in f.events


def test_repeated_display(tmp_path):
    f = Fake(tmp_path)
    f.start()
    for _ in range(3):
        result = f.send("What about the fee?")
    assert result.response_guard["livelock_reason"] == "stalled_no_progress"
    assert "return_requested" not in f.events


@pytest.mark.parametrize("factory", [retail_hooks.single_agent_hooks, retail_hooks.role_hooks])
def test_execution_bypass(factory):
    hook = next(h for h in factory() if h.name == "livelock_prepare")
    pending = [dict(kind="return", args=PARAMS, status="displayed")]
    req = SimpleNamespace(detector=object(), retail_pending=pending)
    assert hook.pre_tool(SimpleNamespace(req=req), TOOL, PARAMS) is None


def test_alternating_targets():
    from agents.retail_livelock import LivelockDetector
    d, state = LivelockDetector(), {}
    d.evaluate_turn(state, 1, prepared=["a"], versions=["order-a"])
    d.evaluate_turn(state, 2, prepared=["b"], versions=["order-b"])
    assert d.check_prepare_allowed(state, "a", "order-a") is None


@pytest.mark.parametrize("reply", [
    "Option 1.",
    "Keep these terms.",
    "Prepare it again.",
    "Proceed with these terms.",
    "Option 1. Keep these terms and prepare the return again.",
])
def test_f1_semantic_recovery_never_authorizes_write_directly(tmp_path, reply):
    """F1.2: context-aware recovery allows one bounded re-prepare, NEVER direct execution."""
    f = Loop(tmp_path)
    f.clarify_reply = "Please choose:\n1. Keep these terms and re-prepare.\n2. Change details.\n3. Stop."
    f.start()
    f.send(CONFLICT)
    f.send(CONFLICT)
    assert f.events.count("return_prepared") == 2
    # End-to-end through Loop with assistant clarification options naturally recorded in dialogue
    res = f.send(reply)
    assert res.response_guard["livelock_phase"] == "bounded_recovery"
    # Recovery ONLY prepares; NO write execution without explicit later confirmation!
    assert f.events.count("return_prepared") == 3
    assert f.events.count("return_requested") == 0
    f.approve = True
    f.send("Yes, please proceed as listed.")
    assert f.events.count("return_requested") == 1


@pytest.mark.parametrize("reply", [
    "Option 3.",
    "Option 2. Change details instead.",
    "No, it must be refunded to the original card, not the gift card.",
    "Never mind, stop.",
    "Only return one item instead.",
])
def test_f1_reject_stop_or_param_change_does_not_activate_same_fp_recovery(reply):
    from agents.retail_livelock import LivelockDetector

    d = LivelockDetector()
    state = {"phase": "clarify", "fp": "fp-1", "budget": 1, "message": "prev-digest"}
    clarify_msg = "Options:\n1. Keep these terms.\n2. Change details.\n3. Stop and cancel."
    d.begin_turn(state, reply, last_assistant=clarify_msg)
    assert state["recover"] is False


def test_f1_option_1_blocked_when_context_option_1_means_stop():
    """Option 1 must inspect assistant context: if Option 1 is Stop, do NOT trigger recovery."""
    from agents.retail_livelock import LivelockDetector

    d = LivelockDetector()
    state = {"phase": "clarify", "fp": "fp-1", "budget": 1, "message": "prev-digest"}
    d.begin_turn(state, "Option 1.", last_assistant="1. Stop and cancel this request.\n2. Keep these terms.")
    assert state["recover"] is False
    # Picking Option 2 (which maps to Keep these terms) recovers cleanly
    d.begin_turn(state, "Option 2.", last_assistant="1. Stop and cancel this request.\n2. Keep these terms.")
    assert state["recover"] is True


def test_f1_param_revision_and_target_switch_reset_to_normal():
    """Revised parameters or switching to a different target/order produce a fresh fp and succeed."""
    from agents.retail_livelock import LivelockDetector

    d, state = LivelockDetector(), {}
    d.evaluate_turn(state, 1, prepared=["fp-order1-v1"], versions=["v1"])
    d.evaluate_turn(state, 2, prepared=["fp-order1-v1"], versions=["v1"])
    assert d.check_prepare_allowed(state, "fp-order1-v1", "v1") == "same_op_repeat_livelock"
    d.evaluate_turn(state, 3, blocked=("fp-order1-v1", "same_op_repeat_livelock"))
    assert state["phase"] == "clarify"
    # Revised parameters (new fp) or different target order are allowed immediately without burning budget
    assert d.check_prepare_allowed(state, "fp-order1-revised", "v1") is None
    assert d.check_prepare_allowed(state, "fp-order2", "v2") is None
    phase = d.evaluate_turn(state, 4, prepared=["fp-order1-revised"], versions=["v1"])
    assert phase == "normal"


@pytest.mark.parametrize("previous,message", [
    # Case 1: Stop + keep original order vs prepare again
    ("1. Stop and keep my original order.\n2. Prepare it again.", "Option 1."),
    # Case 2: Change the terms vs keep the same terms
    ("1. Change the terms.\n2. Keep the same terms.", "Option 1."),
    # Case 3: Inline multi-option on a single line
    ("1. Stop. 2. Keep these terms.", "Option 1."),
    # Case 4: Negated re-prepare command
    ("1. Keep these terms.\n2. Stop.", "Do not prepare it again."),
    # Additional negation scope & original-order vs proposed-terms variants (EN & ZH)
    ("1. Keep these terms.\n2. Stop.", "Don't prepare it again."),
    ("1. Keep these terms.\n2. Stop.", "Please do not proceed with these terms."),
    ("1. Keep these terms.\n2. Stop.", "I want to keep my original order."),
    ("1. Keep these terms.\n2. Stop.", "Not option 1."),
    ("1. 停止并保留原订单。\n2. 按当前条件重新准备。", "选项1"),
    ("1. 停止。2. 保留这些条件。", "选项1"),
    ("1. 保留这些条件。\n2. 停止。", "不要重新准备"),
    ("1. 保留这些条件。\n2. 停止。", "还是保留原订单吧"),
    # Ambiguous / unparseable option stays conservatively in clarify
    ("You can stop and keep your original order, or prepare it again.", "Option 1."),
    ("1. Keep these terms.\n2. Stop.", "Option 1 or Option 2."),
    ("1. Keep these terms.\n2. Stop.", "Option 9."),
])
def test_f1_negation_inline_options_and_original_order_never_recover(previous, message):
    from agents.retail_livelock import LivelockDetector

    state = {"phase": "clarify", "fp": "x", "budget": 1}
    LivelockDetector().begin_turn(state, message, last_assistant=previous)
    assert state["recover"] is False


@pytest.mark.parametrize("previous,message", [
    ("1. Stop and keep my original order.\n2. Prepare it again.", "Option 2."),
    ("1. Change the terms.\n2. Keep the same terms.", "Option 2."),
    ("1. Stop. 2. Keep these terms.", "Option 2."),
    ("1. 停止并保留原订单。\n2. 按当前条件重新准备。", "选项2"),
    ("1. 停止。2. 保留这些条件。", "第2个"),
    ("1. Keep these terms.\n2. Stop.", "按这些条件重新准备"),
])
def test_f1_valid_structured_option_and_zh_recovery_still_work(previous, message):
    from agents.retail_livelock import LivelockDetector

    state = {"phase": "clarify", "fp": "x", "budget": 1}
    LivelockDetector().begin_turn(state, message, last_assistant=previous)
    assert state["recover"] is True


def test_f1_active_goals_participate_in_recovery_eligibility():
    from agents.retail_livelock import LivelockDetector

    d = LivelockDetector()
    # Enter clarify while goal g1 (order #W5257743) is active
    state = {}
    d.evaluate_turn(state, 1, prepared=["fp-1"], versions=["v1"], goals=["g1"])
    d.evaluate_turn(state, 2, prepared=["fp-1"], versions=["v1"], goals=["g1"])
    d.evaluate_turn(state, 3, blocked=("fp-1", "same_op_repeat_livelock"), goals=["g1"])
    assert state["phase"] == "clarify"

    # No active goals left -> cannot recover old clarify fp
    s_empty = dict(state)
    d.begin_turn(s_empty, "Keep these terms.", active_goals=[])
    assert s_empty["recover"] is False

    # Active goals switched completely to an unrelated goal g2 -> cannot recover g1's fp
    s_switched = dict(state)
    d.begin_turn(s_switched, "Keep these terms.", active_goals=[{"id": "g2", "order_id": "#W9999999"}])
    assert s_switched["recover"] is False

    # Message explicitly names a different order than active goal -> cannot recover same fp
    s_other_order = dict(state)
    d.begin_turn(
        s_other_order,
        "Keep these terms for order #W9999999.",
        active_goals=[{"id": "g1", "order_id": "#W5257743"}],
    )
    assert s_other_order["recover"] is False

    # Clarified goal g1 still active -> recovery allowed (bounded to re-prepare only)
    s_same = dict(state)
    d.begin_turn(s_same, "Keep these terms.", active_goals=[{"id": "g1", "order_id": "#W5257743"}])
    assert s_same["recover"] is True
