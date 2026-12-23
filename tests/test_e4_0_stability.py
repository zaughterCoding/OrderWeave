"""Portable offline fixtures for stability and task-paired pass^k."""

import json
import subprocess
import sys

import pytest

from evaluation.harness.compare import GateConfig, compare, paired_pass_k_delta
from evaluation.harness.stability import analyze_run, write_stability_report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


def fixture(root, cases, n=3):
    write(root / "plan.json", dict(task_ids=list(cases), trials=n, suite="dev", suite_digest="x"))
    for task, failures in cases.items():
        for trial in range(1, n + 1):
            reason = failures.get(trial)
            if reason == "missing":
                continue
            path = root / "sessions" / task / f"trial-{trial}"
            row = dict(task_id=task, trial=trial, suite="dev", turns=1, valid=reason != "invalid",
                       success=reason in (None, "invalid"), termination="USER_STOP",
                       db_reward=int(reason in (None, "nl", "stop", "early")), nl_reward=int(reason != "nl"),
                       changed={"orders": ["O"]}, db_status="OK", nl_status="OK")
            if reason == "stop":
                row.update(termination="BUDGET_STOP", valid=False, nl_reward=None)
            if reason == "early":
                row.update(termination="HANDOFF", complete=False)
            if reason == "infra":
                row.update(eval_error="judge unavailable", valid=False)
            if reason == "db":
                row.update(changed={"orders": []})
            if reason == "sparse":
                write(path / "result.json", dict(task_id=task, trial=trial, suite="dev", valid=True, success=False))
                continue
            write(path / "result.json", row)
            name = "get_order_details" if reason == "wrong" else "cancel_pending_order"
            events = [dict(event_type="identity_bound", event_id="a"),
                      dict(event_type="cancel_displayed", op_id="op", event_id="b")]
            if reason != "db":
                events.append(dict(event_type="cancel_executed", event_id="c", op_id="op", order_id="O"))
            guard = {}
            if reason == "auth":
                guard.update(blocked=True, action="block")
            if reason == "stop":
                guard.update(no_progress_action="closed_and_handoff")
            result = dict(success=reason != "arg")
            if reason == "arg":
                result.update(error_code="invalid_arg")
            span = dict(kind="tool", tool=name, success=True, result_success=result["success"])
            extra = dict(tool_name=name, input=dict(order_id="O"), result=result)
            plan = dict(accepted=["remove" if reason == "goal" else "add"], rejected=[])
            turn = dict(type="turn", turn=1, agent_success=True, store_events=events,
                        pending_before=[], pending_after=[], context=dict(plan_update=plan),
                        response_guard=guard, trace=[span])
            write(path / "events.jsonl", turn)
            write(path / "dialogue.json", dict(events=events, turns=[dict(tool_traces=[extra])]))
    return root


def test_matrix_and_cli(tmp_path):
    cases = {
        "pass": {}, "wrong": {1: "wrong"}, "arg": {3: "arg"}, "auth": {2: "auth"},
        "db": {3: "db"}, "stop": {3: "stop"}, "nl": {3: "nl"},
        "mix": {2: "wrong", 3: "arg"}, "clear": dict.fromkeys(range(1, 4), "stop"),
        "sparse": dict.fromkeys(range(1, 4), "sparse"),
    }
    root = fixture(tmp_path / "matrix", cases)
    r = write_stability_report(root, tmp_path)
    assert [x["count"] for x in r["buckets"].values()] == [1, 6, 1, 2]
    assert r["priority_queue"] == list(cases)[1:]
    assert r["pass_k"] == pytest.approx({"pass^1": 16/30, "pass^2": .3, "pass^3": .1})
    assert r["per_task"]["wrong"]["reference_trial"] == 2
    for key, dim, cause in [
        ("wrong", "tool_selection", "missing_or_wrong_tool_call"),
        ("arg", "tool_args_or_exec", "tool_arg_or_exec_failure"),
        ("auth", "auth_or_confirm", "auth_or_confirmation_flow_failure"),
        ("db", "write_commit_or_db", "incomplete_write_or_db_divergence"),
        ("stop", "termination", "no_progress_or_budget_stop"),
        ("clear", "termination", "no_progress_or_budget_stop"),
        ("nl", "unknown", "nl_communication_gap"),
        ("sparse", "unknown", "unknown"),
    ]:
        for f in r["per_task"][key]["failures"]:
            div = f["first_evidenced_divergence"]
            assert div["dimension"] == dim
            assert div["has_reference_pass"] == (key not in ("clear", "sparse"))
            assert f["probable_root_cause"] == cause
    wrong = r["per_task"]["wrong"]["failures"][0]
    assert wrong["terminal_symptom"] == "db_state_mismatch"
    assert wrong["first_evidenced_divergence"]["turn"] == 1
    assert {s["task_id"] for s in r["needs_human_review_samples"]} == {"sparse", "nl", "stop", "clear"}
    assert all("trace_view" in s["trace_view_cmd"] for s in r["needs_human_review_samples"])
    cluster = r["root_cause_clusters"]["tool_arg_or_exec_failure"]
    assert cluster["exclusive_task_ids"] == ["arg"]
    assert cluster["affected_task_ids"] == ["arg", "mix"]
    assert cluster["bucket_breakdown"] == {"2/3": 1, "1/3": 1}
    assert cluster["failed_trials_count"] == 2
    assert cluster["potential_pass3_gain_exclusive"] == .1
    assert cluster["potential_pass3_gain_upper_bound"] == .2
    assert "not additive" in cluster["note"]
    output, md = tmp_path / "cli.json", tmp_path / "cli.md"
    subprocess.run([sys.executable, "-m", "evaluation.harness.stability", str(root),
                    "--output", str(output), "--markdown", str(md)], check=True)
    assert json.loads(output.read_bytes()) == r
    assert md.read_bytes() == (tmp_path / "stability.md").read_bytes()


def test_compact_trace_enrichment_and_plan(tmp_path):
    r = analyze_run(fixture(tmp_path, {"x": {1: "goal", 2: "arg"}}))
    x = r["per_task"]["x"]
    assert x["reference_trial"] == 3
    assert x["failures"][0]["first_evidenced_divergence"]["dimension"] == "goal_plan"
    assert x["failures"][0]["needs_human_review"]
    trace = x["traces"]["2"]
    assert trace["tools"] == [dict(turn=1, node_ref="events.jsonl:1/trace/0", tool_name="cancel_pending_order",
                                    ok=False, error_code="invalid_arg", blocked_by=None, target_order_id="O")]
    assert [e["event"] for e in trace["auth"]] == ["identity_bound", "cancel_displayed"]
    assert len(trace["writes"]) == 1


def test_paired(tmp_path):
    b = fixture(tmp_path / "b", {"a": {1: "arg"}, "b": {}, "c": {1: "arg", 2: "arg"},
                                 "d": {3: "missing"}, "e": {3: "invalid"}})
    a = fixture(tmp_path / "a", {"a": {}, "b": {1: "arg"}, "c": {},
                                 "d": {3: "invalid"}, "e": {3: "missing"}})
    result = compare(b, a, GateConfig(min_paired_tasks=1))
    assert result["decision"] == "INCONCLUSIVE"
    assert "observed_pair_coverage" in result["reasons"]
    assert result["paired"]["delta"] == .1333
    assert result["paired"]["fixed"] == 3 and result["paired"]["broken"] == 1
    s = result["stability"]
    assert s == paired_pass_k_delta(b, a)
    assert s["planned_common_tasks_count"] == 5
    assert s["stable_tasks_before"] == 1 and s["stable_tasks_after"] == 2
    assert s["stabilized_tasks"] == ["a", "c"] and s["destabilized_tasks"] == ["b"]
    assert s["net_stable_tasks"] == 1
    assert s["bucket_transitions"] == {"2/3->3/3": 1, "3/3->2/3": 1, "1/3->3/3": 1, "2/3->2/3": 2}
    for key, old, new in [("pass^1", 10/15, 12/15), ("pass^2", 6/15, 9/15), ("pass^3", .2, .4)]:
        m = s["pass_k"][key]
        assert [m["before"], m["after"], m["delta"]] == pytest.approx([old, new, new-old])
    assert s["pass_k"]["pass^3"]["ci95"] == [-.4, .8]
    valid = s["valid_paired_descriptive"]
    assert valid["tasks"] == 3 and valid["pass_k"]["pass^3"]["delta"] == pytest.approx(1/3)
    assert len(analyze_run(b)["not_run"]) == len(analyze_run(b)["invalid"]) == 1


def test_general_trials_and_incomparable(tmp_path):
    a = fixture(tmp_path / "a", {"x": {1: "early"}, "y": {1: "infra"}}, 2)
    b = fixture(tmp_path / "b", {"x": {}}, 1)
    r = analyze_run(a)
    assert r["buckets"]["1/2"]["task_ids"] == ["x", "y"]
    assert set(r["root_cause_clusters"]) == {"premature_stop_or_handoff", "infra_or_eval_error"}
    s = compare(b, a)["stability"]
    assert s["comparable_trials"] is None and s["pass_k"] == {}
    assert s["planned_common_tasks_count"] == 1


def test_absent_trace_is_not_a_missing_call(tmp_path):
    root = fixture(tmp_path, {"a": {2: "wrong", 3: "sparse"}})
    case = root / "sessions/a/trial-2"
    turn = json.loads((case / "events.jsonl").read_bytes())
    write(case / "events.jsonl", dict(turn, trace=[]))
    write(case / "dialogue.json", dict(turns=[dict(tool_traces=[])], events=turn["store_events"]))
    data = analyze_run(root)
    first, second = data["per_task"]["a"]["failures"]
    assert first["probable_root_cause"] == "missing_or_wrong_tool_call"
    assert first["first_evidenced_divergence"]["fail_evidence"] is None
    assert second["first_evidenced_divergence"]["dimension"] == "unknown"
    assert second["probable_root_cause"] == "unknown" and second["needs_human_review"]


def test_invalid_identity_and_broken_record(tmp_path):
    root = fixture(tmp_path, {"a": {3: "missing"}})
    write(root / "sessions/a/trial-1/result.json", dict(task_id="a", trial=True, suite="dev",
                                                       valid=True, success=True))
    (root / "sessions/a/trial-2/result.json").write_text("{", encoding="utf8")
    r = analyze_run(root)
    assert r["pass_k"]["pass^1"] == 0
    assert len(r["identity_errors"]) == len(r["invalid"]) == 2
    assert len(r["needs_human_review_samples"]) == 3
    assert r["per_task"]["a"]["failures"][-1]["terminal_symptom"] == "missing_record"


def test_guard_precedes_tool_and_db(tmp_path):
    root = fixture(tmp_path, {"x": {1: "wrong"}})
    path = root / "sessions/x/trial-1/events.jsonl"
    turn = json.loads(path.read_bytes())
    turn["response_guard"] = dict(record=dict(action="reject", blocked=True))
    write(path, turn)
    f = analyze_run(root)["per_task"]["x"]["failures"][0]
    assert f["first_evidenced_divergence"]["dimension"] == "auth_or_confirm"
    assert f["probable_root_cause"] == "auth_or_confirmation_flow_failure"


def test_argument_diff_and_order_independent_changes(tmp_path):
    root = fixture(tmp_path, {"x": {1: "nl", 2: "nl"}})
    path = root / "sessions/x/trial-1/dialogue.json"
    dialogue = json.loads(path.read_bytes())
    dialogue["turns"][0]["tool_traces"][0]["input"]["reason"] = "sensitive"
    write(path, dialogue)
    for i in (1, 2, 3):
        path = root / f"sessions/x/trial-{i}/result.json"
        result = json.loads(path.read_bytes())
        result["changed"] = ["A", "B"] if i == 3 else ["B", "A"]
        write(path, result)
    r = analyze_run(root)
    first, second = r["per_task"]["x"]["failures"]
    div = first["first_evidenced_divergence"]
    assert div["dimension"] == "tool_args_or_exec"
    assert div["fail_evidence"]["differing_arguments"] == ["reason"]
    assert "sensitive" not in json.dumps(r)
    assert second["probable_root_cause"] == "nl_communication_gap"

@pytest.mark.parametrize("reason,extra_plan,expected", [
    ("arg", {}, "tool_arg_or_exec_failure"),
    ("db", {"accepted": [], "rejected": []}, "incomplete_write_or_db_divergence"),
    ("arg", {"accepted": ["remove"]}, "tool_arg_or_exec_failure"),
    ("db", {"active_goals": ["new"]}, "incomplete_write_or_db_divergence"),
])
def test_waiting_turn_does_not_mask_business_failure(tmp_path, reason, extra_plan, expected):
    root = fixture(tmp_path, {"x": {3: reason}})
    pending = dict(kind="cancel", order_id="O", status="displayed")
    for i in range(1, 4):
        case = root / "sessions/x" / f"trial-{i}"
        last = json.loads((case / "events.jsonl").read_bytes())
        dialogue = json.loads((case / "dialogue.json").read_bytes())
        result = json.loads((case / "result.json").read_bytes())
        first = dict(type="turn", turn=1, agent_success=True, trace=[], pending_after=[pending],
                     store_events=last["store_events"][:2], context=last.pop("context"))
        last.update(turn=3 if i == 3 else 2, pending_before=[pending], store_events=last["store_events"][2:])
        rows = [first, last]
        if i == 3:
            rows.insert(1, dict(first, turn=2, store_events=[], pending_before=[pending],
                                context=dict(plan_update=extra_plan)))
        dialogue["turns"] = [dict(tool_traces=[]) for _ in rows[:-1]] + dialogue["turns"]
        write(case / "dialogue.json", dialogue)
        write(case / "result.json", dict(result, turns=len(rows)))
        (case / "events.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
    task = analyze_run(root)["per_task"]["x"]
    trace = task["traces"]["3"]
    assert trace["aligned_stream"] and len(trace["auth"]) > len(task["traces"]["1"]["auth"])
    assert len(trace["goals"]) == (2 if extra_plan.get("accepted") or "active_goals" in extra_plan else 1)
    assert task["failures"][0]["probable_root_cause"] == expected


@pytest.mark.parametrize("term,error,expected", [
    ("BUDGET_STOP", None, "no_progress_or_budget_stop"),
    ("API_ERROR", None, "infra_or_eval_error"),
    ("USER_STOP", "judge failed", "infra_or_eval_error"),
])
def test_truncated_run_with_retry_and_partial_changes(tmp_path, term, error, expected):
    root = fixture(tmp_path, {"x": {3: "db"}})
    case = root / "sessions/x/trial-3"
    row = json.loads((case / "result.json").read_bytes())
    write(case / "result.json", dict(row, valid=False, turns=2, termination=term, eval_error=error))
    turn = json.loads((case / "events.jsonl").read_bytes())
    turn["trace"][0]["blocked_by"] = "one_tool_per_response"
    write(case / "events.jsonl", turn)
    task = analyze_run(root)["per_task"]["x"]
    assert task["bucket"] == "2/3" and not task["traces"]["3"]["aligned_stream"]
    failure = task["failures"][0]
    assert failure["terminal_symptom"] == "policy_or_auth_violation_attempt"
    assert failure["probable_root_cause"] == expected
    assert failure["first_evidenced_divergence"]["dimension"] == "termination"


def test_comparable_no_progress_before_write_diff(tmp_path):
    root = fixture(tmp_path, {"x": {3: "db"}})
    path = root / "sessions/x/trial-3/events.jsonl"
    turn = json.loads(path.read_bytes())
    turn["response_guard"] = dict(no_progress_action="closed_and_handoff")
    write(path, turn)
    task = analyze_run(root)["per_task"]["x"]
    assert task["traces"]["3"]["aligned_stream"]
    assert task["failures"][0]["probable_root_cause"] == "no_progress_or_budget_stop"


def test_pending_fallback_ignores_repeated_state_but_keeps_transitions():
    from evaluation.harness.stability import _auth_difference

    bound = dict(event="identity_bound", turn=1)
    shown = dict(event="pending_after", status="displayed", turn=1, order_id="O")
    waiting = dict(shown, event="pending_before", turn=2)
    left = dict(auth=[bound, shown])
    right = dict(auth=[bound, shown, waiting, dict(shown, turn=2)])
    assert _auth_difference(left, right) is None
    right["auth"].append(dict(shown, turn=3, status="cancelled"))
    assert _auth_difference(left, right)[1]["status"] == "cancelled"
