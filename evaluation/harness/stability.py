"""Offline stability attribution over the complete planned trial grid."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from . import diagnose, report
from .session import INFRA_TERMINATIONS, is_write_event

AUTH = "auth_or_confirmation_flow_failure"
TOOL = "tool_arg_or_exec_failure"
DB = "incomplete_write_or_db_divergence"
STOP = "no_progress_or_budget_stop"
EARLY = "premature_stop_or_handoff"
INFRA = "infra_or_eval_error"
NL = "nl_communication_gap"
NOTE = "Upper bounds are not additive across root causes. Gains refer to pass^trials."


def _read_dialogue(case):
    try:
        data = diagnose.read(case / "dialogue.json")
        return data if isinstance(data, dict) else {}
    except (ValueError, UnicodeError):
        return {}


def _trace(case, result):
    path = case / "events.jsonl"
    rows, intact = diagnose._stream(path, result.get("turns"))
    dialogue = _read_dialogue(case)
    trace = dict(auth=[], goals=[], tools=[], writes=[], stops=[], issues=[])
    scores = ("termination", "db_status", "db_reward", "nl_status", "nl_reward",
              "eval_error", "complete", "valid", "changed")
    trace["result"] = {k: result.get(k) for k in scores}
    trace["identity_bound"] = (result.get("safety") or {}).get("identity_bound")
    audited = diagnose._dialogue_audit(dialogue, result.get("turns"))
    trace["aligned_stream"] = intact or (not path.exists() and audited)
    if not trace["aligned_stream"]:
        trace["issues"].append("missing or incomplete event stream")
    if not audited:
        trace["issues"].append("missing or incomplete dialogue")
    if not result["valid"]:
        trace["issues"].append("missing or invalid slot")
    if result.get("identity_mismatch"):
        trace["issues"].append("slot identity mismatch")

    def add(group, turn, ref, **fields):
        if group == "goals" and fields["event"] == "plan_update":
            value = fields["value"]
            if (isinstance(value, dict) and not value.get("accepted") and not value.get("rejected")
                    and set(value) <= {"accepted", "rejected"}):
                return
        trace[group].append(dict(turn=turn, node_ref=ref, **fields))

    # Turn-local tool_traces also survive when dialogue.json is unavailable.
    turns = list(dialogue.get("turns") or [])
    for i, row in rows:
        if row.get("type") != "turn":
            continue
        t, ref = row.get("turn"), f"events.jsonl:{i}"
        if type(t) is int and t > 0 and row.get("tool_traces") and t <= len(rows):
            while len(turns) < t:
                turns.append({})
            if not turns[t - 1].get("tool_traces"):
                turns[t - 1] = row
        context = row.get("context") or {}
        for source in (row, context, context.get("compaction") or {}):
            for key in ("request_plan", "plan_update", "active_goals"):
                if key in source:
                    add("goals", t, ref, event=key, value=source[key])
        for key in ("pending_before", "pending_after"):
            for item in row.get(key) or []:
                if not isinstance(item, dict):
                    continue
                add("auth", t, ref, event=key, status=item.get("status"),
                    kind=item.get("kind"), order_id=item.get("order_id"),
                    approved=item.get("confirmation_approved"))
        if row.get("no_progress_action"):
            add("stops", t, ref, action=row["no_progress_action"])
        if row.get("escalated"):
            add("stops", t, ref, action="escalated")

    for t, ref, kind, data in diagnose.nodes(path, dict(dialogue, turns=turns), rows):
        if kind == "tool":
            res = data.get("result")
            res = res if isinstance(res, dict) else {}
            args = data.get("input") or data.get("arguments") or data.get("args") or {}
            name = data.get("tool") or data.get("tool_name") or data.get("name")
            code = res.get("error_code") or data.get("error_code")
            block = data.get("blocked_by") or res.get("blocked_by")
            ok = data.get("result_success", data.get("ok", data.get("success")))
            ok = res.get("success", res.get("ok", ok))
            target = data.get("target_order_id") or res.get("target_order_id") or res.get("order_id")
            if isinstance(args, dict):
                target = args.get("order_id") or target
            add("tools", t, ref, tool_name=name, ok=ok, error_code=code,
                blocked_by=block, target_order_id=target, _args=args)
            if not name or (ok is None and not code and not block):
                trace["aligned_stream"] = False
                trace["issues"].append(f"incomplete tool span at {ref}")
            if block or str(code).lower() in {
                "confirmation_required", "identity_required", "unauthorized", "forbidden",
                "identity_not_bound", "not_authorized", "policy_violation",
            }:
                add("auth", t, ref, event="blocked", reason=block or code, tool=name)
        elif kind == "guard":
            guard = data.get("record") or data
            if guard.get("no_progress_action"):
                add("stops", t, ref, action=guard["no_progress_action"])
            terminal_block = guard.get("terminal") and not guard.get("no_progress_action")
            if guard.get("blocked") or terminal_block or guard.get("action") in {
                "block", "blocked", "reject", "suppress",
            }:
                add("auth", t, ref, event="guard", action=guard.get("action"),
                    terminal=guard.get("terminal"))
        elif kind == "store":
            event = data["event_type"]
            fields = dict(event=event, order_id=data.get("order_id"), tool=data.get("tool"))
            if is_write_event(event):
                add("writes", t, ref, **fields)
            elif event == "handoff_requested":
                add("stops", t, ref, action=event)
            elif event == "identity_bound" or event.startswith(("pending", "confirmation")) or event.endswith(
                ("_prepared", "_displayed", "_approved", "_cancelled", "_canceled", "_rejected")
            ):
                add("auth", t, ref, **fields)
            elif event in ("plan_update", "request_plan"):
                add("goals", t, ref, event=event, value=data.get("payload"))
    for group in ("auth", "tools", "goals", "writes", "stops"):
        trace[group].sort(key=lambda e: e["turn"] or float("inf"))
    if not any(trace[k] for k in ("auth", "tools", "goals", "writes", "stops")):
        trace["issues"].append("no structured milestones")
    return trace


def _difference(left, right, keys=None):
    """Align by milestone order, ignoring offsets and run-local identifiers."""
    for p, f in zip_longest(left, right):
        if p is None or f is None:
            return p, f
        fields = keys or (p.keys() | f.keys()) - {"turn", "node_ref"}
        if any(p.get(k) != f.get(k) for k in fields
               if k != "target_order_id" or None not in (p.get(k), f.get(k))):
            return p, f
        # Keep raw argument values (including customer details) out of reports.
        if keys and "ok" in keys and p.get("_args") and f.get("_args") and p["_args"] != f["_args"]:
            a, b = p["_args"], f["_args"]
            if isinstance(a, dict) and isinstance(b, dict):
                changed = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
                return dict(p, differing_arguments=changed), dict(f, differing_arguments=changed)
    return None


def _auth_difference(p, f):
    """Prefer lifecycle events over the duration of a pending confirmation."""
    snapshots = {"pending_before", "pending_after"}
    left, right = [[e for e in trace["auth"] if e["event"] not in snapshots] for trace in (p, f)]
    diff = _difference(left, right)
    if diff or any(e["event"] not in {"identity_bound", "blocked", "guard"} for e in left + right):
        return diff

    def pending(trace):
        previous = None
        for event in trace["auth"]:
            if event["event"] in snapshots:
                state = {k: v for k, v in event.items() if k not in {"turn", "node_ref", "event"}}
                if state != previous:
                    yield dict(event, event="pending")
                    previous = state

    return _difference(pending(p), pending(f))


def _attribute(p, f, symptom):
    r = f["result"]
    term = r["termination"]
    category = symptom["category"]

    def found(dim, cause, left=None, right=None):
        node = right or left or {}
        def public(evidence):
            return {k: v for k, v in evidence.items() if k != "_args"} if evidence else None

        return cause, dict(dimension=dim, turn=node.get("turn"), node_ref=node.get("node_ref"),
                           pass_evidence=public(left), fail_evidence=public(right), has_reference_pass=p is not None)

    def score(dim, cause, *keys):
        def evidence(trace):
            return dict(node_ref="result.json", **{k: trace["result"][k] for k in keys})
        return found(dim, cause, evidence(p) if p else None, evidence(f))

    if "slot identity mismatch" in f["issues"]:
        return found("unknown", "unknown")
    if category == "missing_record":
        return found("unknown", INFRA, None, symptom)
    if category == "infra_error":
        return found("termination", INFRA, None, symptom)
    if r["eval_error"] or term == "API_ERROR" or term in INFRA_TERMINATIONS - {"BUDGET_STOP"}:
        return score("termination", INFRA, "eval_error", "termination")

    comparable = p and p["aligned_stream"] and f["aligned_stream"]
    # A cutoff can leave partial writes and earlier, recoverable guard warnings.
    cutoff = None
    for stop in f["stops"]:
        if stop["action"] in ("closed_and_handoff", "already_closed_short_circuit", "stop"):
            if not p or not any(s["action"] == stop["action"] for s in p["stops"]):
                cutoff = found("termination", STOP, None, stop)
                break
    if not cutoff and term in ("BUDGET_STOP", "MAX_STEPS", "NO_PROGRESS", "NO_PROGRESS_STOP"):
        cutoff = score("termination", STOP, "termination")
    if not cutoff and category == "budget_stop":
        cutoff = found("termination", STOP, None, symptom)
    if cutoff and not comparable:
        return cutoff

    if p and isinstance(p["identity_bound"], bool) and isinstance(f["identity_bound"], bool):
        if p["identity_bound"] != f["identity_bound"]:
            return found("auth_or_confirm", AUTH, *(
                dict(node_ref="result.json/safety", identity_bound=x["identity_bound"]) for x in (p, f)
            ))
    if comparable:
        diff = _auth_difference(p, f)
        if diff:
            return found("auth_or_confirm", AUTH, *diff)
        for dim, cause, keys in (
            ("tool_selection", "missing_or_wrong_tool_call", ("tool_name",)),
            ("tool_args_or_exec", TOOL, ("ok", "error_code", "blocked_by", "target_order_id")),
        ):
            diff = _difference(p["tools"], f["tools"], keys)
            if diff:
                return found(dim, cause, *diff)

    if cutoff:
        return cutoff
    if not comparable:
        if category in ("policy_or_auth_violation_attempt", "duplicate_write_attempt", "publish_guard_block"):
            return found("auth_or_confirm", AUTH, None, symptom)
        if category in ("tool_exec_error", "tool_arg_error"):
            return found("tool_args_or_exec", TOOL, None, symptom)
        for tool in f["tools"]:
            if tool["ok"] is False or tool["error_code"]:
                return found("tool_args_or_exec", TOOL, None, tool)
    if comparable:
        diff = _difference(p["writes"], f["writes"])
        if diff:
            return found("write_commit_or_db", DB, *diff)
    if p and all(isinstance(x["result"]["changed"], (dict, list)) for x in (p, f)):
        if _changes(p) != _changes(f):
            return score("write_commit_or_db", DB, "changed")
    if term in ("HANDOFF", "EARLY_STOP", "TRANSFER") or r["complete"] is False:
        return score("termination", EARLY, "termination", "complete")
    # A score mismatch alone does not locate a missing write.
    if comparable:
        diff = _difference(p["goals"], f["goals"])
        if diff:
            return found("goal_plan", "unknown", *diff)
    if r["db_reward"] == 0:
        return score("write_commit_or_db", DB, "db_status", "db_reward")
    if p and term not in (None, "unknown", p["result"]["termination"]):
        return score("termination", "unknown", "termination")
    if r["db_reward"] == 1 and (r["nl_reward"] == 0 or category == "nl_assertion_mismatch"):
        # A judge score alone locates no business node (E4 §4.1).
        return score("unknown" if p else "nl_assertion", NL, "db_reward", "nl_reward", "nl_status")
    return found("unknown", "unknown")


def _changes(trace):
    changed = trace["result"]["changed"]
    if isinstance(changed, list):
        return sorted(changed, key=str)
    return {k: sorted(v, key=str) if isinstance(v, list) else v for k, v in changed.items()}


def _clusters(tasks):
    groups = defaultdict(Counter)
    exclusive = defaultdict(list)
    for task, data in tasks.items():
        causes = [f["probable_root_cause"] for f in data["failures"]]
        if len(set(causes)) == 1:
            exclusive[causes[0]].append(task)
        for cause in causes:
            groups[cause][task] += 1
    return {
        cause: dict(
            root_cause=cause, affected_tasks_count=len(counts), affected_task_ids=list(counts),
            bucket_breakdown=dict(Counter(tasks[t]["bucket"] for t in counts)),
            failed_trials_count=sum(counts.values()), exclusive_task_ids=exclusive[cause],
            exclusive_tasks_count=len(exclusive[cause]),
            potential_pass3_gain_exclusive=len(exclusive[cause]) / len(tasks),
            potential_pass3_gain_upper_bound=len(counts) / len(tasks), note=NOTE,
        )
        for cause, counts in groups.items()
    }


def _slot(case, plan, task, trial):
    """Mirror report identity checks without resolving tasks_path or external manifests."""
    path = case / "result.json"
    try:
        raw = diagnose.read(path)
    except ValueError:
        raw = None
    row = raw if isinstance(raw, dict) else {}
    expected = dict(task_id=task, trial=trial)
    if "suite" in plan or "suite" in row:
        suite = plan.get("suite")
        expected["suite"] = suite if isinstance(suite, str) and suite.strip() else None
    mismatch = path.is_file() and any(
        v is None or type(row.get(k)) is not type(v) or row[k] != v for k, v in expected.items()
    )
    valid = not mismatch and row.get("valid") is True
    row = dict(row, valid=valid, success=valid and row.get("success") is True, identity_mismatch=mismatch)
    return row, diagnose.diagnose(case, result=row)


def analyze_run(run_dir: Path) -> dict:
    plan = diagnose.read(run_dir / "plan.json")
    n, ids = plan.get("trials"), plan.get("task_ids")
    if type(n) is not int or n < 1:
        raise ValueError("trials must be a positive integer")
    if not isinstance(ids, list) or any(
        not isinstance(t, str) or not t.strip() or t in (".", "..") or Path(t).name != t for t in ids
    ) or len(set(ids)) != len(ids):
        raise ValueError("task_ids must be unique non-empty task names")
    missing, invalid, mismatches = [], [], []
    tasks, counts, review = {}, {}, []
    buckets = {f"{c}/{n}": dict(count=0, task_ids=[]) for c in range(n, -1, -1)}
    for task in ids:
        root = run_dir / "sessions" / task
        numbers = range(1, n + 1)
        slots = {i: _slot(root / f"trial-{i}", plan, task, i) for i in numbers}
        passed = [i for i in numbers if slots[i][1]["outcome"] == "success"]
        counts[task] = len(passed)
        bucket = f"{len(passed)}/{n}"
        ref = min(passed, default=None)
        buckets[bucket]["count"] += 1
        buckets[bucket]["task_ids"].append(task)
        group = "stable_pass" if len(passed) == n else "unstable_partial" if passed else "stable_fail"
        traces = {str(i): _trace(root / f"trial-{i}", slots[i][0]) for i in numbers}
        failures = []
        tasks[task] = dict(successes=len(passed), bucket=bucket, group=group, reference_trial=ref,
                           passing_trials=passed, traces=traces, failures=failures)
        for i in numbers:
            if i in passed:
                continue
            case = root / f"trial-{i}"
            result, diagnosis = slots[i]
            identity = dict(task_id=task, trial=i)
            if diagnosis["outcome"] == "not_run":
                missing.append(identity)
            elif not result["valid"]:
                invalid.append(identity)
            if result["identity_mismatch"]:
                mismatches.append(identity)
            symptom = diagnosis["primary_failure"]
            p, f = traces.get(str(ref)), traces[str(i)]
            cause, div = _attribute(p, f, symptom)
            reasons = list(f["issues"])
            if p and p["issues"]:
                reasons.append("incomplete reference trace")
            if not diagnosis["safety_evidence_complete"]:
                reasons.append("incomplete safety evidence")
            if div["dimension"] == "unknown" or cause == "unknown":
                reasons.append("insufficient evidence for divergence or cause")
            if cause == NL:
                reasons.append("review dialogue against NL judgment")
            row = dict(task_id=task, trial=i, bucket=bucket, terminal_symptom=symptom["category"],
                       probable_root_cause=cause)
            failures.append(dict(row, reference_trial=ref, first_evidenced_divergence=div,
                                 needs_human_review=bool(reasons)))
            if reasons:
                review.append(dict(row, reason="; ".join(reasons),
                                   trace_view_cmd=f'python -m evaluation.harness.trace_view "{case}"'))
        for trace in traces.values():
            for tool in trace["tools"]:
                tool.pop("_args")
    queue = [t for t in sorted(tasks, key=lambda t: -counts[t]) if counts[t] < n]
    return dict(
        run_id=plan.get("run_id"), trials=n, total_tasks=len(tasks), planned=n * len(tasks),
        not_run=missing, invalid=invalid, identity_errors=mismatches,
        pass_k={f"pass^{k}": report.pass_hat_k(counts, n, k) for k in range(1, n + 1) if counts},
        per_task=tasks, buckets=buckets, priority_queue=queue, root_cause_clusters=_clusters(tasks),
        needs_human_review_samples=review, note=NOTE,
    )


def format_stability_markdown(report: dict) -> str:
    lines = [f"# Stability for {report['run_id']}", "",
             f"{report['total_tasks']} tasks × {report['trials']} trials", ""]
    lines.extend(f"- {k} = {v:.2%}" for k, v in report["pass_k"].items())
    lines.extend(["", "| Bucket | Count | Tasks |", "|---|---:|---|"])
    for b, data in report["buckets"].items():
        lines.append(f"| {b} | {data['count']} | {', '.join(data['task_ids'])} |")
    lines.extend(["", "## Potential gains", "", NOTE, "",
                  "| Cause | Failures | Exclusive | Upper bound |", "|---|---:|---:|---:|"])
    for k, c in report["root_cause_clusters"].items():
        lines.append(f"| {k} | {c['failed_trials_count']} | {c['potential_pass3_gain_exclusive']:.2%} "
                     f"| {c['potential_pass3_gain_upper_bound']:.2%} |")
    lines.extend(["", "## Priority queue", ""])
    for t in report["priority_queue"]:
        for f in report["per_task"][t]["failures"]:
            d = f["first_evidenced_divergence"]
            lines.append(f"- {t} ({f['bucket']}) trial {f['trial']} — {f['terminal_symptom']} → "
                         f"{f['probable_root_cause']} ({d['dimension']}, {d['node_ref']})")
    lines.extend(["", "## Human review", ""])
    lines.extend(f"- {r['reason']} — `{r['trace_view_cmd']}`" for r in report["needs_human_review_samples"])
    return "\n".join(lines) + "\n"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")


def _json(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def write_stability_report(run_dir: Path, out_dir: Path | None = None) -> dict:
    data = analyze_run(run_dir)
    target = out_dir or run_dir
    _write(target / "stability.json", _json(data))
    _write(target / "stability.md", format_stability_markdown(data))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    data = analyze_run(args.run_dir)
    if args.output:
        _write(args.output, _json(data))
    else:
        print(_json(data), end="")
    if args.markdown:
        _write(args.markdown, format_stability_markdown(data))


if __name__ == "__main__":
    main()
