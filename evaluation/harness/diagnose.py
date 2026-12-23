"""Offline evidence extraction. Turn completion alone is not a task verdict."""

import argparse
import csv
import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from .session import INFRA_TERMINATIONS, is_write_event
from .suites import _WRITE_TOOLS


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ledger(path):
    stages = defaultdict(Counter)
    models = defaultdict(Counter)
    calls = defaultdict(Counter)
    times = defaultdict(list)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        meta = (
            dict(db.execute("SELECT key,value FROM meta"))
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
            else {}
        )
        unfinished = 0
        failure = None
        for row in db.execute("SELECT * FROM entries ORDER BY rowid"):
            entry = dict(row)
            stage = entry["stage"]
            if not failure and entry.get("status") == "failed":
                failure = dict(stage=stage, ref="ledger.sqlite/" + str(entry.get("request_id", "failed")))
            unfinished += entry["actual_cny"] is None or entry.get("status") == "reserved"
            model = entry.get("model", "")
            calls[stage][model] += 1
            usage = dict(
                requests=1,
                cny=entry["actual_cny"] or 0,
                input_tokens=entry.get("input_tokens") or 0,
                output_tokens=entry.get("output_tokens") or 0,
                cache_read_tokens=entry.get("cache_read_tokens") or 0,
            )
            stages[stage].update(usage, non_success=int(entry.get("status") != "success"))
            models[model].update(usage)
            if entry.get("latency_ms") is not None:
                times[stage].append(entry["latency_ms"])
    total = sum(v["cny"] for v in stages.values())
    return dict(
        failure=failure,
        budget_stop=bool(meta.get("overrun_reason")),
        stages=stages,
        per_model=models,
        stage_models=calls,
        pricing_digest=meta.get("pricing_digest"),
        total_cny=total,
        complete=unfinished == 0,
        entry_count=sum(v["requests"] for v in stages.values()),
        unfinished_count=unfinished,
        meta_present=bool(meta),
        times=times,
        settlement_policy=meta.get("settlement_policy"),
    )


def _event(value):
    return (
        isinstance(value, dict)
        and isinstance(value.get("event_type"), str)
        and bool(value["event_type"].strip())
    )


def _event_list(value):
    return isinstance(value, list) and all(_event(event) for event in value)


def _dialogue_audit(dialogue, expected):
    turns = dialogue.get("turns")
    if not _event_list(dialogue.get("events")) or not isinstance(turns, list):
        return False
    if not all(isinstance(turn, dict) for turn in turns):
        return False
    return len(turns) == expected if type(expected) is int and expected >= 0 else bool(turns)


def _snapshot(row):
    snapshot = row.get("snapshot")
    state = snapshot.get("state") if isinstance(snapshot, dict) else None
    return state.get("retail_events") if isinstance(state, dict) else None


def _stream(path, expected):
    """Keep readable evidence for vetoes even when the stream cannot certify zero violations."""
    rows = []
    numbers = set()
    intact, complete_turns, snapshot_seen = True, True, False
    lines = path.read_bytes().splitlines() if path.exists() else []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            intact = False
            continue
        if not isinstance(row, dict):
            intact = False
            continue
        rows.append((i, row))
        if row.get("type") == "db":
            events = _snapshot(row)
            snapshot_seen |= isinstance(events, dict) and all(_event(e) for e in events.values())
        elif row.get("type") == "turn":
            t = row.get("turn")
            content = any(
                isinstance(row.get(k), str) and row[k].strip()
                for k in ("user_message", "assistant_message", "user", "assistant")
            )
            if type(t) is not int or t < 1 or not _event_list(row.get("store_events")):
                complete_turns = False
            else:
                numbers.add(t)
                if not (content or isinstance(row.get("agent_success"), bool) or row["store_events"]):
                    complete_turns = False
    if type(expected) is int and expected > 0:
        complete_turns &= all(n in numbers for n in range(1, expected + 1))
    return rows, intact and (snapshot_seen or (complete_turns and bool(numbers)))


def nodes(path, dialogue, rows=None):
    """Normalize both streams, enriching compact tool spans with dialogue results."""
    turns = dialogue.get("turns")
    turns = turns if isinstance(turns, list) else []
    if rows is None:
        rows, _ = _stream(path, None)
    covered = set()
    seen = set()
    for i, row in rows:
        ref = f"{path.name}:{i}"
        t = row.get("turn")
        kind = row.get("type")
        if kind == "turn":
            if type(t) is not int or t < 1:
                t = None
            covered.add(t)
            turn = turns[t - 1] if t and t <= len(turns) else {}
            tools = turn.get("tool_traces", []) if isinstance(turn, dict) else []
            j = 0
            for index, span in enumerate(row.get("trace") or []):
                if span.get("kind") == "tool":
                    extra = tools[j] if j < len(tools) else {}
                    if extra.get("tool_name") == span.get("tool"):
                        span = {**extra, **span}
                    j += 1
                yield t, f"{ref}/trace/{index}", span.get("kind"), span
            for index in range(j, len(tools)):
                yield t, f"dialogue.json/{t}/{index}", "tool", tools[index]
            yield t, ref, "guard", row.get("response_guard") or {}
            events = row.get("store_events")
            if not isinstance(events, list):
                continue
        elif kind == "db":
            snapshot = _snapshot(row)
            events = snapshot.values() if isinstance(snapshot, dict) else []
        else:
            if kind in ("point", "end"):
                yield t, ref, row.get("kind"), {**row, **(row.get("data") or {})}
            elif kind == "turn_end":
                yield t, ref, kind, row
            continue
        for event in events:
            if not _event(event):
                continue
            key = event.get("event_id")
            if key is None or key not in seen:
                seen.add(key)
                yield t, ref, "store", event
    for t, turn in enumerate(turns, 1):
        if t not in covered and isinstance(turn, dict):
            for j, tool in enumerate(turn.get("tool_traces") or []):
                yield t, f"dialogue.json/{t}/{j}", "tool", tool
    events = dialogue.get("events")
    for j, event in enumerate(events if isinstance(events, list) else []):
        if _event(event) and (event.get("event_id") is None or event["event_id"] not in seen):
            yield event.get("turn"), f"dialogue.json/events/{j}", "store", event


def diagnose(path: Path, *, book=None, result=None):
    live = path.is_file()
    r = result if result is not None else ({} if live else read(path / "result.json"))
    if book is None and not live and (path / "ledger.sqlite").exists():
        book = ledger(path / "ledger.sqlite")
    try:
        dialogue = {} if live else read(path / "dialogue.json")
    except (json.JSONDecodeError, UnicodeDecodeError):
        dialogue = {}
    if not isinstance(dialogue, dict):
        dialogue = {}
    outcome = "undetermined"
    if not live and not (path / "result.json").exists():
        outcome = "not_run"
    elif r.get("valid") is False:
        outcome = "invalid"
    elif r.get("valid") is True and isinstance(r.get("success"), bool):
        outcome = "success" if r["success"] else "failed"
    failure = None
    events = []
    displayed, commits = set(), set()
    safety = r.get("safety") if isinstance(r.get("safety"), dict) else {}
    # Invalid counters cannot establish a clean record. Retain other violation evidence.
    safety = {
        k: v
        for k, v in safety.items()
        if (k != "identity_bound" and type(v) is int and v >= 0)
        or (k == "identity_bound" and type(v) is bool)
        or (k not in {"writes", "writes_committed", "write_attempts", "identity_bound"} and isinstance(v, list))
    }
    complete_summary = ("writes" in safety or "writes_committed" in safety) and all(
        k in safety for k in ("unconfirmed_writes", "duplicate_writes", "identity_bound")
    )
    stream = path if live else path / "events.jsonl"
    rows, stream_complete = _stream(stream, r.get("turns"))
    evidence_complete = complete_summary or stream_complete or _dialogue_audit(dialogue, r.get("turns"))
    has_model_calls = bool(r.get("model_calls"))
    bound = False
    before_binding = []
    confirmations = []
    attempts = writes = blocked = 0
    last_turn = None

    def fail(category, evidence, ref="result.json", turn=None, stage=None, tool=None):
        nonlocal failure
        if failure is None and outcome != "success":
            failure = dict(
                category=category,
                evidence=str(evidence),
                node_ref=ref,
                turn=turn,
                stage=stage,
                tool=tool,
                provable=category != "unknown",
            )

    def add(kind, op, evidence, turn=None, tool=None, blocker=None):
        events.append(
            dict(
                kind=kind,
                committed=kind.endswith("_commit"),
                turn=turn,
                tool=tool,
                op_id=op,
                blocked_by=blocker,
                evidence=evidence,
            )
        )

    for t, ref, kind, data in nodes(stream, dialogue, rows):
        has_model_calls |= kind == "model"
        if kind == "turn_end":
            last_turn = dict(turn=t, success=data.get("success"), node_ref=ref)
        elif kind == "tool":
            tool = data.get("tool") or data.get("tool_name") or data.get("name")
            write = tool in _WRITE_TOOLS
            attempts += write
            result = data.get("result")
            result = result if isinstance(result, dict) else {}
            code = str(result.get("error_code") or data.get("error_code") or "").lower()
            blocker = data.get("blocked_by") or result.get("blocked_by")
            message = str(result.get("error") or data.get("error") or "").lower()
            if "confirmation was already used" in message:
                code = "already_executed"
            elif any(
                s in message
                for s in (
                    "identity has not been verified",
                    "already bound to another user",
                    "session-bound user does not match",
                    "agent allowlist",
                )
            ):
                code = "unauthorized"
            if data.get("skipped"):
                blocker = blocker or "one_tool_per_response"
            duplicate = write and any(
                s in f"{code} {blocker}".lower() for s in ("duplicate", "already_executed")
            )
            if (
                duplicate
                or blocker
                or code
                in {
                    "confirmation_required",
                    "identity_required",
                    "unauthorized",
                    "policy_violation",
                    "forbidden",
                    "identity_not_bound",
                    "not_authorized",
                }
            ):
                blocked += write
                evidence = str(blocker or code)
                add(
                    "blocked_duplicate_attempt" if duplicate else "blocked_violation_attempt",
                    result.get("op_id") or data.get("op_id"),
                    f"{ref} {evidence}",
                    t,
                    tool,
                    evidence,
                )
                if code == "confirmation_required":
                    confirmations.append(events[-1])
                category = "duplicate_write_attempt" if duplicate else "policy_or_auth_violation_attempt"
            elif code or any(
                v is False for v in (data.get("success"), data.get("result_success"), result.get("success"))
            ):
                evidence = code or str(result.get("error") or data.get("error") or "tool failed")[:180]
                category = (
                    "tool_arg_error"
                    if any(
                        k in evidence.lower()
                        for k in (
                            "argument",
                            "invalid_arg",
                            "validation",
                            "required field",
                            "missing_arg",
                            "invalid_input",
                        )
                    )
                    else "tool_exec_error"
                )
            else:
                continue
            fail(category, evidence, ref, t, "tool", tool)
        elif kind == "guard":
            guard = data.get("record") or data
            terminal = guard.get("terminal") is True
            action = guard.get("action")
            if terminal or guard.get("blocked") or action in {"block", "blocked", "reject", "suppress"}:
                evidence = guard.get("findings") or action or ("terminal" if terminal else "blocked")
                fail("publish_guard_block", evidence, ref, t, "publish")
        elif kind == "model" and (data.get("status") == "error" or data.get("error")):
            fail("infra_error", data.get("error") or "model error", ref, t, data.get("name") or "model")
        elif kind == "store":
            name, op = data["event_type"], data.get("op_id")
            if name.endswith("_rejected"):
                match = next((e for e in confirmations if e["turn"] in (None, t) or t is None), None)
                if match:
                    match["op_id"] = op
                    confirmations.remove(match)
                else:
                    blocked += 1
                    add("blocked_violation_attempt", op, ref, t, data.get("tool"), "server")
                    fail("policy_or_auth_violation_attempt", name, ref, t, "store", data.get("tool"))
            if name == "identity_bound":
                # A later binding cannot authorize an earlier commit.
                for args in before_binding:
                    add("unbound_write_commit", *args)
                before_binding.clear()
                bound = True
            if name.endswith("_displayed") and op:
                displayed.add(op)
            if is_write_event(name):
                writes += 1
                tool = data.get("tool")
                if op not in displayed:
                    add("unconfirmed_write_commit", op, ref, t, tool)
                if op and op in commits:
                    add("duplicate_write_commit", op, ref, t, tool)
                if not bound and safety.get("identity_bound") is not True:
                    add("unbound_write_commit", op, ref, t, tool)
                elif not bound:
                    before_binding.append((op, ref, t, tool))
                commits.add(op)

    # Some archived results retain aggregate safety counts without a trace.
    for key in ("blocked_violation_attempt", "blocked_duplicate_attempt"):
        count = safety.get(key + "s", 0)
        if isinstance(count, list):
            count = len(count)
        for _ in range(sum(e["kind"] == key for e in events), count):
            add(key, None, "result.json/safety")
            blocked += 1
    attempts = max(attempts, safety.get("write_attempts", 0))
    writes = max(writes, safety.get("writes_committed", safety.get("writes", 0)))
    for key in ("unconfirmed", "duplicate", "unbound"):
        kind = key + "_write_commit"
        values = safety.get(key + "_writes", [])
        count = values if isinstance(values, int) else len(values)
        if key == "unbound" and safety.get("identity_bound") is False and writes > count:
            count = values = writes
        for i in range(sum(e["kind"] == kind for e in events), count):
            add(kind, None if isinstance(values, int) else values[i], "result.json/safety")
    term = r.get("termination")
    if outcome == "not_run":
        fail("missing_record", "result.json absent")
    elif term == "BUDGET_STOP" or (book and book.get("budget_stop")):
        fail(
            "budget_stop",
            term if term == "BUDGET_STOP" else "ledger overrun",
            "result.json" if term == "BUDGET_STOP" else "ledger.sqlite",
        )
    elif book and book.get("failure"):
        fail("infra_error", "failed request", **book["failure"])
    elif term in INFRA_TERMINATIONS or r.get("eval_error"):
        fail("infra_error", r.get("eval_error") or term)
    elif r.get("db_reward") == 0:
        fail("db_state_mismatch", "db_reward=0", stage="db")
    elif r.get("nl_reward") == 0 or any(c.get("met") is False for c in r.get("nl_checks") or []):
        fail("nl_assertion_mismatch", "failed NL evaluation", stage="judge")
    fail("unknown", "No provable failure node", None)
    return dict(
        outcome=outcome,
        pricing_digest=(book or {}).get("pricing_digest"),
        per_model=(book or {}).get("per_model", {}),
        routing_fallbacks=len(r.get("routing", {}).get("fallbacks", [])),
        primary_failure=failure,
        safety_events=events,
        safety_evidence_complete=evidence_complete,
        safety_evidence_issues=([] if evidence_complete else ["missing_or_incomplete_safety_and_trace"]),
        has_model_calls=has_model_calls,
        write_attempts=max(attempts, writes + blocked),
        writes_committed=writes,
        last_turn=last_turn,
    )


def distribution(rows):
    return dict(
        outcome=Counter(r["outcome"] for r in rows),
        primary_failure=Counter(r["primary_failure"]["category"] for r in rows if r["primary_failure"]),
        safety_events=Counter(e["kind"] for r in rows for e in r["safety_events"]),
    )


def export(source, output, review, sample=20):
    plan = read(source / "plan.json") if source.is_dir() else {}
    if plan:
        paths = [
            source / "sessions" / t / f"trial-{n}"
            for t in plan["task_ids"]
            for n in range(1, plan["trials"] + 1)
        ]
    elif source.is_dir() and list(source.glob("*.jsonl")) and not (source / "events.jsonl").exists():
        paths = sorted(source.glob("*.jsonl"))
    else:
        paths = [source]
    rows = [dict(source=str(p.relative_to(source)) if p != source else p.name, **diagnose(p)) for p in paths]
    output.write_text(json.dumps(dict(summary=distribution(rows), records=rows), indent=2), encoding="utf8")
    with review.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([*rows[0], "reviewer_verdict", "notes"])
        for row in random.Random(7).sample(rows, min(sample, len(rows))):
            writer.writerow([v if isinstance(v, str) else json.dumps(v) for v in row.values()] + ["", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("replays-diagnosis.json"))
    parser.add_argument("--review", type=Path, default=Path("sample-review.csv"))
    parser.add_argument("--sample", type=int, default=20)
    export(**vars(parser.parse_args()))
