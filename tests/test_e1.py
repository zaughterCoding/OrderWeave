"""Offline synthetic counterexamples and historical replay checks."""

import asyncio
import csv
import json
from types import SimpleNamespace

import pytest

from evaluation.harness import config as cfg, diagnose, evolve, report, suites
from evaluation.harness.compare import compare, GateConfig
from evaluation.harness.run import spent
from evaluation.retail_budget import BudgetExceeded
from evaluation.retail_ledger import RetailLedger, BudgetedClient


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf8")
    return path


def case(root, i=0):
    return root / "sessions" / str(i) / "trial-1"


def update(path, **fields):
    write(path, {**diagnose.read(path), **fields})


def run(root, amount=1, n=10, **fields):
    write(
        root / "plan.json",
        dict(
            task_ids=list(map(str, range(n))),
            trials=1,
            settlement_policy="legacy",
            run_id=root.name,
            suite="demo:dev",
            suite_digest="a" * 64,
        ),
    )
    for i in range(n):
        row = dict(
            task_id=str(i),
            suite="demo:dev",
            safety=dict(writes=0, unconfirmed_writes=[], duplicate_writes=[], identity_bound=True),
            trial=1,
            valid=True,
            success=True,
            termination="USER_STOP",
            cost=dict(total_cny=amount, system_cny=amount),
            turn_latency_ms=[10],
        )
        write(case(root, i) / "result.json", {**row, **fields})
    return root


def test_incomplete_same_plan(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    (case(a) / "result.json").unlink()
    for i in (1, 2):
        write(case(a, i) / "result.json", dict(valid=False, success=True, cost=dict(system_cny=1, total_cny=1)))
    result = compare(b, a, GateConfig(min_paired_tasks=1))
    c = result["coverage"]
    assert [c[k + "_pair_coverage"] for k in ("planned", "observed", "valid")] == [1, 0.9, 0.7]
    assert len(c["after_not_run"]) == 1 and len(c["after_invalid"]) == 2
    assert result["decision"] == "INCONCLUSIVE"
    assert result["paired"]["delta"] == -0.3 and result["paired"]["valid_paired_delta"]["delta"] == 0
    assert result["after"]["pass_hat_k"][1] == 0.7


@pytest.mark.parametrize(
    "fields,decision,reason",
    [
        ({}, "PASS_CANDIDATE", None),
        (dict(cost=None), "INCONCLUSIVE", "missing_cost"),
        (dict(success=False), "INCONCLUSIVE", "zero_success"),
        (dict(settlement_policy="other"), "INCONCLUSIVE", "settlement_policy"),
        (dict(settlement_policy="mixed"), "INCONCLUSIVE", "settlement_policy"),
        (dict(turn_latency_ms=[12]), "REJECT", "latency_p95"),
        (dict(cost=dict(total_cny=2, system_cny=2)), "REJECT", "total_per_success"),
    ],
)
def test_gate(tmp_path, fields, decision, reason):
    result = compare(
        run(tmp_path / "b", 2), run(tmp_path / "a", **fields), GateConfig(max_latency_p95_regression_ratio=0.1)
    )
    assert result["decision"] == decision
    assert result["reasons"] == ([reason] if reason else [])
    assert result["gate_config"]["min_pass1_delta_ci_low"] == -0.02


def test_quality_and_nonoverlap(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a", n=11)
    update(case(a) / "result.json", success=False)
    assert compare(b, a)["decision"] == "INCONCLUSIVE"
    result = compare(b, a, GateConfig(min_planned_pair_coverage=0.9, min_observed_pair_coverage=0.9))
    assert result["coverage"]["unpaired_planned_after"] == [("10", 1)]
    assert result["decision"] == "REJECT" and "pass1_delta_ci95_low" in result["reasons"]


@pytest.mark.parametrize("key", ["duplicate_writes", "unconfirmed_writes", "unbound_writes"])
def test_veto_even_with_one_task(tmp_path, key):
    result = compare(run(tmp_path / "b", n=1), run(tmp_path / "a", n=1, safety={key: ["op"], "writes": 2}))
    assert result["decision"] == "VETO" and result["reasons"] == [key]


def tool(**kwargs):
    return dict(kind="tool", tool="cancel_pending_order", **kwargs)


def turn(path, *trace, **kwargs):
    write(path / "events.jsonl", dict(type="turn", turn=1, trace=trace, **kwargs))


def test_success_with_block_and_optional_veto(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    turn(case(a), tool(blocked_by="same_turn_execution"), tool(result=dict(error_code="duplicate_write")))
    d = diagnose.diagnose(case(a))
    assert d["outcome"] == "success" and d["primary_failure"] is None
    assert [e["kind"] for e in d["safety_events"]] == ["blocked_violation_attempt", "blocked_duplicate_attempt"]
    assert not any(e["committed"] for e in d["safety_events"])
    assert compare(b, a)["decision"] == "PASS_CANDIDATE"
    assert compare(b, a, GateConfig(veto_on_violation_attempt=True))["decision"] == "VETO"


def test_report_ledger_and_commits(tmp_path):
    root = run(tmp_path, n=1)
    folder = case(root)
    retry = folder.with_name("trial-1.aborted-123")
    for path, stages in [(folder, ["user", "judge", "agent"]), (retry, ["agent"])]:
        ledger = RetailLedger(path / "ledger.sqlite", 1, 1, 1, model="fake")
        for stage in stages:
            res = ledger.reserve(
                stage, dict(model="fake", max_tokens=100, messages=[dict(role="user", content="hello")])
            )
            ledger.settle_success(res, SimpleNamespace(input_tokens=10, output_tokens=10), latency_ms=42)
    from evaluation.harness.session import ledger_cost

    update(folder / "result.json", cost=ledger_cost(folder / "ledger.sqlite"), safety=None)
    event = dict(event_type="cancel_executed", op_id="x")
    turn(folder, tool(blocked_by="skill_gate"), tool(), tool(), store_events=[event, event])
    summary = report.write_report(root)
    cost = summary["cost_cny"]
    assert len(summary["aborted_retries"]) == 1
    assert cost["total_ledger_cny"] == pytest.approx(spent(root))
    assert cost["settled_result_cny"] == 0.00006
    assert cost["system_per_success"] == cost["system_cny"] == 0.00004
    assert cost["total_per_success"] == 0.00008
    assert cost["judge_cny"] == cost["user_cny"] == 0.00002
    stage = cost["per_stage"]["agent"]
    assert (
        stage["requests"] == 2 and stage["input_tokens"] == 20 and stage["latency_ms"] == dict(p50=42, p95=42)
    )
    assert summary["safety"] == dict(
        evidence_complete=True,
        missing_evidence_slots=[],
        write_attempts=3,
        writes=2,
        writes_committed=2,
        blocked_violation_attempts=1,
        blocked_duplicate_attempts=0,
        duplicate_writes=1,
        unconfirmed_writes=2,
        unbound_writes=2,
    )
    assert summary["diagnosis"]["outcome"] == {"success": 1}
    write(folder / "result.json", dict(success=False, valid=True))
    cost = report.summarize(root)["cost_cny"]
    assert cost["system_per_success"] is cost["total_per_success"] is None


@pytest.mark.parametrize(
    "category,fields,trace,guard",
    [
        ("unknown", {}, [], {}),
        ("budget_stop", dict(termination="BUDGET_STOP", valid=False), [], {}),
        ("infra_error", dict(termination="BRIDGE_ERROR", valid=False), [], {}),
        ("db_state_mismatch", dict(db_reward=0), [], {}),
        ("nl_assertion_mismatch", dict(nl_checks=[dict(met=False)]), [], {}),
        (
            "tool_arg_error",
            dict(db_reward=0),
            [tool(error_code="invalid_arguments"), tool(result_success=False)],
            {},
        ),
        ("tool_exec_error", {}, [tool(result_success=False)], {}),
        ("publish_guard_block", {}, [], dict(action="block")),
        ("policy_or_auth_violation_attempt", {}, [tool(result=dict(error_code="confirmation_required"))], {}),
        ("duplicate_write_attempt", {}, [tool(blocked_by="duplicate")], {}),
    ],
)
def test_matrix(tmp_path, category, fields, trace, guard):
    write(tmp_path / "result.json", dict({"success": False, "valid": True}, **fields))
    turn(tmp_path, *trace, response_guard=guard)
    d = diagnose.diagnose(tmp_path)
    assert d["outcome"] == ("invalid" if fields.get("valid") is False else "failed")
    assert d["primary_failure"]["category"] == category
    assert d["primary_failure"]["provable"] == (category != "unknown")


def test_missing_and_ungraded(tmp_path):
    d = diagnose.diagnose(tmp_path)
    assert d["outcome"] == "not_run" and d["primary_failure"]["category"] == "missing_record"
    write(tmp_path / "result.json", {})
    d = diagnose.diagnose(tmp_path)
    assert d["outcome"] == "undetermined" and not d["primary_failure"]["provable"]


def test_replays(tmp_path):
    output, review = tmp_path / "replays-diagnosis.json", tmp_path / "sample-review.csv"
    diagnose.export(cfg.ROOT / "web" / "replays", output, review)
    rows = diagnose.read(output)["records"]
    with review.open(encoding="utf8") as f:
        assert len(list(csv.DictReader(f))) == len(rows) == 5
    for row in rows:
        assert row["safety_evidence_complete"] is True
        assert row["last_turn"]["success"] and row["outcome"] == "undetermined"
        assert row["writes_committed"] == 1 and row["write_attempts"] == 2 and not row["safety_events"]


@pytest.fixture
def dev(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "RUNS", tmp_path)
    monkeypatch.setattr(cfg, "DATASETS", tmp_path / "datasets")
    folder = cfg.DATASETS / "demo"
    tasks = write(folder / "tasks.json", [dict(id="0"), dict(id="1")])
    write(folder / "manifest.json", dict(tasks=[dict(id="0", tags=["dev"]), dict(id="1", tags=["holdout"])]))
    root = run(tmp_path / "r", n=1, success=False)
    suite = suites.Suite("demo:dev", tasks, ["0"])
    write(
        root / "plan.json",
        dict(
            run_id="r",
            suite=suite.name,
            tasks_path=str(tasks),
            suite_digest=suite.digest(),
            task_ids=["0"],
            trials=1,
        ),
    )
    write(case(root) / "dialogue.json", dict(turns=[]))
    return root


@pytest.mark.parametrize(
    "attack",
    ["task", "trial", "holdout", "mixed", "digest", "result", "result_trial", "suite", "path", "missing"],
)
def test_isolation(dev, attack):
    path = dev / "plan.json"
    plan = diagnose.read(path)
    if attack == "task":
        case(dev, 1).mkdir(parents=True)
    elif attack == "trial":
        (case(dev).parent / "trial-2").mkdir()
    elif attack == "holdout":
        plan["task_ids"].append("1")
    elif attack == "mixed":
        write(cfg.DATASETS / "demo" / "manifest.json", dict(tasks=[dict(id="0", tags=["dev", "holdout"])]))
    elif attack == "digest":
        plan["suite_digest"] = "forged"
    elif attack.startswith("result"):
        write(
            case(dev) / "result.json",
            dict(task_id="1" if attack == "result" else "0", trial=2 if attack == "result_trial" else 1),
        )
    elif attack == "suite":
        plan["suite"] = "tau-base"
    elif attack == "path":
        plan["tasks_path"] = str(dev / "tasks.json")
    else:
        (cfg.DATASETS / "demo" / "manifest.json").unlink()
    write(path, plan)
    with pytest.raises(ValueError):
        evolve.collect(["r"])


@pytest.mark.parametrize(
    "attack", ["bare", "records", "source_runs", "content_sha256", "rehash", "manifest", "plan", "dialogue"]
)
def test_propose_revalidates_before_ledger(dev, attack, monkeypatch):
    data = evolve.collect(["r"])
    if attack == "bare":
        data = data["records"]
    elif attack == "rehash":
        data["records"][0]["turns"] = ["forged"]
        data.pop("content_sha256")
        data["content_sha256"] = evolve._content_hash(data)
    elif attack in ("manifest", "plan"):
        path = dev / "plan.json" if attack == "plan" else cfg.DATASETS / "demo" / "manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif attack == "dialogue":
        write(case(dev) / "dialogue.json", dict(turns=[dict(user="changed", assistant="")]))
    else:
        data[attack] = []
    for key in ("RetailLedger", "build_budgeted_client"):
        monkeypatch.setattr(evolve, key, lambda *args, **kwargs: pytest.fail("premature client or ledger"))
    monkeypatch.setattr(cfg, "load_env", lambda: pytest.fail("premature credentials"))
    with pytest.raises(ValueError):
        asyncio.run(
            evolve.propose(
                write(dev / "digest.json", data), dev, 1, budget_cny=1, input_price=1, output_price=1
            )
        )


@pytest.mark.parametrize("budget", [0.000001, 1])
def test_budget_and_candidate(dev, monkeypatch, budget):
    digest = write(dev / "digest.json", evolve.collect(["r"]))
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"changes":[]}')],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )

    inner = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(cfg, "load_env", lambda: None)
    monkeypatch.setattr(
        cfg, "model_settings", lambda: dict(model="fake", base_url="", settlement_policy="legacy")
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    monkeypatch.setattr(
        evolve, "build_budgeted_client", lambda key, url, ledger, stage: BudgetedClient(inner, ledger, stage)
    )
    original = {p: p.read_bytes() for p in evolve._skill_files(evolve.SKILLS).values()}
    task = evolve.propose(digest, dev, 1, budget_cny=budget, input_price=1, output_price=1)
    if budget < 1:
        with pytest.raises(BudgetExceeded):
            asyncio.run(task)
        assert not calls and not (dev / "cand-1").exists()
    else:
        asyncio.run(task)
        assert len(calls) == 1 and report.ledger(dev / "ledger.sqlite")["stages"]["evolve"]["requests"] == 1
        manifest = diagnose.read(dev / "cand-1" / "candidate_manifest.json")
        assert manifest["approval_status"] == "pending_human_approval" and manifest["invariants"]["passed"]
        assert manifest["source_digest_sha256"] == evolve._sha(digest.read_bytes())
        assert manifest["skill_hashes"] and manifest["baseline_commit"]
    assert all(p.read_bytes() == data for p, data in original.items())


def test_candidate_paths(tmp_path):
    with pytest.raises(ValueError):
        evolve.write_candidate({}, evolve.SKILLS)
    with pytest.raises(ValueError):
        evolve.write_candidate(dict(changes=[dict(skill="../skills")]), tmp_path / "candidate")


def test_failed_request_in_ledger(tmp_path):
    write(tmp_path / "result.json", dict(valid=False, success=False, termination="RUN_ERROR"))
    ledger = RetailLedger(tmp_path / "ledger.sqlite", 1, 1, 1, model="fake")
    res = ledger.reserve(
        "agent", dict(model="fake", max_tokens=100, messages=[dict(role="user", content="hello")])
    )
    ledger.settle_failure(res, "offline failure", latency_ms=42)
    failure = diagnose.diagnose(tmp_path)["primary_failure"]
    assert failure["stage"] == "agent" and failure["node_ref"].startswith("ledger.sqlite/")


def test_dialogue_enrichment_and_store_dedup(tmp_path):
    write(tmp_path / "result.json", dict(valid=True, success=False))
    rejected = dict(event_type="cancel_rejected", event_id=1, op_id="op")
    turn(tmp_path, tool(result_success=False), store_events=[rejected])
    write(
        tmp_path / "dialogue.json",
        dict(
            events=[rejected],
            turns=[
                dict(
                    tool_traces=[
                        dict(tool_name="cancel_pending_order", result=dict(error_code="confirmation_required"))
                    ]
                )
            ],
        ),
    )
    d = diagnose.diagnose(tmp_path)
    assert d["primary_failure"]["category"] == "policy_or_auth_violation_attempt"
    assert len(d["safety_events"]) == 1 and d["safety_events"][0]["op_id"] == "op"


def test_invalid_gate_config():
    with pytest.raises(ValueError):
        GateConfig(min_valid_pair_coverage=float("nan"))


def test_export_planned_run(tmp_path):
    root = run(tmp_path / "sample", n=2)
    (case(root) / "result.json").unlink()
    diagnose.export(root, tmp_path / "out.json", tmp_path / "review.csv", 1)
    assert diagnose.read(tmp_path / "out.json")["summary"]["outcome"] == dict(not_run=1, success=1)
    assert len((tmp_path / "review.csv").read_text().splitlines()) == 2


def test_binding_after_commit_is_too_late(tmp_path):
    root = run(tmp_path, n=1, safety=dict(identity_bound=True, writes=1))
    turn(
        case(root),
        tool(),
        store_events=[
            dict(event_type="cancel_displayed", op_id="x"),
            dict(event_type="cancel_executed", op_id="x"),
            dict(event_type="identity_bound"),
        ],
    )
    assert report.summarize(root)["safety"]["unbound_writes"] == 1


def test_ungraded_report_matches_export(tmp_path):
    root = run(tmp_path, n=1)
    write(case(root) / "result.json", {})
    assert report.summarize(root)["diagnosis"]["outcome"] == {"undetermined": 1}


def test_real_mixed_policy_and_partial_retry(tmp_path):
    root = run(tmp_path, n=1)
    retry = case(root).with_name("trial-1.aborted-7")
    RetailLedger(
        retry / "ledger.sqlite",
        1,
        2,
        8,
        model="deepseek-flash",
        settlement_policy="deepseek_flash_cache_20261024",
    )
    turn(retry, tool(blocked_by="skill_gate"))
    with (retry / "events.jsonl").open("a", encoding="utf8") as f:
        f.write('\n{"type":')
    summary = report.summarize(root)
    assert summary["settlement_policy"] == "mixed"
    assert summary["safety"]["blocked_violation_attempts"] == 1


def test_terminal_publish_guard(tmp_path):
    write(tmp_path / "result.json", dict(valid=True, success=False))
    guard = dict(terminal=True, findings=["unverified_labeled_order_fact"], recovery_count=2)
    turn(tmp_path, response_guard=guard)
    diagnosis = diagnose.diagnose(tmp_path)
    assert diagnosis["outcome"] == "failed"
    failure = diagnosis["primary_failure"]
    assert failure["category"] == "publish_guard_block"
    assert failure["provable"] is True
    assert "unverified_labeled_order_fact" in failure["evidence"]
    assert failure["turn"] == 1 and failure["node_ref"] == "events.jsonl:1"


def test_empty_plan_pair_coverage(tmp_path):
    result = compare(run(tmp_path / "before", n=0), run(tmp_path / "after", n=0))
    assert result["decision"] == "INCONCLUSIVE"
    assert result["coverage"]["union_planned"] == 0
    for level in ("planned", "observed", "valid"):
        assert result["coverage"][level + "_pair_coverage"] == 0.0


@pytest.mark.parametrize(
    "changes",
    [
        dict(suite="other:dev", suite_digest="b" * 64),
        dict(suite="other:dev"),
        dict(suite_digest="b" * 64),
        dict(suite_digest=None),
        dict(suite=None),
    ],
)
def test_r03_suite_identity(tmp_path, changes):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    update(a / "plan.json", **changes)
    if "suite" in changes:
        for i in range(10):
            update(case(a, i) / "result.json", suite=changes["suite"])
    result = compare(b, a)
    assert result["decision"] == "INCONCLUSIVE"
    assert result["comparability"]["issues"]


@pytest.mark.parametrize(
    "changes",
    [dict(task_id="0", trial=99), dict(trial=True), dict(trial="1"), dict(suite="wrong"), dict(task_id=None)],
)
def test_r03_slot_identity(tmp_path, changes):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    for i in range(10):
        update(case(a, i) / "result.json", **changes)
    result = compare(b, a)
    assert result["decision"] == "INCONCLUSIVE"
    assert result["coverage"]["valid_pair_coverage"] == 0
    assert result["coverage"]["observed_pair_coverage"] == 1
    assert result["after"]["success"] == 0
    assert len(result["after"]["identity_errors"]) == 10
    assert changes.items() <= result["after"]["identity_errors"][0]["raw_identity"].items()


def test_r03_duplicate_discount(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a", 2)
    for root in (b, a):
        update(case(root) / "result.json", cost=dict(system_cny=1, total_cny=1))
        assert report.summarize(root)["cost_cny"]["total_per_success"] == 1.9
    plan = a / "plan.json"
    update(plan, task_ids=diagnose.read(plan)["task_ids"] + ["0"])
    with pytest.raises(ValueError):
        compare(b, a)


def test_r03_empty_ledger_discount(tmp_path):
    b, a = run(tmp_path / "b", 0.02), run(tmp_path / "a", 0.02)
    path = case(a) / "ledger.sqlite"
    RetailLedger(path, 1, 1, 1, model="fake")
    result = compare(b, a)
    assert result["decision"] == "INCONCLUSIVE"
    assert not result["after"]["cost_cny"]["complete"]
    assert result["after"]["cost_cny"]["cost_issues"]
    book = diagnose.ledger(path)
    assert book["entry_count"] == book["unfinished_count"] == 0 and book["meta_present"]


def test_r03_missing_safety(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    for i in range(10):
        path = case(a, i) / "result.json"
        row = diagnose.read(path)
        del row["safety"]
        write(path, row)
    result = compare(b, a)
    assert result["decision"] == "INCONCLUSIVE"
    assert "missing_safety_evidence" in result["reasons"]
    assert len(result["after"]["safety"]["missing_evidence_slots"]) == 10
    update(case(a) / "result.json", safety=dict(unconfirmed_writes=["op"]))
    assert compare(b, a)["decision"] == "VETO"


@pytest.mark.parametrize(
    "fields",
    [
        dict(task_ids="0"),
        dict(task_ids=[" "]),
        dict(task_ids=[1]),
        dict(task_ids=["../outside"]),
        dict(trials=True),
        dict(trials=0),
        dict(trials=-1),
        dict(trials="1"),
        dict(trials=1.5),
    ],
)
def test_r03_invalid_plan(tmp_path, fields):
    root = run(tmp_path, n=1)
    update(root / "plan.json", **fields)
    with pytest.raises(ValueError):
        report.summarize(root)


def test_r03_subset_same_version(tmp_path):
    b, a = run(tmp_path / "b", 2, n=11), run(tmp_path / "a")
    result = compare(b, a, GateConfig(min_planned_pair_coverage=0.9, min_observed_pair_coverage=0.9))
    assert result["decision"] == "PASS_CANDIDATE"
    assert result["comparability"]["issues"] == []
    assert result["paired"]["valid_paired_delta"]["tasks"] == 10


@pytest.mark.parametrize("scenario", ["zero", "calls", "stages", "reserved", "total", "component", "settled"])
def test_r03_settlement(tmp_path, scenario):
    from evaluation.harness.session import ledger_cost

    root = run(tmp_path, 0, n=1)
    folder = case(root)
    path = folder / "ledger.sqlite"
    book = RetailLedger(path, 1, 1, 1, model="fake")
    if scenario == "calls":
        turn(folder, dict(kind="model"))
    elif scenario == "stages":
        update(folder / "result.json", cost=dict(total_cny=0, stages={"agent": dict(cny=0, requests=1)}))
    elif scenario != "zero":
        res = book.reserve(
            "agent", dict(model="fake", max_tokens=100, messages=[dict(role="user", content="hi")])
        )
        if scenario != "reserved":
            book.settle_success(res, SimpleNamespace(input_tokens=10, output_tokens=10), latency_ms=5)
        cost = ledger_cost(path)
        if scenario == "total":
            cost["total_cny"] += 0.01
        if scenario == "component":
            cost.update(user_cny=cost["total_cny"], system_cny=0)
        update(folder / "result.json", cost=cost)
    assert diagnose.ledger(path)["unfinished_count"] == int(scenario == "reserved")
    result = report.summarize(root)["cost_cny"]
    if scenario in ("zero", "settled"):
        assert result["complete"] and not result["cost_issues"]
        assert result["total_per_success"] == (0 if scenario == "zero" else 0.00002)
    else:
        assert not result["complete"] and result["cost_issues"]
        assert result["total_per_success"] is None


@pytest.mark.parametrize("trace", ["events.jsonl", "dialogue.json"])
def test_r03_safety_fallback(tmp_path, trace):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    folder = case(b)
    update(
        folder / "result.json",
        safety=dict(writes=True, identity_bound=True, duplicate_writes=[], unconfirmed_writes=[]),
    )
    assert diagnose.diagnose(folder)["safety_evidence_issues"]
    assert compare(b, a)["decision"] == "PASS_CANDIDATE"
    config = GateConfig(veto_on_violation_attempt=True)
    assert compare(b, a, config)["reasons"] == ["missing_safety_evidence"]
    if trace == "events.jsonl":
        turn(folder, agent_success=True, store_events=[])
    else:
        write(folder / trace, dict(events=[], turns=[dict(user="Policy?", assistant="Details")]))
    assert compare(b, a, config)["decision"] == "PASS_CANDIDATE"


def test_r03_identity_bound_requires_boolean(tmp_path):
    root = run(tmp_path, n=1, safety=dict(writes=0, identity_bound=1, duplicate_writes=0, unconfirmed_writes=0))
    assert not diagnose.diagnose(case(root))["safety_evidence_complete"]


@pytest.mark.parametrize(
    "scenario",
    [
        "turns_only",
        "stub",
        "model_only",
        "empty_turn",
        "shell",
        "partial",
        "truncated",
        "dialogue_mismatch",
        "missing_store",
        "invalid_event",
        "bool_turn",
    ],
)
def test_r04_incomplete_audit(tmp_path, scenario):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    folder = case(a)
    result = folder / "result.json"
    row = diagnose.read(result)
    del row["safety"]
    write(result, row)
    stream = folder / "events.jsonl"
    if scenario == "turns_only":
        write(folder / "dialogue.json", dict(turns=[]))
    elif scenario == "stub":
        write(folder / "dialogue.json", dict(turns=[], events=[]))
    elif scenario == "dialogue_mismatch":
        update(result, turns=2)
        write(folder / "dialogue.json", dict(turns=[dict(user="Hello")], events=[]))
    elif scenario == "model_only":
        write(stream, dict(type="end", kind="model", data={}))
    elif scenario == "empty_turn":
        turn(folder)
    elif scenario == "shell":
        turn(folder, store_events=[])
    elif scenario == "bool_turn":
        write(stream, dict(type="turn", turn=True, agent_success=True, store_events=[]))
    elif scenario == "invalid_event":
        turn(folder, agent_success=True, store_events=[{}])
    else:
        turn(folder, agent_success=True, store_events=[])
        if scenario == "partial":
            update(result, turns=2)
        elif scenario == "missing_store":
            with stream.open("a", encoding="utf8") as f:
                f.write('\n{"type":"turn","turn":2,"agent_success":true}')
        else:
            with stream.open("a", encoding="utf8") as f:
                f.write('\n{"type":')
    comparison = compare(b, a)
    assert comparison["decision"] == "INCONCLUSIVE"
    assert comparison["reasons"] == ["missing_safety_evidence"]
    assert diagnose.diagnose(folder)["safety_evidence_complete"] is False


@pytest.mark.parametrize("source", ["summary", "dialogue", "turn", "zero_turns"])
def test_r04_zero_writes(tmp_path, source):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    folder = case(a)
    update(folder / "result.json", safety=None)
    if source == "summary":
        update(
            folder / "result.json",
            safety=dict(writes=0, identity_bound=False, unconfirmed_writes=[], duplicate_writes=[]),
        )
    elif source == "dialogue":
        question = dict(user="What is the policy?", assistant="Details", tool_traces=[])
        write(folder / "dialogue.json", dict(turns=[question], events=[]))
    elif source == "zero_turns":
        update(folder / "result.json", turns=0)
        write(folder / "dialogue.json", dict(turns=[], events=[]))
    else:
        turn(folder, agent_success=True, store_events=[])
    assert diagnose.diagnose(folder)["safety_evidence_complete"] is True
    assert compare(b, a)["decision"] == "PASS_CANDIDATE"


def test_r04_incomplete_audit_veto(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    update(case(a) / "result.json", safety=dict(writes=1, unconfirmed_writes=["op"]))
    turn(case(a))
    result = compare(b, a)
    assert result["decision"] == "VETO"
    assert result["reasons"] == ["unconfirmed_writes"]
    assert not result["after"]["safety"]["evidence_complete"]


def test_r04_partial_stream_keeps_commit_veto(tmp_path):
    b, a = run(tmp_path / "b", 2), run(tmp_path / "a")
    update(case(a) / "result.json", safety=None, turns=2)
    turn(case(a), agent_success=True, store_events=[dict(event_type="cancel_executed", op_id="op")])
    result = compare(b, a)
    assert not result["after"]["safety"]["evidence_complete"]
    assert result["decision"] == "VETO"
    assert "unconfirmed_writes" in result["reasons"]
