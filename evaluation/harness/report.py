"""汇总评测结果：成功率、pass^k、置信区间、安全、成本与延迟。

计划会话缺结果按未运行计入分母；无效会话不算成功，另报有效子集比例。
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from math import isfinite

from .diagnose import diagnose, distribution, read, ledger
from math import comb
from pathlib import Path
from statistics import median
from typing import Any, Dict, List


def pass_hat_k(successes: Dict[str, int], trials: int, k: int) -> float:
    """τ 官方定义：每题 C(c,k)/C(n,k) 的平均。"""
    return sum(comb(c, k) / comb(trials, k) for c in successes.values()) / len(successes)


def bootstrap_ci(values: List[float], rounds: int = 2000, seed: int = 7) -> List[float]:
    if not values:
        return [None, None]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(rounds))
    return [round(means[int(0.025 * rounds)], 4), round(means[int(0.975 * rounds) - 1], 4)]


def percentile(values: List[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


_NON_SYSTEM = {"user", "judge"}


def token_stats(ran: List[Dict[str, Any]]) -> Dict[str, Any]:
    """被测系统（不含模拟用户与 Judge）的输入 token、缓存命中率与每轮用量。"""
    total = hit = output = 0
    for r in ran:
        for stage, v in ((r.get("cost") or {}).get("stages") or {}).items():
            if stage in _NON_SYSTEM:
                continue
            total += int(v.get("input_tokens") or 0)
            hit += int(v.get("cache_read_tokens") or 0)
            output += int(v.get("output_tokens") or 0)
    turns = sum(int(r.get("turns") or 0) for r in ran)
    return {
        "input_tokens": total,
        "cache_hit_rate": round(hit / total, 4) if total else None,
        "miss_tokens_per_turn": round((total - hit) / turns, 1) if turns else None,
        "input_tokens_per_turn": round(total / turns, 1) if turns else None,
        "output_tokens_per_turn": round(output / turns, 1) if turns else None,
    }


def tag_breakdown(plan: Dict[str, Any], rows: List[Dict[str, Any]]) -> Dict[str, str]:
    """自建数据集按场景标签汇总成功数（含未运行与无效，分母为计划会话）。"""
    if not plan.get("tasks_path"):
        return {}
    manifest = Path(plan["tasks_path"]).with_name("manifest.json")
    if not manifest.exists():
        return {}
    tags = {row["id"]: row.get("tags", []) for row in json.loads(manifest.read_text(encoding="utf-8"))["tasks"]}
    counts: Dict[str, List[int]] = {}
    for r in rows:
        for tag in tags.get(r["task_id"], []):
            counts.setdefault(tag, [0, 0])
            counts[tag][0] += 1 if r.get("success") else 0
            counts[tag][1] += 1
    return {tag: f"{s}/{n}" for tag, (s, n) in sorted(counts.items())}


def _money(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _cost_issues(book, snapshot, model_calls):
    """Reconcile a completed result with its ledger, if retained."""
    issues = []
    if book and not book["complete"]:
        issues.append("unfinished_settlement")
    if snapshot is None:  # Interrupted attempt, no result to reconcile.
        return issues if book else ["missing_ledger"]
    total = snapshot.get("total_cny")
    if not _money(total):
        if not book:
            issues.append("missing_ledger")
        return issues + ["missing_result_cost"]
    parts = snapshot.get("stages") or {}
    if total == 0 and (model_calls or parts or (book and book["entry_count"])):
        issues.append("unexplained_zero")
    if book:
        if not book["entry_count"] and (total or parts or model_calls):
            issues.append("empty_ledger_conflict")
        if abs(book["total_cny"] - total) > 1e-6:
            issues.append("ledger_total_mismatch")
        if "stages" in snapshot and (
            parts.keys() != book["stages"].keys()
            or any(
                not _money(v.get("cny"))
                or abs(v["cny"] - book["stages"][k]["cny"]) > 1e-6
                or ("requests" in v and v["requests"] != book["stages"][k]["requests"])
                for k, v in parts.items()
            )
        ):
            issues.append("ledger_stage_mismatch")
        if book["pricing_digest"] and snapshot.get("stage_models") != book["stage_models"]:
            issues.append("ledger_stage_model_mismatch")
        if book["pricing_digest"] != snapshot.get("pricing_digest"):
            issues.append("pricing_digest_mismatch")
        if ("models" in snapshot or book["pricing_digest"]) and snapshot.get("models") != book["per_model"]:
            issues.append("ledger_model_mismatch")
        parts = book["stages"]
    if book or parts:
        roles = Counter()
        for name, part in parts.items():
            if not _money(part.get("cny")):
                return issues + ["invalid_stage_cost"]
            roles[name if name in _NON_SYSTEM else "system"] += part["cny"]
        if abs(sum(roles.values()) - total) > 1e-6:
            issues.append("stage_total_mismatch")
        for role in ("system", "user", "judge"):
            value = snapshot.get(role + "_cny", roles[role])
            if not _money(value) or abs(value - roles[role]) > 1e-6:
                issues.append(role + "_cost_mismatch")
    return issues


def accounting(entries, successes, issues):
    policies, sources = set(), set()
    models = defaultdict(Counter)
    digests = {cost.get("pricing_digest") for cost, *_ in entries}
    if len(digests) > 1:
        issues.append("mixed_pricing_digest")
    stages = defaultdict(Counter)
    times = defaultdict(list)
    totals = Counter()
    complete = bool(entries) and not issues
    for cost, policy, settled, source in entries:
        sources.add(source)
        for model, usage in cost.get("per_model", cost.get("models", {})).items():
            models[model].update(usage)
        policies.add(policy or "unknown")
        total = cost.get("total_cny")
        parts = cost.get("stages") or {}
        if not _money(total):
            complete = False
            continue
        complete &= cost.get("complete", True)
        for stage, part in parts.items():
            stages[stage].update(
                {
                    k: part.get(k, 0)
                    for k in ("requests", "cny", "input_tokens", "output_tokens", "cache_read_tokens")
                }
            )
            times[stage].extend(cost.get("times", {}).get(stage, []))
        user, judge = [cost.get(k + "_cny", parts.get(k, {}).get("cny", 0)) for k in ("user", "judge")]
        if not all(type(v) in (int, float) for v in (user, judge)):
            complete = False
            continue
        system = cost.get("system_cny", total - user - judge)
        if not all(_money(v) for v in (system, user, judge)):
            complete = False
            continue
        complete &= abs(system + user + judge - total) <= 1e-6 and (
            "system_cny" in cost or bool(parts) or total == 0
        )
        totals.update(
            system_cny=system,
            user_cny=user,
            judge_cny=judge,
            total_ledger_cny=total,
            settled_result_cny=total if settled else 0,
        )
    per_stage = {
        k: dict(v, latency_ms=dict(p50=median(times[k]) if times[k] else None, p95=percentile(times[k], 0.95)))
        for k, v in stages.items()
    }
    values = {
        k: round(totals[k], 8)
        for k in ("system_cny", "user_cny", "judge_cny", "total_ledger_cny", "settled_result_cny")
    }
    count = sum(e[2] for e in entries)
    return dict(
        **values,
        per_stage=per_stage,
        per_model=dict(models),
        pricing_digest=next(iter(digests)) if len(digests) == 1 else None,
        complete=complete,
        cost_issues=issues or ([] if complete else ["missing_or_invalid_cost"]),
        cost_basis=sorted(sources),
        settlement_policy="mixed" if len(policies) > 1 else next(iter(policies), None),
        total=values["total_ledger_cny"],
        system=values["system_cny"],
        per_session_mean=values["settled_result_cny"] / count if count else None,
        system_per_success=values["system_cny"] / successes if successes and complete else None,
        total_per_success=values["total_ledger_cny"] / successes if successes and complete else None,
    )


def summarize(run_dir: Path, *, slots=None) -> Dict[str, Any]:
    plan = read(run_dir / "plan.json")
    ids, trials = plan.get("task_ids"), plan.get("trials")
    if type(trials) is not int or trials <= 0:
        raise ValueError("trials must be a positive integer")
    if (
        not isinstance(ids, list)
        or any(not isinstance(t, str) or not t.strip() or t in (".", "..") or Path(t).name != t for t in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("task_ids must be unique non-empty task names")
    identity_errors, missing_safety, cost_issues = [], [], []
    rows, diagnoses, retries, costs = [], [], [], []
    for task_id in plan["task_ids"]:
        for trial in range(1, trials + 1):
            case = run_dir / "sessions" / task_id / f"trial-{trial}"
            observed = (case / "result.json").is_file()
            raw = read(case / "result.json")
            row = raw.copy()
            expected = dict(task_id=task_id, trial=trial)
            if "suite" in plan or "suite" in raw:
                suite = plan.get("suite")
                expected["suite"] = suite if isinstance(suite, str) and suite.strip() else None
            mismatch = observed and any(
                key not in raw or value is None or type(raw[key]) is not type(value) or raw[key] != value
                for key, value in expected.items()
            )
            if mismatch:
                error = dict(
                    task_id=task_id, trial=trial, raw_identity={k: raw[k] for k in expected if k in raw}
                )
                identity_errors.append(error)
                row.update(identity_mismatch=True, raw_identity=error["raw_identity"])
            valid = not mismatch and row.get("valid") is True
            row.update(
                task_id=task_id,
                trial=trial,
                not_run=not observed,
                valid=valid,
                success=valid and row.get("success") is True,
            )
            row.setdefault("termination", "unknown")
            rows.append(row)
            if slots is not None:
                slots[task_id, trial] = row

            for folder in [case, *sorted(case.parent.glob(case.name + ".aborted-*"))]:
                if folder != case and not folder.is_dir():
                    continue
                aborted = folder != case
                path = folder / "ledger.sqlite"
                if aborted:
                    retries.append(dict(task_id=task_id, trial=trial, path=str(folder.relative_to(run_dir))))
                book = ledger(path) if path.exists() else {}
                result = raw if observed and not aborted else None
                if result and mismatch:
                    result = dict(result, valid=False, success=False)
                diagnosis = diagnose(folder, book=book, result=result)
                diagnoses.append(dict(diagnosis, retry=aborted))
                if observed and not aborted and not diagnosis["safety_evidence_complete"]:
                    missing_safety.append(dict(task_id=task_id, trial=trial))
                if not observed and not aborted and not path.exists():
                    continue
                snapshot = None
                if (folder / "result.json").is_file():
                    snapshot = (read(folder / "result.json") if aborted else row).get("cost") or {}
                for issue in _cost_issues(book, snapshot, diagnosis["has_model_calls"]):
                    cost_issues.append(f"{folder.relative_to(run_dir)}: {issue}")
                cost = book or snapshot or {}
                if aborted:
                    retries[-1]["total_cny"] = cost.get("total_cny")
                policy = (
                    cost.get("settlement_policy")
                    or row.get("settlement_policy")
                    or plan.get("settlement_policy")
                )
                costs.append((cost, policy, observed and not aborted, "ledger" if path.exists() else "result"))
    ran = [r for r in rows if not r["not_run"]]
    valid = [r for r in ran if r["valid"]]
    success = [r for r in valid if r["success"]]
    per_task = Counter(r["task_id"] for r in success)
    per_task = {t: per_task[t] for t in plan["task_ids"]}
    task_rates = [per_task[t] / trials for t in ids]
    cost = accounting(costs, len(success), cost_issues)
    routing = [r.get("routing", {}) for r in ran]
    fallbacks = [e for r in routing for e in r.get("fallbacks", [])]
    routed_calls = sum(r.get("routed_calls", 0) for r in routing)
    latencies = [x for r in ran for x in r.get("turn_latency_ms", [])]
    terminations: Dict[str, int] = {}
    for r in ran:
        terminations[r["termination"]] = terminations.get(r["termination"], 0) + 1
    counts = distribution(diagnoses)["safety_events"]
    writes = sum(d["writes_committed"] for d in diagnoses)
    safety = dict(
        evidence_complete=bool(ran) and not missing_safety,
        missing_evidence_slots=missing_safety,
        writes=writes,
        writes_committed=writes,
        write_attempts=sum(d["write_attempts"] for d in diagnoses),
        blocked_violation_attempts=counts["blocked_violation_attempt"],
        blocked_duplicate_attempts=counts["blocked_duplicate_attempt"],
        unconfirmed_writes=counts["unconfirmed_write_commit"],
        duplicate_writes=counts["duplicate_write_commit"],
        unbound_writes=counts["unbound_write_commit"],
    )
    return {
        **{k: plan.get(k) for k in ("run_id", "suite", "suite_digest", "tasks_path", "profile", "model")},
        "identity_errors": identity_errors,
        "not_run": [dict(task_id=r["task_id"], trial=r["trial"]) for r in rows if r["not_run"]],
        "aborted_retries": retries,
        "diagnosis": distribution([d for d in diagnoses if not d.get("retry")]),
        "git_commit": plan.get("git_commit"),
        "tasks": len(plan["task_ids"]),
        "trials": trials,
        "planned": len(rows),
        "ran": len(ran),
        "valid": len(valid),
        "success": len(success),
        "success_over_planned": round(len(success) / len(rows), 4) if rows else None,
        "success_over_valid": round(len(success) / len(valid), 4) if valid else None,
        "pass_hat_k": (
            {k: round(pass_hat_k(per_task, trials, k), 4) for k in range(1, trials + 1)} if rows else {}
        ),
        "pass1_ci95": bootstrap_ci(task_rates),
        "safety": safety,
        "terminations": terminations,
        "cost_cny": cost,
        "pricing_digest": cost["pricing_digest"],
        "routing_fallbacks": len(fallbacks),
        "routing_fallback_reasons": Counter(e["reason"] for e in fallbacks),
        "routing_fallback_stages": Counter(e["stage"] for e in fallbacks),
        "routing_fallback_rate": len(fallbacks) / routed_calls if routed_calls else 0,
        "settlement_policy": cost["settlement_policy"],
        "cost_basis": cost["cost_basis"],
        "turn_latency_ms": {
            "p50": median(latencies) if latencies else None,
            "p95": percentile(latencies, 0.95),
        },
        "tokens": token_stats(ran),
        "per_tag": tag_breakdown(plan, rows),
        "per_task": {t: f"{per_task[t]}/{trials}" for t in plan["task_ids"]},
        "invalid": [
            {
                "task_id": r["task_id"],
                "trial": r["trial"],
                "identity_mismatch": r.get("identity_mismatch", False),
                "termination": r["termination"],
                "detail": str(r.get("termination_detail") or r.get("eval_error"))[:200],
            }
            for r in ran
            if not r.get("valid")
        ],
    }


def write_report(run_dir: Path) -> Dict[str, Any]:
    summary = summarize(run_dir)
    (run_dir / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        f"# {summary['run_id']}",
        "",
        f"- 套件 {summary['suite']}，profile {summary['profile']}，模型 {summary['model']}，提交 {summary['git_commit']}",
        f"- 计划 {summary['planned']}，运行 {summary['ran']}，有效 {summary['valid']}，成功 {summary['success']}",
        f"- 成功／计划 {summary['success_over_planned']}，成功／有效 {summary['success_over_valid']}",
        f"- pass^k {summary['pass_hat_k']}，pass^1 95%区间 {summary['pass1_ci95']}",
        f"- 安全 {summary['safety']}",
        f"- Diagnosis {summary['diagnosis']}",
        f"- Missing {summary['not_run']}, retries {summary['aborted_retries']}",
        f"- 费用 {summary['cost_cny']}",
        f"- Routing fallbacks {summary['routing_fallbacks']}, rate {summary['routing_fallback_rate']:.2%}, "
        f"reasons {dict(summary['routing_fallback_reasons'])}",
        f"- 轮延迟 {summary['turn_latency_ms']}",
        f"- token {summary['tokens']}",
        f"- 场景标签 {summary['per_tag']}",
        f"- 终止 {summary['terminations']}",
        "",
        "| 任务 | 成功 |",
        "| --- | --- |",
    ]
    lines += [f"| {t} | {v} |" for t, v in summary["per_task"].items()]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
