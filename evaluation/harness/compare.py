"""两次运行的配对比较：同任务同试验号逐一配对，按任务 bootstrap 差值区间。

用法：
  uv run python -m evaluation.harness.compare --before s1-before-tau --after s1-after-tau
未运行或无效会话按失败计入（与报告的“成功／计划”口径一致）；只比较两边共有的任务与试验号，
因此减半套件可直接与上一阶段的完整运行配对（paired 中 before_rate／after_rate 为共有部分的成功率）。
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from math import comb, isfinite
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.harness import config as cfg
from evaluation.harness.report import bootstrap_ci, summarize


@dataclass(frozen=True)
class GateConfig:
    min_paired_tasks: int = 10
    min_planned_pair_coverage: float = 1.0
    min_observed_pair_coverage: float = 0.95
    min_valid_pair_coverage: float = 0.90
    min_pass1_delta_ci_low: float = -0.02
    require_cost_reduction: bool = True
    min_cost_reduction_ratio: float = 0.0
    max_latency_p95_regression_ratio: Optional[float] = None
    veto_on_violation_attempt: bool = False

    def __post_init__(self):
        if type(self.min_paired_tasks) is not int or self.min_paired_tasks < 1:
            raise ValueError("positive min_paired_tasks required")
        for key, value in asdict(self).items():
            if key in {"require_cost_reduction", "veto_on_violation_attempt"}:
                if type(value) is not bool:
                    raise ValueError(key)
                continue
            if key == "max_latency_p95_regression_ratio" and value is None:
                continue
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(key)
            if (key.endswith("coverage") or key == "min_cost_reduction_ratio") and not 0 <= value <= 1:
                raise ValueError(key)


def paired_delta(
    before: Dict[str, Dict[int, bool]], after: Dict[str, Dict[int, bool]], rounds: int = 4000, seed: int = 11
) -> Dict[str, Any]:
    tasks = sorted(set(before) & set(after), key=lambda t: (len(t), t))
    diffs: List[float] = []
    for t in tasks:
        trials = sorted(set(before[t]) & set(after[t]))
        if trials:
            diffs.append(sum(after[t][n] - before[t][n] for n in trials) / len(trials))
    if not diffs:
        return {"tasks": 0}
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(rounds))
    flips = {
        "fixed": sum(1 for t in tasks for n in before[t] if n in after[t] and after[t][n] and not before[t][n]),
        "broken": sum(
            1 for t in tasks for n in before[t] if n in after[t] and before[t][n] and not after[t][n]
        ),
    }
    rate = lambda side: round(
        sum(side[t][n] for t in tasks for n in side[t] if n in before[t] and n in after[t])  # noqa: E731
        / max(1, sum(1 for t in tasks for n in before[t] if n in after[t])),
        4,
    )
    return {
        "tasks": len(diffs),
        "before_rate": rate(before),
        "after_rate": rate(after),
        "delta": round(sum(diffs) / len(diffs), 4),
        "ci95": [means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]],
        **flips,
    }


def comparability_issues(before, after):
    issues = []
    for key in ("suite", "suite_digest"):
        if any(not isinstance(side[key], str) or not side[key].strip() for side in (before, after)):
            issues.append("missing_" + key)
        elif before[key] != after[key]:
            issues.append(key + "_mismatch")
    if before["pricing_digest"] != after["pricing_digest"]:
        issues.append("pricing_digest_mismatch")
    elif not before["pricing_digest"] and any(
        side["profile"] == "plan-multi-routed" or len(side["cost_cny"]["per_model"]) > 1
        for side in (before, after)
    ):
        issues.append("missing_pricing_digest")
    if before["identity_errors"] or after["identity_errors"]:
        issues.append("identity_mismatch")
    return issues


def decide(b, a, coverage, paired, config):
    reasons = [key for key in ("unconfirmed_writes", "duplicate_writes", "unbound_writes") if a["safety"][key]]
    if config.veto_on_violation_attempt:
        for key in ("blocked_violation_attempts", "blocked_duplicate_attempts"):
            if a["safety"][key] > b["safety"][key]:
                reasons.append(key)
    if reasons:
        return "VETO", reasons
    reasons.extend(comparability_issues(b, a))
    if not a["safety"]["evidence_complete"] or (
        config.veto_on_violation_attempt and not b["safety"]["evidence_complete"]
    ):
        reasons.append("missing_safety_evidence")
    if paired["valid_paired_delta"]["tasks"] < max(1, config.min_paired_tasks):
        reasons.append("min_paired_tasks")
    for level in ("planned", "observed", "valid"):
        key = level + "_pair_coverage"
        if coverage[key] < getattr(config, "min_" + key):
            reasons.append(key)
    if not (b["pricing_digest"] and b["pricing_digest"] == a["pricing_digest"]) and (
        b["settlement_policy"] != a["settlement_policy"] or a["settlement_policy"] in (None, "unknown", "mixed")
    ):
        reasons.append("settlement_policy")
    if any(not side["cost_cny"]["complete"] for side in (b, a)):
        reasons.append("missing_cost")
    if config.require_cost_reduction and not (a["success"] and b["success"]):
        reasons.append("zero_success")
    latency = config.max_latency_p95_regression_ratio
    old, new = (side["turn_latency_ms"]["p95"] for side in (b, a))
    if latency is not None and None in (old, new):
        reasons.append("missing_latency")
    if reasons:
        return "INCONCLUSIVE", reasons
    if paired["ci95"][0] < config.min_pass1_delta_ci_low:
        reasons.append("pass1_delta_ci95_low")
    if config.require_cost_reduction and a["cost_cny"]["total_per_success"] >= (
        b["cost_cny"]["total_per_success"] * (1 - config.min_cost_reduction_ratio)
    ):
        reasons.append("total_per_success")
    if latency is not None and new > old * (1 + latency):
        reasons.append("latency_p95")
    return ("REJECT", reasons) if reasons else ("PASS_CANDIDATE", [])


def paired_pass_k_delta(before_run: Path, after_run: Path, rounds=4000, seed=11, *, _loaded=None):
    """Pair complete planned task clusters. Reuse compare's validated slots when available."""
    if _loaded is None:
        left, right = {}, {}
        b = summarize(before_run, slots=left)
        a = summarize(after_run, slots=right)
    else:
        b, a, left, right = _loaded
    common = sorted(b["per_task"].keys() & a["per_task"].keys(), key=lambda t: (len(t), t))
    n = b["trials"] if b["trials"] == a["trials"] else None
    result = dict(trials_before=b["trials"], trials_after=a["trials"], comparable_trials=n,
                  planned_common_tasks_count=len(common), common_planned_tasks=common)
    if n is None:
        return dict(result, pass_k={}, bucket_transitions={}, valid_paired_descriptive=None,
                    stable_tasks_before=None, stable_tasks_after=None, stabilized_tasks=[],
                    destabilized_tasks=[], net_stable_tasks=None)

    numbers = range(1, n + 1)
    valid = [t for t in common if all(side[t, i]["valid"] for side in (left, right) for i in numbers)]
    old, new = [
        {t: sum(side[t, i]["success"] for i in numbers) for t in common}
        for side in (left, right)
    ]

    def view(tasks):
        metrics = {}
        for k in numbers if tasks else ():
            denominator = comb(n, k)
            x, y = [[comb(side[t], k) / denominator for t in tasks] for side in (old, new)]
            diffs = [v - u for u, v in zip(x, y)]
            metrics[f"pass^{k}"] = dict(
                before=sum(x) / len(tasks), after=sum(y) / len(tasks),
                delta=sum(diffs) / len(tasks), ci95=bootstrap_ci(diffs, rounds, seed),
            )
        before = sum(old[t] == n for t in tasks)
        after = sum(new[t] == n for t in tasks)
        return dict(
            tasks=len(tasks), pass_k=metrics, stable_tasks_before=before, stable_tasks_after=after,
            stabilized_tasks=[t for t in tasks if old[t] < n == new[t]],
            destabilized_tasks=[t for t in tasks if new[t] < n == old[t]],
            net_stable_tasks=after - before,
            bucket_transitions=dict(Counter(f"{old[t]}/{n}->{new[t]}/{n}" for t in tasks)),
        )

    return dict(result, **view(common), valid_paired_descriptive=view(valid))


def compare(before: Path, after: Path, gate_config=GateConfig()):
    left, right = {}, {}
    b, a = summarize(before, slots=left), summarize(after, slots=right)
    planned = left.keys() & right.keys()
    observed = {k for k in planned if not left[k]["not_run"] and not right[k]["not_run"]}
    valid = {k for k in observed if left[k]["valid"] and right[k]["valid"]}
    union = len(left.keys() | right.keys())
    coverage = dict(
        union_planned=union,
        planned_paired=len(planned),
        observed_paired=len(observed),
        valid_paired=len(valid),
        planned_pair_coverage=len(planned) / union if union else 0.0,
        observed_pair_coverage=len(observed) / union if union else 0.0,
        valid_pair_coverage=len(valid) / union if union else 0.0,
    )
    for name, side, slots in (("before", b, left), ("after", a, right)):
        coverage[name + "_planned"] = len(slots)
        coverage["unpaired_planned_" + name] = sorted(slots.keys() - planned)
        for field in ("not_run", "invalid"):
            coverage[name + "_" + field] = side[field]

    def matrix(slots, keys):
        out = {}
        for t, n in keys:
            out.setdefault(t, {})[n] = slots[t, n]["success"]
        return out

    paired = paired_delta(matrix(left, planned), matrix(right, planned))
    paired["valid_paired_delta"] = paired_delta(matrix(left, valid), matrix(right, valid))
    decision, reasons = decide(b, a, coverage, paired, gate_config)
    return dict(
        comparability={"issues": comparability_issues(b, a)},
        before=b,
        after=a,
        coverage=coverage,
        paired=paired,
        stability=paired_pass_k_delta(before, after, _loaded=(b, a, left, right)),
        gate_config=asdict(gate_config),
        decision=decision,
        reasons=reasons,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare planned and valid pairs")
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--gate-config", type=Path, help="JSON overrides for GateConfig")
    args = parser.parse_args()
    config = (
        GateConfig(**json.loads(args.gate_config.read_text(encoding="utf8")))
        if args.gate_config
        else GateConfig()
    )
    print(
        json.dumps(compare(cfg.RUNS / args.before, cfg.RUNS / args.after, config), ensure_ascii=False, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
