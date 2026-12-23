"""受控自进化：由开发集失败轨迹反思，生成 Skill 操作要点的修改候选。

  uv run python -m evaluation.harness.evolve collect --runs <开发集运行...> --out <digest.json>
  uv run python -m evaluation.harness.evolve propose --digest <digest.json> --out-dir <候选根目录> --n 3 --budget-cny B --input-cny-per-mtok I --output-cny-per-mtok O
  uv run python -m evaluation.harness.evolve diff --candidate <候选目录>

只允许修改 Skill 的 description 与操作要点正文；政策原文章节、绑定工具、名称与授权逻辑不可变。
候选必须通过不变量校验（字段未变、长度受限、不含具体订单号／商品号／人名等案例原文），
随后在开发集上评估、经留出集闸门与维护者批准才发布。只读取开发集运行，不读留出集。
"""

from __future__ import annotations

import argparse
import hashlib
import math
import subprocess
import asyncio
import difflib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

from evaluation.harness import config as cfg, suites
from evaluation.retail_ledger import RetailLedger, build_budgeted_client

SKILLS = cfg.ROOT / "skills"
_CASE_TEXT = re.compile(
    r"#?W\d{7}|\b\d{10}\b|[\w.+-]+@[\w-]+\.\w+|\b(?:gift_card|credit_card|paypal)_\d+\b", re.I
)


def _skill_files(root: Path) -> Dict[str, Path]:
    return {p.parent.name: p for p in sorted(root.glob("retail-*/SKILL.md"))}


def _split(text: str):
    parts = text.split("---", 2)
    return parts[1], parts[2]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _content_hash(body):
    return _sha(json.dumps(body, sort_keys=True, separators=(",", ":")).encode())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _child(parent, name):
    _require(
        isinstance(name, str)
        and re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", name)
        and not name.endswith("."),
        "unsafe path component",
    )
    path = parent / name
    _require(path.resolve() == parent.resolve() / name and not path.is_symlink(), "redirected path")
    return path


def _source(run, root):
    folder = _child(cfg.RUNS, run)
    plan_bytes = _child(folder, "plan.json").read_bytes()
    plan = json.loads(plan_bytes)
    _require(plan.get("run_id") == run, "run identity mismatch")
    name = plan["suite"]
    dataset, _, selection = name.removesuffix("@half").partition(":")
    wanted = set(selection.split("+"))
    _require(
        "dev" in wanted
        and "holdout" not in name.lower()
        and dataset not in {"tau-core", "tau-mini", "tau-base"},
        "dev suite required",
    )
    directory = _child(root, dataset)
    tasks = _child(directory, "tasks.json")
    manifest = _child(directory, "manifest.json")
    _require(Path(plan["tasks_path"]).resolve() == tasks.resolve() and manifest.is_file(), "untrusted dataset")
    raw = manifest.read_bytes()
    rows = json.loads(raw)["tasks"]
    tags = {row["id"]: row.get("tags", []) for row in rows}
    _require(
        len(tags) == len(rows) and all(isinstance(v, list) for v in tags.values()), "invalid manifest tasks"
    )
    eligible = [k for k, v in tags.items() if wanted <= set(v)]
    if name.endswith("@half"):
        eligible = suites.half(eligible, tags)
    digest = suites.Suite(name, tasks, eligible).digest()
    _require(plan.get("suite_digest") == digest, "suite_digest mismatch")
    ids, trials = plan["task_ids"], plan["trials"]
    _require(
        isinstance(ids, list)
        and ids
        and len({t.casefold() for t in ids}) == len(ids)
        and type(trials) == int
        and trials > 0,
        "invalid plan",
    )
    sessions = _child(folder, "sessions")
    for task in ids:
        _require(task in eligible and "dev" in tags[task] and "holdout" not in tags[task], "non-dev task")
        _child(sessions, task)
    for directory in sessions.iterdir() if sessions.exists() else []:
        if not directory.is_dir():
            continue
        _require(directory.name in ids, "unplanned task directory")
        for trial in directory.iterdir():
            if trial.is_dir():
                match = re.fullmatch(r"trial-([1-9][0-9]*)(?:[.]aborted-[A-Za-z0-9_-]+)?", trial.name)
                _require(match and int(match[1]) <= trials, "unplanned trial directory")
                _child(directory, trial.name)
    return dict(
        run_id=run,
        suite=name,
        suite_digest=digest,
        plan_sha256=_sha(plan_bytes),
        manifest_sha256=_sha(raw),
        allowed_task_ids=ids,
        trials=trials,
    )


def collect(runs: List[str], max_turns: int = 14, *, datasets_root=None):
    _require(
        isinstance(runs, list)
        and runs
        and len(set(runs)) == len(runs)
        and type(max_turns) == int
        and max_turns > 0,
        "invalid sources",
    )
    sources = [_source(run, datasets_root or cfg.DATASETS) for run in runs]
    out = []
    for source in sources:
        run = source["run_id"]
        sessions = cfg.RUNS / run / "sessions"
        slots = ((t, n) for t in source["allowed_task_ids"] for n in range(1, source["trials"] + 1))
        for task, trial in slots:
            case = _child(sessions / task, f"trial-{trial}")
            path = _child(case, "result.json")
            if not path.exists():
                continue
            result = json.loads(path.read_bytes())
            _require(
                result.get("task_id") == task and str(result.get("trial")) == str(trial),
                "result identity mismatch",
            )
            if result.get("success") is not False or result.get("valid") is not True:
                continue
            dialogue = json.loads(_child(case, "dialogue.json").read_text(encoding="utf-8"))
            turns = []
            for turn in dialogue["turns"][-max_turns:]:
                tools = [
                    f"{t.get('tool_name')}({json.dumps(t.get('input'), ensure_ascii=False)[:160]})"
                    f"->{'ok' if t.get('result_success') else 'fail'}"
                    for t in turn.get("tool_traces") or []
                ]
                turns.append({"user": turn["user"][:600], "tools": tools, "agent": turn["assistant"][:900]})
            out.append(
                {
                    "run": run,
                    "trial": trial,
                    "task": result["task_id"],
                    "termination": result["termination"],
                    "db_ok": result.get("db_reward") == 1.0,
                    "changed": result.get("changed"),
                    "failed_assertions": [
                        c.get("nl_assertion") for c in result.get("nl_checks") or [] if not c.get("met")
                    ],
                    "turns": turns,
                }
            )
    body = dict(schema_version=1, max_turns=max_turns, source_runs=sources, records=out)
    return dict(**body, content_sha256=_content_hash(body))


def verify_digest_provenance(envelope, *, datasets_root=None):
    _require(
        isinstance(envelope, dict)
        and set(envelope) == {"schema_version", "max_turns", "source_runs", "records", "content_sha256"},
        "invalid digest schema",
    )
    body = dict(envelope)
    _require(body.pop("content_sha256") == _content_hash(body), "digest checksum mismatch")
    # Rebuild from trusted sources even if a modified document was rehashed.
    try:
        runs = [source["run_id"] for source in body["source_runs"]]
        expected = collect(runs, body["max_turns"], datasets_root=datasets_root)
    except (KeyError, TypeError, OSError) as exc:
        raise ValueError("invalid digest source") from exc
    _require(envelope == expected, "digest provenance mismatch")
    return expected["records"]


_SYSTEM = """You improve the procedure text of retail customer-service skills from failed conversations.
Each skill has fixed policy text (you cannot change it) and a short procedure ("playbook") the agent reads before acting.
Study the failures, find recurring causes that a better procedure would prevent, and rewrite the playbooks.

Rules:
- Write general procedures that would help any customer. Never include order ids, item ids, product names from the
  failures, customer names, emails, payment ids, amounts or quotes from the conversations.
- Do not weaken any safety rule: identity verification, showing details and waiting for explicit confirmation in a
  later message, one action at a time, and the policy limits stay as they are.
- Do not add steps that the tools or policy cannot support. Keep each playbook under 1800 characters.
- Change only skills whose failures you can explain; return the full new playbook for each changed skill.

Return only JSON: {"analysis": "short summary of failure causes",
"changes": [{"skill": "<directory name>", "description": "<one-line description>", "playbook": "<full new playbook markdown>",
"rationale": "why this prevents the failures"}]}"""


async def _propose_one(
    client, model: str, skills: Dict[str, str], failures: List[Dict[str, Any]], focus: str
) -> Dict[str, Any]:
    from core.llm_utils import extract_text_content

    payload = {"focus": focus, "skills": skills, "failures": failures}
    resp = await client.messages.create(
        model=model,
        max_tokens=6000,
        temperature=0.4,
        system=_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        extra_body={"thinking": {"type": "disabled"}},
    )
    text = extract_text_content(resp.content)
    match = re.search(r"\{.*\}", text, re.S)
    return json.loads(match.group(0) if match else text)


def validate(candidate: Path) -> List[str]:
    """不变量：技能集合、名称、绑定工具、政策章节、启用标记不变；正文受限且不含案例原文。"""
    problems = []
    base, cand = _skill_files(SKILLS), _skill_files(candidate)
    if set(base) != set(cand):
        return ["技能集合变化"]
    for name, path in base.items():
        old_meta, _ = _split(path.read_text(encoding="utf-8"))
        new_meta, new_body = _split(cand[name].read_text(encoding="utf-8"))
        keep = lambda meta: [
            l for l in meta.strip().splitlines() if not l.startswith("description:")
        ]  # noqa: E731
        if keep(old_meta) != keep(new_meta):
            problems.append(f"{name}: 除 description 外的字段被修改")
        if re.search(r"(?m)^---\s*$", new_body):
            problems.append(f"{name}: 正文含 front matter")
        if len(new_body) > 2400:
            problems.append(f"{name}: 正文过长")
        if _CASE_TEXT.search(new_body + new_meta):
            problems.append(f"{name}: 含具体标识（疑似案例原文）")
    return problems


def _outside_skills(path):
    _require(
        not path.resolve().is_relative_to(SKILLS.resolve())
        and (not path.is_file() or path.stat().st_nlink == 1),
        "protected skills directory",
    )


def write_candidate(change_set: Dict[str, Any], out: Path, *, digest_sha256=None) -> List[str]:
    _outside_skills(out)
    _require(not SKILLS.resolve().is_relative_to(out.resolve()), "protected ancestor")
    if out.exists():
        _require(
            all(
                (not p.is_file() or p.stat().st_nlink == 1)
                and not p.is_symlink()
                and p.resolve().is_relative_to(out.resolve())
                for p in out.rglob("*")
            ),
            "redirected candidate",
        )
    shutil.copytree(
        SKILLS,
        out,
        dirs_exist_ok=True,
        ignore=lambda d, names: [n for n in names if Path(d) == SKILLS and not n.startswith("retail-")],
    )
    files = _skill_files(out)
    _require(files.keys() == _skill_files(SKILLS).keys(), "unexpected candidate skill set")
    for change in change_set.get("changes") or []:
        name = change.get("skill")
        _require(name in files, "unknown skill")
        path = files[name]
        meta, _ = _split(path.read_text(encoding="utf-8"))
        meta = re.sub(
            r"(?m)^description:.*$",
            lambda _: "description: " + str(change.get("description", "")).replace("\n", " ")[:200],
            meta,
        )
        playbook = str(change.get("playbook", "")).strip()
        # 模型有时连同 front matter 一起返回整份文件，只保留正文。
        if playbook.startswith("---") and playbook.count("---") >= 2:
            playbook = playbook.split("---", 2)[2].strip()
        path.write_text("---" + meta + "---\n\n" + playbook + "\n", encoding="utf-8")
    (out / "CHANGES.json").write_text(json.dumps(change_set, ensure_ascii=False, indent=2), encoding="utf-8")
    problems = validate(out)
    commit = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=cfg.ROOT, text=True
    ).strip()
    manifest = dict(
        baseline_commit=commit,
        source_digest_sha256=digest_sha256,
        skill_hashes={name: _sha(path.read_bytes()) for name, path in files.items()},
        invariants=dict(passed=not problems, problems=problems),
        approval_status="pending_human_approval",
    )
    (out / "candidate_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return problems


def diff(candidate: Path) -> str:
    lines = []
    for name, path in _skill_files(SKILLS).items():
        new = candidate / name / "SKILL.md"
        lines += difflib.unified_diff(
            path.read_text(encoding="utf-8").splitlines(),
            new.read_text(encoding="utf-8").splitlines(),
            f"skills/{name}/SKILL.md",
            f"candidate/{name}/SKILL.md",
            lineterm="",
        )
    return "\n".join(lines)


async def propose(
    digest: Path,
    out_dir: Path,
    n: int,
    *,
    budget_cny=0,
    input_price=0,
    output_price=0,
    ledger_path=None,
    datasets_root=None,
):
    raw = digest.read_bytes()
    failures = verify_digest_provenance(json.loads(raw), datasets_root=datasets_root)
    _require(
        all(math.isfinite(v) and v > 0 for v in (budget_cny, input_price, output_price)),
        "positive budget and prices required",
    )
    ledger_path = ledger_path or out_dir / "ledger.sqlite"
    _outside_skills(ledger_path)
    _outside_skills(out_dir)
    _require(1 <= n <= 3, "expected 1-3 candidates")
    for index in range(1, n + 1):
        target = _child(out_dir, f"cand-{index}")
        _require(not target.exists(), "candidate already exists")
    cfg.load_env()
    settings = cfg.model_settings()
    model = settings["model"]
    skills = {name: path.read_text(encoding="utf8") for name, path in _skill_files(SKILLS).items()}
    ledger = RetailLedger(
        ledger_path,
        budget_cny,
        input_price,
        output_price,
        model=model,
        settlement_policy=settings["settlement_policy"],
    )
    client = build_budgeted_client(
        os.environ["ANTHROPIC_API_KEY"], settings["base_url"] or None, ledger, stage="evolve"
    )
    focuses = [
        "all failures",
        "failures where the database ended in the wrong state",
        "failures where the agent's wording or summary was judged wrong",
    ]
    try:
        for i, focus in enumerate(focuses[:n], 1):
            result = await _propose_one(client, model, skills, failures, focus)
            problems = write_candidate(result, out_dir / f"cand-{i}", digest_sha256=_sha(raw))
            print(f"cand-{i}: {problems or 'pending human approval'}")
    finally:
        await client.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description="受控自进化：反思失败、生成并校验 Skill 修改候选")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--out", required=True)
    p = sub.add_parser("propose")
    p.add_argument("--digest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--budget-cny", type=float, required=True)
    p.add_argument("--input-cny-per-mtok", type=float, required=True)
    p.add_argument("--output-cny-per-mtok", type=float, required=True)
    p.add_argument("--ledger-path", type=Path)
    d = sub.add_parser("diff")
    d.add_argument("--candidate", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--candidate", required=True)
    args = parser.parse_args()
    if args.cmd == "collect":
        data = collect(args.runs)
        _outside_skills(Path(args.out))
        Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(data['records'])} 个失败会话")
    elif args.cmd == "propose":
        asyncio.run(
            propose(
                Path(args.digest),
                Path(args.out_dir),
                args.n,
                budget_cny=args.budget_cny,
                input_price=args.input_cny_per_mtok,
                output_price=args.output_cny_per_mtok,
                ledger_path=args.ledger_path,
            )
        )
    elif args.cmd == "diff":
        print(diff(Path(args.candidate)))
    else:
        print(validate(Path(args.candidate)) or "通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
