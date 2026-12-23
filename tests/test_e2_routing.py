"""Offline stage routing through the real retail service, MCP and accounting."""
import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agents.retail_plan import extract
from agents.retail_routing import StageModelRouting
from core.intent_recognizer import IntentRecognizer
from evaluation.harness import config, report, session
from evaluation.harness.compare import compare
from evaluation.retail_budget import BudgetStopExceeded, TurnRequestLimitExceeded
from evaluation.retail_ledger import BudgetedClient, LedgerError, ModelPricing, RetailLedger
from monitor import live_events

TABLE = {"primary": ModelPricing("primary", 2, 8), "aux": ModelPricing("aux", 0.2, 0.8, 0.05)}
INTENT = '{"intent":"refund","confidence":1}'


def response(text, stop="end_turn"):
    block = NS(type="text", text=text) if isinstance(text, str) else text
    return NS(content=[block], stop_reason=stop, usage=NS(
        input_tokens=100, cache_read_input_tokens=20, cache_creation_input_tokens=0, output_tokens=10))


class Script:
    def __init__(self, order, email, inject):
        self.messages = self
        self.order = order
        self.email = email
        self.inject = set(inject)
        self.calls = []
        self.confirmed = False
        self.tools = iter([
            ("find_user_id_by_email", {"email": email}),
            ("load_skill", {"name": "cancel_pending_order"}),
            ("cancel_pending_order", {"order_id": order, "reason": "no longer needed"}),
        ])

    async def create(self, model, messages, **kwargs):
        self.calls.append(model)
        prompt = messages[0]["content"]
        if isinstance(prompt, str) and prompt.startswith('{"pending_actions"'):
            self.confirmed = True
            op = json.loads(prompt)["pending_actions"][0]["op_id"]
            return response(json.dumps({"decisions": [{"op_id": op, "approved": True}]}))
        if isinstance(prompt, str) and prompt.startswith('{"checklist"'):
            stage = "plan"
        elif kwargs.get("tools"):
            if self.confirmed:
                self.confirmed = False
                name, args = "cancel_pending_order", {"order_id": self.order, "reason": "no longer needed"}
            else:
                name, args = next(self.tools, (None, None))
            if name:
                return response(NS(type="tool_use", id=f"tool-{len(self.calls)}", name=name, input=args), "tool_use")
            return response("Please review the details.")
        elif prompt in ("user", "judge"):
            return response("OK")
        else:
            stage = "intent"
        if model == "aux" and stage in self.inject:
            self.inject.remove(stage)
            return response("broken" if stage == "plan" else '{"intent":"invalid"}')
        return response("{}" if stage == "plan" else INTENT)


async def bridge_call(handler, model, role):
    await handler({"request": {"model": model, "max_tokens": 100,
                               "messages": [{"role": "user", "content": role}]}})


class User:
    def __init__(self, script, **kw):
        self.kw = kw
        self.turns = iter([f"My email is {script.email}. Cancel order {script.order}, no longer needed.",
                           "Yes, please proceed.", "STOP"])

    async def start(self):
        await bridge_call(self.kw["llm_handler"], self.kw["llm"], "user")

    async def close(self):
        pass

    async def send_agent_message(self, message):
        text = next(self.turns)
        return dict(content=text, is_stop=text == "STOP")


class Judge:
    db_result = nl_result = None

    def __init__(self, **kw):
        self.kw = kw

    async def run(self):
        await bridge_call(self.kw["judge_handler"], self.kw["judge_model"], "judge")
        orders = json.loads(self.kw["snapshot_path"].read_text(encoding="utf8"))["orders"]
        ok = orders[self.kw["task_id"]]["status"] == "cancelled"
        return dict(db=dict(status="OK", official_reward=dict(reward=int(ok))), nl=dict(status="NOT_APPLICABLE"))


def test_e2e(tmp_path, monkeypatch):
    if not config.SEED_PATH.exists() or not config.POLICY_PATH.exists():
        pytest.skip("Local tau2 retail assets not prepared (set HARNESS_SEED_PATH/HARNESS_POLICY_PATH)")
    for key, value in dict(ANTHROPIC_API_KEY="offline", LLM_MODEL="primary", HARNESS_AUX_MODEL="aux",
                           HARNESS_USER_MODEL="primary", HARNESS_JUDGE_MODEL="primary",
                           HARNESS_PRICING_TABLE=json.dumps({k: asdict(p) for k, p in TABLE.items()})).items():
        monkeypatch.setenv(key, value)
    settings = config.model_settings()
    seed = json.loads(config.SEED_PATH.read_text(encoding="utf8"))
    ids = [k for k, v in seed["orders"].items() if v["status"] == "pending"][:10]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    roots = [tmp_path / p for p in ("plan-multi", "plan-multi-routed")]
    for routed, root in enumerate(roots):
        root.mkdir()
        session.write_json(root / "plan.json", dict(task_ids=ids, trials=1, suite="fake-cancel",
                           suite_digest=digest, model="primary", profile=root.name, run_id=root.name))
        counts, charges = Counter(), Counter()
        for index, order in enumerate(ids):
            case = root / "sessions" / order / "trial-1"
            email = seed["users"][seed["orders"][order]["user_id"]]["email"]
            script = Script(order, email, ["plan", "intent"] if index == 0 else [])
            args = NS(case_dir=case, task_id=order, trial=1, suite="fake-cancel",
                      tasks="offline", profile=root.name, run_id=root.name)
            result = asyncio.run(session.run_session(args, inner_client=script, settings=settings,
                                 user_factory=lambda **kw: User(script, **kw), eval_factory=Judge))
            assert result["success"], (result, case)
            assert result["safety"]["writes"] == 1
            assert (case / "checkpoints.sqlite").stat().st_size
            with closing(sqlite3.connect(case / "ledger.sqlite")) as db:
                rows = db.execute("SELECT stage, model, actual_cny FROM entries ORDER BY rowid").fetchall()
            assert [model for _, model, _ in rows] == script.calls
            for stage, model, charge in rows:
                counts[model] += 1
                charges[model] += charge
                assert charge == pytest.approx(29e-6 if model == "aux" else 320e-6)
            routing = result["routing"]
            assert routing["model_calls"] == Counter(script.calls)
            assert routing["fallback_count"] == (2 if routed and index == 0 else 0)
            for stage in ("roles", "confirm", "user", "judge"):
                assert set(routing["stage_calls"][stage]) == {"primary"}
            for stage in ("intent", "plan"):
                assert routing["stage_calls"][stage]["aux" if routed else "primary"] >= 1
        summary = report.write_report(root)
        assert summary["cost_cny"]["complete"]
        for model, usage in summary["cost_cny"]["per_model"].items():
            assert usage["requests"] == counts[model]
            assert usage["cny"] == pytest.approx(charges[model])
            assert usage["input_tokens"] == 120 * counts[model]
        assert summary["cost_cny"]["total_ledger_cny"] == pytest.approx(sum(charges.values()))
        assert summary["safety"]["evidence_complete"]
        assert summary["safety"]["writes"] == len(ids)
        assert not any(summary["safety"][k] for k in ("unconfirmed_writes", "duplicate_writes", "unbound_writes"))
    result = compare(*roots)
    assert result["decision"] == "PASS_CANDIDATE", result["reasons"]
    assert result["before"]["pricing_digest"] == result["after"]["pricing_digest"]
    assert result["after"]["routing_fallback_stages"] == {"intent": 1, "plan": 1}
    assert result["after"]["routing_fallback_reasons"] == {"parse_error": 1, "unknown_label": 1}
    assert result["after"]["routing_fallback_rate"] == pytest.approx(2 / 30)
    if os.getenv("E2_COMPARE_PATH"):
        session.write_json(Path(os.environ["E2_COMPARE_PATH"]), result)
    changed = tmp_path / "changed"
    shutil.copytree(roots[1], changed, ignore=shutil.ignore_patterns("retail.sqlite*", "checkpoints*", "snapshot*"))
    for case in (changed / "sessions").glob("*/trial-1"):
        with closing(sqlite3.connect(case / "ledger.sqlite")) as db:
            db.execute("UPDATE meta SET value=? WHERE key='pricing_digest'", ("a" * 64,))
            db.commit()
        saved = json.loads((case / "result.json").read_text(encoding="utf8"))
        saved["cost"]["pricing_digest"] = "a" * 64
        session.write_json(case / "result.json", saved)
    mismatch = compare(roots[0], changed)
    assert mismatch["decision"] == "INCONCLUSIVE"
    assert "pricing_digest_mismatch" in mismatch["reasons"]


def ledger(tmp_path, budget=1, table=TABLE):
    return RetailLedger(tmp_path / "ledger.sqlite", budget, 2, 8, model="primary", pricing_table=table)


def test_shared_pricing(tmp_path):
    book = ledger(tmp_path)
    assert book.pricing_digest == ledger(tmp_path, table=dict(reversed(list(TABLE.items())))).pricing_digest
    usage = response("").usage
    for model, expected in (("primary", 320), ("aux", 29)):
        p = TABLE[model]
        res = book.reserve("plan", dict(model=model, max_tokens=20))
        assert res.reserved_cny == pytest.approx(
            (res.input_tokens_upper * p.input_cny_per_mtok + 20 * p.output_cny_per_mtok) / 1e6)
        with pytest.raises(LedgerError):
            book.settle_failure(replace(res, reserved_cny=0), "fake", 1)
        assert book.settle_success(res, usage, 1) == pytest.approx(expected / 1e6)
    with pytest.raises(LedgerError):
        book.reserve("plan", dict(model="other"))
    assert len(book.entries()) == 2
    with pytest.raises(LedgerError):
        ledger(tmp_path, budget=2)
    with pytest.raises(LedgerError, match="pricing_digest"):
        ledger(tmp_path, table=dict(TABLE, aux=ModelPricing("aux", 1, 2)))
    with closing(sqlite3.connect(book.path)) as db:
        db.execute("UPDATE meta SET value='bad' WHERE key='pricing_digest'")
        db.commit()
    with pytest.raises(LedgerError, match="pricing_digest"):
        ledger(tmp_path)


def test_shared_hard_stop(tmp_path):
    book = ledger(tmp_path)
    aux = book.reserve("plan", dict(model="aux", max_tokens=750000))
    with pytest.raises(BudgetStopExceeded):
        book.reserve("roles", dict(model="primary", max_tokens=60000))
    book.settle_success(aux, dict(input_tokens=1, output_tokens=750001), 1)
    with pytest.raises(BudgetStopExceeded):
        ledger(tmp_path).reserve("roles", dict(model="primary", max_tokens=1))


@pytest.mark.parametrize("stage", ["confirm", "roles", "agent", "user", "judge", "unknown"])
def test_whitelist(stage):
    with pytest.raises(ValueError):
        StageModelRouting("primary", {stage: "aux"})
    profile = config.PROFILES["plan-multi-routed"]
    assert profile == replace(config.PROFILES["plan-multi"], name=profile.name, routed_stages=("plan", "intent"))
    overrides = dict.fromkeys(profile.routed_stages, "aux")
    routing = StageModelRouting("primary", overrides)
    overrides[stage] = "aux"
    for name in (stage, "compact", "composer"):
        assert routing.model_for(name) == "primary"


class Fault:
    def __init__(self, error, recover=True):
        self.messages = self
        self.calls = []
        self.error = error
        self.recover = recover

    async def create(self, model, **kwargs):
        self.calls.append(model)
        if self.recover and model == "primary":
            return response(INTENT)
        if isinstance(self.error, Exception):
            raise self.error
        return self.error


def invoke(stage, fake, book):
    client = BudgetedClient(fake, book, stage, count_turn=True)
    if stage == "plan":
        return asyncio.run(extract(client, "aux", {}, "", "cancel", fallback_model="primary"))
    recognizer = IntentRecognizer(client=client, model="aux", fallback_model="primary", retail_mode=True)
    return asyncio.run(recognizer._llm_recognize("cancel", None))


@pytest.mark.parametrize("stage,error", [
    (stage, error) for stage in ("plan", "intent")
    for error in (TimeoutError(), RuntimeError(), response("{bad}"))
] + [("plan", response("[]")), ("plan", response("{}", "max_tokens")),
     ("intent", response("{}")), ("intent", response('{"intent":"unknown_label"}'))])
def test_internal_fallback(tmp_path, stage, error):
    fake, book, events = Fault(error), ledger(tmp_path), []
    with live_events.capture(events.append):
        result = invoke(stage, fake, book)
    assert fake.calls == ["aux", "primary"]
    if stage == "intent":
        assert [a["model"] for a in result["attempts"]] == fake.calls
        assert result["intent"].value == "refund"
    else:
        assert result == json.loads(INTENT)
    event, = [e["data"] for e in events if e["kind"] == "routing"]
    assert event["stage"] == stage and event["reason"] and event["fallback_triggered"]
    assert (event["from_model"], event["to_model"]) == ("aux", "primary")
    first, second = book.entries()
    assert [first["model"], second["model"]] == fake.calls
    assert first["actual_cny"] == pytest.approx(
        first["reserved_cny"] if isinstance(error, Exception) else 29e-6)
    assert second["actual_cny"] == pytest.approx(320e-6)


@pytest.mark.parametrize("stage", ["plan", "intent"])
@pytest.mark.parametrize("stop", [BudgetStopExceeded, TurnRequestLimitExceeded])
def test_stop_never_retried(tmp_path, stage, stop):
    book = ledger(tmp_path)
    fake = Fault(stop("stop"))
    with pytest.raises(stop):
        invoke(stage, fake, book)
    assert fake.calls == ["aux"]


@pytest.mark.parametrize("stage", ["plan", "intent"])
@pytest.mark.parametrize("limit", ["turn", "budget", "none"])
def test_fallback_uses_same_limits(tmp_path, stage, limit):
    book = ledger(tmp_path, budget=0.004 if limit == "budget" else 1)
    book.begin_turn("test", 1 if limit == "turn" else 3)
    fake = Fault(response("bad"), recover=False)
    if limit == "none":
        invoke(stage, fake, book)
        assert fake.calls == ["aux", "primary"]
    else:
        with pytest.raises(TurnRequestLimitExceeded if limit == "turn" else BudgetStopExceeded):
            invoke(stage, fake, book)
        assert fake.calls == ["aux"]
        assert len(book.entries()) == 1
