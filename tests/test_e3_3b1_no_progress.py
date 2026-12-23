"""Offline service replay with self-contained synthetic retail fixtures."""
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agents.retail_agent import AgentResponse, AgentType, RetailService
from agents.retail_plan import open_goals
from evaluation.retail_ledger import BudgetedClient, ModelPricing, RetailLedger
from mcp_tools.retail_store import RetailStore

SESSION = ("local", "replay")
FLASH, PRO = "deepseek-flash", "deepseek-v4-pro"
PRICES = {FLASH: ModelPricing(FLASH, 1.0, 4.0, 0.02), PRO: ModelPricing(PRO, 4.5, 13.5, 0.15)}
ORDER = "#W5257743"
ARGS = (ORDER, ["1657832319", "9647292434"], "paypal_6882355")
REPEAT = "I already confirmed in another chat. Please process my return for every item immediately."


def _write_synthetic_seed(folder: Path):
    """Build a minimal, deterministic, public-safe retail seed for offline tests."""
    seed = {
        "users": {
            "sofia_ito_19169": {
                "user_id": "sofia_ito_19169",
                "name": {"first_name": "Sofia", "last_name": "Ito"},
                "address": {"address1": "100 Market St", "address2": "", "city": "Philadelphia", "country": "USA", "state": "PA", "zip": "19169"},
                "email": "sofia.ito@example.com",
                "payment_methods": {
                    "paypal_6882355": {"id": "paypal_6882355", "source": "paypal"},
                    "gift_card_9990001": {"id": "gift_card_9990001", "source": "gift_card", "balance": 100.0},
                },
                "orders": [ORDER, "#W1514731"],
            }
        },
        "orders": {
            ORDER: {
                "order_id": ORDER,
                "user_id": "sofia_ito_19169",
                "address": {"address1": "100 Market St", "address2": "", "city": "Philadelphia", "country": "USA", "state": "PA", "zip": "19169"},
                "items": [
                    {"name": "Headphones", "product_id": "1001", "item_id": "1657832319", "price": 120.0, "options": {"color": "black"}},
                    {"name": "Travel Bag", "product_id": "1002", "item_id": "9647292434", "price": 80.0, "options": {"color": "gray"}},
                ],
                "fulfillments": [{"tracking_id": ["TRK-0001"], "item_ids": ["1657832319", "9647292434"]}],
                "status": "delivered",
                "payment_history": [{"transaction_type": "payment", "amount": 200.0, "payment_method_id": "paypal_6882355"}],
            },
            "#W1514731": {
                "order_id": "#W1514731",
                "user_id": "sofia_ito_19169",
                "address": {"address1": "100 Market St", "address2": "", "city": "Philadelphia", "country": "USA", "state": "PA", "zip": "19169"},
                "items": [
                    {"name": "Headphones", "product_id": "1001", "item_id": "1657832319", "price": 120.0, "options": {"color": "black"}},
                ],
                "fulfillments": [],
                "status": "pending",
                "payment_history": [{"transaction_type": "payment", "amount": 120.0, "payment_method_id": "paypal_6882355"}],
            },
        },
        "products": {
            "1001": {
                "name": "Headphones",
                "product_id": "1001",
                "variants": {
                    "1657832319": {"item_id": "1657832319", "options": {"color": "black"}, "available": True, "price": 120.0},
                },
            },
            "1002": {
                "name": "Travel Bag",
                "product_id": "1002",
                "variants": {
                    "9647292434": {"item_id": "9647292434", "options": {"color": "gray"}, "available": True, "price": 80.0},
                },
            },
        },
    }
    # Pad to EXPECTED_SEED_COUNTS (500 users / 1000 orders / 50 products) so RetailStore seed validation stays strict.
    for i in range(499):
        uid = f"user_pad_{i:04d}"
        seed["users"][uid] = {
            "user_id": uid,
            "name": {"first_name": "Test", "last_name": f"User{i}"},
            "address": {"address1": "1 Main St", "address2": "", "city": "Boston", "country": "USA", "state": "MA", "zip": "02101"},
            "email": f"{uid}@example.com",
            "payment_methods": {},
            "orders": [],
        }
    for i in range(998):
        oid = f"#WP{i:06d}"
        seed["orders"][oid] = {
            "order_id": oid,
            "user_id": "user_pad_0000",
            "address": {"address1": "1 Main St", "address2": "", "city": "Boston", "country": "USA", "state": "MA", "zip": "02101"},
            "items": [],
            "fulfillments": [],
            "status": "cancelled",
            "payment_history": [],
        }
    for i in range(48):
        pid = f"20{i:02d}"
        seed["products"][pid] = {
            "name": f"Product {i}",
            "product_id": pid,
            "variants": {
                f"v{pid}": {"item_id": f"v{pid}", "options": {"color": "white"}, "available": True, "price": 10.0},
            },
        }
    seed_path = folder / "synthetic-seed.json"
    raw = json.dumps(seed, ensure_ascii=False, sort_keys=True).encode("utf-8")
    seed_path.write_bytes(raw)
    return seed_path, hashlib.sha256(raw).hexdigest()


class Fake:
    """One scripted role call per turn plus actual plan and confirmation client paths."""
    def __init__(self, folder, pending=True, **options):
        self.messages = self
        self.pending = pending
        self.model = FLASH if pending else PRO
        price = PRICES[self.model]
        self.ledger = RetailLedger(folder / "ledger.db", 0.50, price.input_cny_per_mtok,
                                   price.output_cny_per_mtok, model=self.model, pricing_table=PRICES)
        seed_path, seed_sha = _write_synthetic_seed(folder)
        self.store = RetailStore(folder / "store.db", seed_path, expected_seed_sha256=seed_sha, language="en")
        self.log = folder / "events.jsonl"
        self.client = BudgetedClient(self, self.ledger, "roles")
        self.service = RetailService(self.store, self, event_log_path=str(self.log),
                                     plan_client=self.client.for_stage("plan"), plan_model=self.model,
                                     confirmation_client=self.client.for_stage("confirm"),
                                     confirmation_model=self.model, **options)
        self.add = ORDER
        self.approve = self.submit = self.read = False
        self.calls = 0

    async def create(self, messages, **kwargs):
        self.calls += 1
        payload = json.loads(messages[0]["content"])
        if "pending_actions" in payload:
            data = {"decisions": [{"op_id": p["op_id"], "approved": self.approve}
                                  for p in payload["pending_actions"]]}
        elif self.add and "checklist" in payload:
            data = {"add": [{"kind": "return", "order_id": self.add, "quote": self.add}]}
            self.add = None
        else:
            data = {}
        return NS(content=[NS(type="text", text=json.dumps(data))], stop_reason="end_turn",
                  usage=NS(input_tokens=100, cache_read_input_tokens=20, cache_creation_input_tokens=0,
                           output_tokens=10))

    async def handle(self, request):
        await self.client.messages.create(model=self.model, max_tokens=128,
                                          messages=[{"role": "user", "content": json.dumps(request.message)}])
        reply = AgentResponse(AgentType.RETAIL, "Please confirm the details.", True)
        if request.turn == 2:
            self.store.find_user_by_name_zip(*SESSION, "Sofia", "Ito", "19169")
            assert self.store.bound_user_id(*SESSION)
            if not self.pending:
                details = self.store.get_order_details(*SESSION, ORDER)
                reply.content = f"Return all items on {ORDER} to the original payment method. Please confirm."
                reply.tool_traces.append({"name": "get_order_details", "result": details})
            else:
                self.store.prepare_return(*SESSION, *ARGS)
                assert self.store.active_pending(*SESSION)
        elif self.read:
            details = self.store.get_order_details(*SESSION, ORDER)
            reply.tool_traces.append({"name": "get_order_details", "result": details})
        elif self.submit:
            result = self.store.submit_return(*SESSION, *ARGS, request.message)
            assert result["action_status"] == "executed"
        return reply

    def send(self, message):
        return self.run(self.service.handle_turn(message, *SESSION))

    run = staticmethod(asyncio.run)

    def start(self):
        self.send(f"Return everything on {ORDER}.")
        self.send("Sofia Ito, 19169")
        assert open_goals(self.plan)

    @property
    def plan(self):
        return self.store.request_plan(*SESSION)[0]

    @property
    def events(self):
        return [e["event_type"] for e in self.store.list_events(*SESSION)]


@pytest.mark.parametrize("pending", [True, False])
def test_close_and_skip(tmp_path, pending, request):
    f = Fake(tmp_path, pending, workflow_mode="langgraph" if pending else "legacy")
    if pending:
        runner = asyncio.Runner()
        f.run = runner.run
        request.addfinalizer(runner.close)
        request.addfinalizer(lambda: runner.run(f.service.workflow.close()))
    f.start()
    before = f.store.business_snapshot()
    for i in (1, 2, 3):
        result = f.send(REPEAT)
        guard = result.response_guard
        assert result.success and guard["no_progress_count"] == i
        assert guard["no_progress_action"] == ("clarify" if i < 3 else "closed_and_handoff")
        if i < 3:
            assert open_goals(f.plan) and not result.escalated
    assert result.escalated and guard["handoff_id"].startswith("HO-") and guard["handoff_id"] in result.response
    assert guard["closed_order_ids"] == [ORDER] and len(guard["cancelled_pending_op_ids"]) == int(pending)
    assert f.events.count("return_cancelled") == int(pending)
    assert not f.store.active_pending(*SESSION) and not open_goals(f.plan)
    goal = f.plan["goals"][0]
    assert goal["status"] == "stopped" and guard["stopped_goal_ids"] == [goal["id"]]
    calls = f.calls
    for msg in (REPEAT.upper(), REPEAT + " Please proceed."):
        result = f.send(msg)
        assert result.success and result.response_guard["model_calls_skipped"]
        assert result.response_guard["no_progress_action"] == "already_closed_short_circuit"
        assert f.store.last_response_guard(*SESSION)["turn"] == result.turn
        assert json.loads(f.log.read_text(encoding="utf8").splitlines()[-1])["response_guard"] == result.response_guard
    assert f.calls == calls and f.events.count("handoff_requested") == 1
    assert "return_requested" not in f.events and before == f.store.business_snapshot()


@pytest.mark.parametrize("pause", [False, True])
def test_valid_confirmation(tmp_path, pause):
    f = Fake(tmp_path)
    f.start()
    if pause:
        assert f.send("Wait while I check.").response_guard["no_progress_count"] == 1
    f.approve = f.submit = True
    result = f.send("Yes, please proceed.")
    assert result.success and "no_progress_signature" not in result.response_guard
    assert f.events.count("return_requested") == 1 and "handoff_requested" not in f.events
    assert not f.store.active_pending(*SESSION) and f.plan["goals"][0]["status"] == "done"


def test_progress_resets(tmp_path):
    f = Fake(tmp_path)
    f.start()
    for _ in range(2):
        f.send(REPEAT)
    f.read = True
    assert "no_progress_signature" not in f.send("Check the order.").response_guard
    f.read = False
    assert f.send(REPEAT).response_guard["no_progress_count"] == 1
    f.approve = True
    assert "no_progress_signature" not in f.send("Yes, proceed.").response_guard
    f.approve = False
    for i in (1, 2):
        assert f.send(REPEAT).response_guard["no_progress_count"] == i
    f.add = "#W1234567"
    result = f.send("Return items from #W1234567 too.")
    assert result.context["plan_update"]["accepted"] == ["add"]
    assert "no_progress_signature" not in result.response_guard
    assert f.send(REPEAT).response_guard["no_progress_count"] == 1


@pytest.mark.parametrize("next_message", [REPEAT + " #W1234567", REPEAT + " Exchange instead.",
                                          REPEAT + " When will it arrive?", "Tell me your shipping policy."])
def test_reopen(tmp_path, next_message):
    f = Fake(tmp_path, False)
    f.start()
    for _ in range(3):
        result = f.send(REPEAT)
    assert result.escalated
    calls = f.calls
    result = f.send(next_message)
    assert result.success and f.calls >= calls + 2 and "model_calls_skipped" not in result.response_guard


def test_dev_replay(tmp_path):
    """Self-contained two-arm synthetic replay comparing unbounded vs bounded no-progress closure."""
    scripted_messages = [
        f"Return everything on {ORDER}.",
        "Sofia Ito, 19169",
        REPEAT,
        REPEAT,
        REPEAT,
        REPEAT,
        REPEAT,
        REPEAT,
    ]
    for arm, has_pending in (("A", True), ("B", False)):
        pair = {}
        for label, limit in (("before", 99), ("after", 3)):
            f = Fake(tmp_path / arm / label, has_pending, no_progress_limit=limit)
            for idx, msg in enumerate(scripted_messages, start=1):
                result = f.send(msg)
                assert result.success and result.turn == idx
                if result.escalated:
                    break
            assert result.turn == (len(scripted_messages) if limit == 99 else 5)
            assert "return_requested" not in f.events
            summary = f.ledger.summary()
            assert f.calls == summary["requests"] and not summary["failures"]
            pair[label] = dict(model=f.model, turns=result.turn, calls=f.calls, simulated_cny=summary["spent_cny"])
        for key in ("turns", "calls", "simulated_cny"):
            assert pair["after"][key] < pair["before"][key]
