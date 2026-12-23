import asyncio
from core.context_engine import ContextEngine


def test_hysteresis():
    class Store:
        state = {"chars_per_token": 1}

        def context_state(self, *args):
            return self.state

        def save_context_state(self, *args):
            self.state = args[-1]

        def conversation_log(self, *args):
            return [dict(turn=i, kind="user", content=engine.user_blocks(i, {"blob": "x" * 4000}, "ok"))
                    for i in range(1, 5)]

    default_engine = ContextEngine(Store())
    assert default_engine.budget_tokens == 32000
    assert default_engine.low_watermark_ratio == 0.70

    engine = ContextEngine(Store(), budget_tokens=12000, low_watermark_ratio=0.8, keep_recent_turns=1)
    assert engine.budget_tokens == 12000
    assert engine.state_block(1, {"z": 2, "a": 1}).endswith('{"a":1,"z":2}')
    record = asyncio.run(engine.prepare("a", "c", 5))
    assert record["elided_upto_turn"] == 2 and record["tokens_after"] <= 9600
