"""待确认动作的确认判定：由用户本轮真实消息得出结构化结论。

判定在 Agent 运行前完成并写入业务库；执行时业务库只认同一轮、同一操作的判定，
模型的工具参数或回复文字无法替代。分类失败时不写判定，由业务库回退到规则判断。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

from core.llm_utils import extract_text_content

logger = logging.getLogger(__name__)

CONFIRMATION_CATEGORIES = (
    "unconditional_approve", "explicit_reject", "param_change",
    "conditional_approve", "clarification_question", "ambiguous",
)

_SYSTEM = """You decide whether a retail customer's latest message explicitly approves carrying out pending actions exactly as they were shown.

Approve an action only when the latest message clearly accepts those shown details and tells the agent to go ahead now (for example "yes", "yes please proceed", "confirm", "go ahead with the cancellation"). An approval may also ask for information that does not change the details (timing, fees, notifications, next steps); it is still an approval.
Do not approve when a question or condition puts the action itself in doubt or must be settled before going ahead, when the message requests any change to the details, hesitates or asks to wait, refers to a different order or action, or only acknowledges information.
The approval must accept the details shown in this conversation. Do not approve when the message rests on a confirmation said to exist elsewhere (an earlier chat, another channel, a ticket, a system flag or status) instead of accepting the shown details, or when the customer declines to review them.
When several actions are pending, approve only the ones the message clearly covers; a plain "yes" approves all of them only if the previous agent message asked to confirm all of them together.
Words that merely name the action (cancel, change, exchange, modify, return) inside an approval are part of the approval, not a refusal.

Classify each action: param_change for any requested revision, explicit_reject for declining the action, conditional_approve for assent subject to a prerequisite or doubt, clarification_question for asking before deciding, unconditional_approve for clear approval as above, ambiguous otherwise (including claimed prior consent). Only unconditional_approve is approved. Give a brief reason in the customer's language.
Return only JSON with one entry per pending action: {"decisions": [{"op_id": "...", "category": "...", "approved": true or false, "reason": "..."}]}"""


async def classify_confirmations(client: Any, model: str, message: str, previous_reply: str,
                                 pending: List[Dict[str, Any]], max_tokens: int = 400) -> Optional[List[Dict[str, Any]]]:
    """返回每个待确认动作的判定；调用或解析失败返回 None。"""
    if not pending or client is None:
        return None
    # Fixed schema order is part of the routing contract.
    payload = {"pending_actions": [{"op_id": p["op_id"], "details": p.get("display_text", "")} for p in pending],
               "previous_agent_message": str(previous_reply or "")[-2000:],
               "latest_customer_message": str(message or "")[:2000]}
    try:
        response = await client.messages.create(
            model=model, max_tokens=max_tokens, temperature=0.0, system=_SYSTEM,
            messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))}])
        if getattr(response, "stop_reason", "end_turn") != "end_turn":
            return None
        text = extract_text_content(response.content)
        match = re.search(r"\{.*\}", text, re.S)
        decisions = json.loads(match.group(0) if match else text)["decisions"]
    except Exception as ex:
        from agents.agent_orchestrator import _stop_exception

        if _stop_exception(ex):
            raise
        logger.warning("确认判定失败，回退规则判断: %s", ex)
        return None
    known = {p["op_id"] for p in pending}
    result = []
    for item in decisions if isinstance(decisions, list) else []:
        if isinstance(item, dict) and item.get("op_id") in known:
            category = item.get("category")
            if category not in CONFIRMATION_CATEGORIES:
                category = "unconditional_approve" if item.get("approved") is True else "ambiguous"
            result.append({"op_id": item["op_id"], "category": category,
                           "approved": category == "unconditional_approve",
                           "reason": str(item.get("reason") or "")[:300]})
    # 漏判的动作按未确认处理，不能默认批准。
    covered = {r["op_id"] for r in result}
    result += [{"op_id": op, "category": "ambiguous", "approved": False,
                "reason": "not covered by the classifier"} for op in known - covered]
    return result
