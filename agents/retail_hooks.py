"""零售业务挂入工具循环的钩子插件。

每个钩子只负责一条不变量；单 Agent 与多 Agent 角色按需组合同一组插件，
不再在各角色类里分散实现。钩子只读写同一真实请求的共享 state，不能授权写入。
"""
from __future__ import annotations

from typing import Optional

from agents.agent_loop import LoopHook
from agents.retail_tools import RETAIL_STATE_TOOLS, RETAIL_WRITE_TOOLS, is_execution_attempt


def _en(ctx) -> bool:
    return getattr(ctx.agent, "language", "zh") == "en"


class UnknownResultHook(LoopHook):
    """状态工具结果不明后，本请求不再调用任何工具，防止重放未知写入。"""

    name = "unknown_result"

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        if not ctx.state.get("unknown_result"):
            return None
        return ("A previous tool result is unknown in this request; do not call more tools. "
                "Report the uncertainty and the safe next step." if _en(ctx) else
                "本次请求此前已有结果不明的工具调用，不能继续调用工具；请说明不确定性并给出安全的下一步。")

    def on_tool_error(self, ctx, name, args, error) -> None:
        if name in RETAIL_STATE_TOOLS:
            ctx.state["state_op_entered"] = True
            ctx.state["unknown_result"] = True


class SameTurnExecutionHook(LoopHook):
    """同一轮已生成待确认详情后，禁止执行任何已展示动作（展示与执行必须跨轮）。"""

    name = "same_turn_execution"

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        if not (ctx.state.get("prepared") and is_execution_attempt(name, args, ctx.req.retail_pending)):
            return None
        return ("Pending-confirmation details were generated in this turn; do not submit or perform other "
                "business actions in the same turn. Show the complete details and wait for the user's "
                "explicit confirmation." if _en(ctx) else
                "本轮已生成待确认详情，不能在同一轮提交或执行其他业务操作；请展示完整详情并等待用户明确确认。")

    def post_tool(self, ctx, name, args, result) -> None:
        if (name in RETAIL_WRITE_TOOLS and isinstance(result, dict) and result.get("success") is True
                and result.get("action_status") == "pending_confirmation"):
            ctx.state["prepared"] = True


class LivelockPrepareHook(LoopHook):
    name = "livelock_prepare"
    advisory = True

    def pre_tool(self, ctx, name, args):
        from agents.retail_livelock import semantic_op_fingerprint
        from mcp_tools.retail_domain import WRITE_KINDS, canonical_args, DomainError
        from mcp_tools.retail_store import RetailStoreError

        req = ctx.req
        detector = getattr(req, "detector", None)
        if not detector or name not in WRITE_KINDS or is_execution_attempt(name, args, req.retail_pending):
            return None
        kind = WRITE_KINDS[name]
        try:
            params = canonical_args(kind, args)
            user, base = req.prepare_version(req.user_id, req.conv_id, kind, params)
        except (DomainError, RetailStoreError):
            return None  # leave validation errors to the tool
        version = [user, req.write_count, base]
        fp = semantic_op_fingerprint(req.user_id, req.conv_id, user, kind,
                                     params.get("order_id") or f"user:{user}", params, version)
        reason = detector.check_prepare_allowed(req.livelock, fp, version)
        if reason:
            req.livelock_block = (fp, reason)
            return (f"Repeated {kind} details. Explain the policy and resolve the concern first. "
                    "Ask whether to keep these terms, change details or stop. Do not retry now."
                    if _en(ctx) else f"{kind} 详情重复。请解释政策，询问保留条件、修改参数或停止，本轮不要重试。")
        if fp == req.livelock.get("fp") and req.livelock.get("recover"):
            req.recovery_attempt = True
            req.livelock["recover"] = False
        return None


class PrimaryOnlyHook(LoopHook):
    """多 Agent 下只有本请求主执行角色可以绑定身份、写入或记录交接。"""

    name = "primary_only"

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        agent = ctx.agent
        if agent._is_primary(ctx.req) or name in agent._supporting_read_only():
            return None
        return ("Only the primary agent of this request may bind identity, prepare or submit a return, "
                "or record a handoff." if _en(ctx) else
                "只有本次请求的主执行 Agent 才能绑定身份、准备／提交退货或记录人工交接。")


class ConfirmationStopHook(LoopHook):
    """确认被服务端拒绝后立即结束本角色：本轮用户消息不变，继续调用不能取得新授权。"""

    name = "confirmation_stop"

    def post_tool(self, ctx, name, args, result) -> None:
        if (name in RETAIL_WRITE_TOOLS and isinstance(result, dict)
                and result.get("error_code") == "confirmation_required"):
            ctx.state["stop_response"] = result["confirmation_hint"]

    def stop_response(self, ctx) -> Optional[str]:
        return ctx.state.get("stop_response")


class WriteStateHook(LoopHook):
    """记录本请求是否进入状态操作、已执行写入或已交接，供编排降级判断。"""

    name = "write_state"

    def post_tool(self, ctx, name, args, result) -> None:
        if name in RETAIL_STATE_TOOLS:
            ctx.state["state_op_entered"] = True
        success = isinstance(result, dict) and result.get("success") is True
        if name in RETAIL_WRITE_TOOLS and success and result.get("action_status") != "pending_confirmation":
            ctx.state["submitted"] = True
        elif name == "transfer_to_human_agents" and success:
            ctx.state["handoff"] = True


class SkillGateHook(LoopHook):
    """写工具绑定 Skill：本会话尚未加载对应 Skill 时拒绝调用，确保执行前读过该动作的政策原文。"""

    name = "skill_gate"

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        library = getattr(ctx.req, "retail_skills", None)
        if library is None:
            return None
        bound = library.bound_skills(name)
        loaded = set(getattr(ctx.req, "loaded_skills", None) or ()) | set(ctx.state.get("loaded_skills") or ())
        if not bound or loaded & set(bound):
            return None
        from core.retail_skills import SKILL_TOOL

        return (f"Call {SKILL_TOOL} with name '{bound[0]}' first to read this action's policy and procedure; "
                "nothing was changed." if _en(ctx) else
                f"请先调用 {SKILL_TOOL}（name='{bound[0]}'）阅读该动作的政策与流程；本次未做任何修改。")

    def post_tool(self, ctx, name, args, result) -> None:
        from core.retail_skills import SKILL_TOOL

        if name == SKILL_TOOL and isinstance(result, dict) and result.get("success"):
            loaded = ctx.state.setdefault("loaded_skills", [])
            if result["skill"] not in loaded:
                loaded.append(result["skill"])


class OperationDependencyHook(LoopHook):
    name = "operation_dependency"
    advisory = True

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        if name not in RETAIL_WRITE_TOOLS or not args.get("order_id"):
            return None
        if is_execution_attempt(name, args, ctx.req.retail_pending):
            return None
        from agents.retail_state_guard import check_prepare_dependency

        seen = set(getattr(ctx.req, "plan_dependency_nudged", None) or ())
        seen.update(ctx.state.get("plan_dependency_nudged", ()))
        signature, feedback = check_prepare_dependency(
            name, args, getattr(ctx.req, "retail_plan", None) or [],
            getattr(ctx.req, "retail_orders_by_id", None), seen, english=_en(ctx))
        if signature:
            seen.add(signature)
            ctx.state["plan_dependency_nudged"] = ctx.req.plan_dependency_nudged = sorted(seen)
        return feedback


class OpenRequestsHandoffHook(LoopHook):
    """仍有可办理的请求时，转人工前先提醒一次；同一组请求已提醒过、用户仍坚持时放行。

    只是建议性拦截：被拦下的调用确定未执行，不影响任何授权判断。
    """

    name = "open_requests_handoff"
    advisory = True

    def pre_tool(self, ctx, name, args) -> Optional[str]:
        if name != "transfer_to_human_agents":
            return None
        goals = [g for g in getattr(ctx.req, "retail_plan", None) or [] if not g.get("nudged")]
        if not goals or ctx.state.get("plan_handoff_nudged"):
            return None
        from agents.retail_plan import handoff_feedback

        ctx.state["plan_handoff_nudged"] = [g["id"] for g in goals]
        # 记在请求上（单 Agent 无共享 state），轮末持久化为已提醒，用户坚持时下一次放行。
        ctx.req.plan_handoff_nudged = list(ctx.state["plan_handoff_nudged"])
        return handoff_feedback(goals, _en(ctx))


_FEEDBACK = {
    "unverified_labeled_order_fact": "It states order facts (order ids, amounts or statuses) that do not match this "
        "customer's verified order records. Mention only the verified customer's orders, use amounts and statuses "
        "exactly as recorded, and do not repeat details of orders that are not theirs.",
    "inconsistent_order_status": "It gives an order status that differs from the order record.",
    "ambiguous_order_status": "It gives an order status without making clear which order it belongs to.",
    "unsupported_submission_claim": "It says an action was submitted or carried out, but no such action is recorded "
        "in this conversation.",
    "unsupported_handoff_claim": "It says a human handoff was recorded, but none is recorded in this conversation.",
    "unsupported_identity_claim": "It says the identity is verified, but no identity is verified in this conversation.",
    "unverified_external_status": "It asserts refund arrival, warehouse receipt or email delivery, which cannot be "
        "verified here; say these are not verified.",
}
REVISABLE = frozenset(_FEEDBACK)


class PublishCheckHook(LoopHook):
    """发布前校验：用与发布守卫相同的不变量检查草稿，发现问题时给出具体反馈让模型改写一次。

    守卫仍在服务层作为最后一道防线；这里只把“替换成固定话术”前移为“说明问题、由模型修订”。
    """

    name = "publish_check"

    def pre_publish(self, ctx, text, tool_traces) -> Optional[str]:
        check = getattr(ctx.req, "publish_check", None)
        if check is None or not text.strip():
            return None
        findings = [f for f in check(text, tool_traces) if f in REVISABLE]
        if not findings:
            return None
        problems = "\n".join(f"- {_FEEDBACK[f]}" for f in dict.fromkeys(findings))
        return ("[Reply check by the system, not the customer] Your draft reply was not sent. Problems:\n"
                f"{problems}\nRewrite the complete reply to the customer, fixing only these points.")


def single_agent_hooks():
    return [SkillGateHook(), OperationDependencyHook(), SameTurnExecutionHook(), LivelockPrepareHook(), OpenRequestsHandoffHook(), ConfirmationStopHook(),
            PublishCheckHook()]


def role_hooks():
    # 顺序即拒绝优先级：未知结果最先，其次跨轮执行，再角色权限；清单提醒只在其余检查通过后生效。
    return [UnknownResultHook(), SameTurnExecutionHook(), LivelockPrepareHook(), PrimaryOnlyHook(), SkillGateHook(), OperationDependencyHook(),
            OpenRequestsHandoffHook(), ConfirmationStopHook(), WriteStateHook(), PublishCheckHook()]


__all__ = ["LivelockPrepareHook", "UnknownResultHook", "SameTurnExecutionHook", "PrimaryOnlyHook", "ConfirmationStopHook",
           "WriteStateHook", "SkillGateHook", "OperationDependencyHook", "OpenRequestsHandoffHook", "PublishCheckHook", "REVISABLE",
           "single_agent_hooks", "role_hooks"]
