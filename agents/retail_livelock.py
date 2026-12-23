"""Bounded semantic prepare history. Never supplies execution credentials."""
from collections import Counter
import hashlib
import json
import re

from mcp_tools.retail_domain import canonical_args as normalize


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def semantic_op_fingerprint(client_user_id, conv_id, bound_user_id, kind, target_key,
                            canonical_args, state_version):
    args = normalize(kind, canonical_args)
    target = args.get("order_id", target_key)
    return digest(dict(scope=[client_user_id, conv_id, bound_user_id or ""],
                       goal_scope=[kind, target], kind=kind, target=target, args=args,
                       state_version=state_version))


def action_fp(row, writes):
    return semantic_op_fingerprint(row["client_user_id"], row["conv_id"], row["retail_user_id"],
                                   row["kind"], row["target_key"], json.loads(row["args_json"]),
                                   [row["retail_user_id"], writes, row["base_fingerprint"]])


def is_write(event):
    return event["event_type"].endswith("_executed") or event["event_type"] == "return_requested"


def assess_turn_progress(events, identity=False, updates=()):
    if any(map(is_write, events)):
        return "write"
    if identity:
        return "identity"
    if updates:
        return "information"
    return ""


_ORDER_ID_RE = re.compile(r"#?w\d{7}", re.IGNORECASE)

# Explicit stop/abort/change/keep-original-order signals always veto same-fp recovery.
_KEEP_ORIGINAL_ORDER_RE = re.compile(
    r"\bkeep\s+(?:my|the|our)?\s*(?:original|current|existing)\s+(?:order|orders|item|items|purchase)\b|"
    r"(?:保留|保持|维持|留着)原(?:订单|商品)"
)
_NEGATED_ACTION_RE = re.compile(
    r"\b(?:do\s+not|don'?t|does\s+not|doesn'?t|did\s+not|didn'?t|will\s+not|won'?t|"
    r"would\s+not|wouldn'?t|cannot|can'?t|should\s+not|shouldn'?t|never|no\s+longer|not)\b"
    r"[^.!?;,]{0,40}\b(?:re-?prepare|prepare|proceed|continue|keep|accept|use|pick|choose|go\s+ahead|option|choice)\b|"
    r"(?:^|[.!?;,]\s*)no\b(?:\s*,|\s+thanks|\s+thank\s+you|\s+(?:prepare|proceed|option|keep)\b)|"
    r"(?:不要|别|不用|不再|先不|暂不|不打算|不想|不愿意|不接受|不保留|不准备|不继续|不行|算了)"
)
_REJECT_OR_CHANGE_RE = re.compile(
    r"\b(?:never\s+mind|forget\s+it|stop|cancel|abort|decline|refuse|transfer|human|"
    r"only\s+proceed\s+if|instead\s+of|must\s+be|"
    r"(?:change|modify|edit)\s+(?:the\s+|my\s+)?(?:terms|details?|method|payment|items?|address|option)|"
    r"different\s+(?:item|items|address|payment|method|option|terms)|"
    r"only\s+(?:return|exchange|cancel))\b|"
    r"停止|取消|先不办|转人工|必须退到|改成|换个|换一种|修改(?:条件|参数|方案|地址|商品|支付)|只退"
)

# Positive recovery signals (only evaluated when no veto matches).
_ACCEPT_TERMS_RE = re.compile(
    r"\b(?:got\s+it|i\s+understand|understood|makes\s+sense|thanks\s+for\s+explaining|thank\s+you\s+for\s+clarifying|"
    r"i\s+accept|(?:accept|keep|proceed\s+with|continue\s+with|go\s+ahead\s+with|fine\s+with|under)\s+"
    r"(?:these|the|those|the\s+same|same|current|listed)\s+(?:terms|details|conditions?|proposal)|"
    r"as\s+(?:explained|listed|shown))\b|"
    r"明白|理解了|(?:接受|保留|沿用|按)(?:这些|这个|当前|上述|原定)?(?:条款|条件|方案|详情)"
)
_REPREPARE_RE = re.compile(
    r"\b(?:re-?prepare|prepare\s+(?:it|this|that|the\s+\w+)\s+(?:again|under\s+(?:these|the|same)\s+terms))\b|"
    r"重新准备|再准备一次"
)

# Structured numbered option parsing (multi-line AND inline same-line).
_OPT_MARKER_RE = re.compile(
    r"(?:^|(?<=[\s;；。\.!?！？]))"
    r"(?:[-*•]\s*)?(?:\*\*)?"
    r"(?:(?:option|choice|选项)\s*)?([1-9])"
    r"(?:\*\*)?\s*(?:\.\s+|[\)\:\-、]\s*)",
    re.IGNORECASE,
)
_OPTION_PICK_RE = re.compile(
    r"(?:^|\b)(?:option|choice)\s*#?\s*([1-9])\b|^\s*#?([1-9])(?:\s*[\.\)\:\-]|$)|(?:选项|第)\s*([1-9])\s*(?:个|项)?"
)
_OPT_VETO_RE = re.compile(
    r"\b(?:stop|cancel|abort|decline|refuse|change|modify|edit|different|another|transfer|human)\b|"
    r"停止|取消|修改|更改|转人工"
)
_OPT_ALLOW_RE = re.compile(
    r"\b(?:re-?prepare|prepare\s+(?:it|this|that|the\s+\w+)\s+again|"
    r"(?:keep|accept|proceed\s+with|continue\s+with|use)\s+(?:these|the|those|the\s+same|same|current|listed)\s+"
    r"(?:terms|details|conditions?|proposal)|as\s+(?:listed|shown|explained))\b|"
    r"重新准备|再准备|(?:保留|接受|沿用|按)(?:这些|这个|当前|上述|原定)?(?:条款|条件|方案|详情)|"
    r"继续(?:当前|原定|这个)?(?:方案|办理|申请)"
)


def _goal_ids(goals) -> list:
    ids = []
    for g in goals or ():
        gid = g.get("id") if isinstance(g, dict) else g
        if gid is not None and str(gid).strip():
            ids.append(str(gid).strip())
    return ids


def _goal_order_ids(goals) -> set:
    orders = set()
    for g in goals or ():
        if isinstance(g, dict):
            oid = g.get("order_id") or g.get("target_order_id")
            if oid:
                orders.add(str(oid).lstrip("#").casefold())
    return orders


def _has_user_veto(text: str) -> bool:
    return bool(
        _KEEP_ORIGINAL_ORDER_RE.search(text)
        or _NEGATED_ACTION_RE.search(text)
        or _REJECT_OR_CHANGE_RE.search(text)
    )


def _extract_assistant_options(last_assistant: str) -> dict:
    """Parse numbered options across both multi-line and inline same-line clarification text."""
    options = {}
    if not last_assistant:
        return options
    normalized = " ".join(str(last_assistant).casefold().split())
    if not normalized:
        return options
    matches = list(_OPT_MARKER_RE.finditer(normalized))
    for idx, m in enumerate(matches):
        num = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(normalized)
        desc = normalized[start:end].strip()
        if num in options and options[num] != desc:
            # Duplicate conflicting option number -> mark ambiguous.
            options[num] = ""
        else:
            options[num] = desc
    return options


def _option_allows_recovery(desc: str) -> bool:
    """Return True only when an option clearly means keep proposed terms / re-prepare."""
    if not desc:
        return False
    if _KEEP_ORIGINAL_ORDER_RE.search(desc) or _NEGATED_ACTION_RE.search(desc) or _OPT_VETO_RE.search(desc):
        return False
    return bool(_OPT_ALLOW_RE.search(desc))


def _evaluate_option_pick(text: str, last_assistant: str):
    """Return True (safe recovery option), False (vetoed/ambiguous option), or None (no option picked)."""
    picks = []
    for m in _OPTION_PICK_RE.finditer(text):
        choice = next((g for g in m.groups() if g), "")
        if choice and choice not in picks:
            picks.append(choice)
    if not picks:
        return None
    if len(picks) > 1:
        # Multiple distinct options mentioned (e.g. "Option 1 or Option 2") -> stay conservatively in clarify.
        return False
    options = _extract_assistant_options(last_assistant)
    desc = options.get(picks[0], "")
    return _option_allows_recovery(desc)


class LivelockDetector:
    def __init__(self, window_size=8, repeat_prepare_clarify_threshold=2, max_clarify_turns=2,
                 recovery_budget=1, no_progress_limit=3):
        self.size = max(1, window_size)
        self.threshold = repeat_prepare_clarify_threshold
        self.limit = max_clarify_turns
        self.budget = recovery_budget
        self.stall = no_progress_limit

    def begin_turn(self, state, message, *, last_assistant="", active_goals=None):
        if state.get("phase") == "safe_close_and_handoff":
            state.clear()  # caller already filtered repeats
        text = " ".join(str(message or "").casefold().split())
        eligible = bool(
            state.get("phase") == "clarify"
            and state.get("fp")
            and state.get("budget")
            and digest(text) != state.get("message")
        )
        if eligible and active_goals is not None:
            current_ids = _goal_ids(active_goals)
            clarify_goals = state.get("clarify_goals") or []
            if not current_ids:
                eligible = False
            elif clarify_goals and set(current_ids).isdisjoint(clarify_goals):
                eligible = False
            else:
                goal_orders = _goal_order_ids(active_goals)
                msg_orders = {m.group(0).lstrip("#").casefold() for m in _ORDER_ID_RE.finditer(text)}
                if goal_orders and msg_orders and msg_orders.isdisjoint(goal_orders):
                    eligible = False
        recover = False
        if eligible and not _has_user_veto(text):
            option_verdict = _evaluate_option_pick(text, last_assistant)
            if option_verdict is True:
                recover = True
            elif option_verdict is None:
                recover = bool(_ACCEPT_TERMS_RE.search(text) or _REPREPARE_RE.search(text))
            # option_verdict is False -> explicit vetoed or unverified/ambiguous option: stay in clarify.
        state["recover"] = recover
        state["message"] = digest(text)

    def check_prepare_allowed(self, state, fp, state_version):
        # Version includes the target base. Distinct orders can legitimately alternate.
        version = digest(state_version)
        if state.get("recover") and fp == state.get("fp"):
            return None
        if state.get("counts", {}).get(fp, 0) >= self.threshold:
            return "same_op_repeat_livelock"
        seq = [x if v in (None, version) else None for row in state.get("window", [])
               for x, v in zip(row["prepared"], row["versions"])]
        for period in (2, 3):
            if (len(seq) >= period and seq[-period] == fp and None not in seq[-period:]
                    and len(set(seq[-period:])) == period):
                return "oscillation_livelock"
        return None

    def evaluate_turn(self, state, turn, *, prepared=(), versions=(), cancelled=(), active=(), progress="",
                      blocked=None, writes=0, goals=(), stalled=0, approved=False):
        if state.get("turn", -1) >= turn:
            return state["phase"]
        if progress:
            state.clear()
            blocked = None
        window = state.setdefault("window", [])
        phase = state.get("phase", "normal")
        fp = state.get("fp")
        if prepared and fp not in prepared:
            phase = "normal"
        if phase == "bounded_recovery" and fp in cancelled and not prepared:
            phase = "safe_close_and_handoff"
        elif state.get("recover") and fp in prepared:
            phase = "bounded_recovery"
            state["budget"] -= 1
        elif blocked and phase == "normal":
            phase = "clarify"
            state.update(fp=blocked[0], reason=blocked[1], age=0, budget=self.budget)
            gids = _goal_ids(goals)
            if gids:
                state["clarify_goals"] = gids
        elif phase == "clarify" and not approved:
            state["age"] += 1
            if state["age"] >= self.limit:
                phase = "safe_close_and_handoff"
        elif stalled >= self.stall and not approved:
            phase = "safe_close_and_handoff"
            state["reason"] = "stalled_no_progress"
        if phase == "normal":
            for key in ("reason", "fp", "age", "budget", "clarify_goals"):
                state.pop(key, None)
        state.update(turn=turn, phase=phase, recover=False)
        # A fixed per-turn tool budget bounds each row independently of W.
        window.append(dict(turn=turn, prepared=list(prepared)[-20:], cancelled=list(cancelled)[-20:],
                           versions=[digest(v) for v in versions][-20:] or [None]*min(len(prepared), 20),
                           active=list(active)[-20:], writes=writes, goals=digest(goals),
                           phase=phase, message=state.get("message")))
        del window[:-self.size]
        counts = Counter()
        for row in window:
            for key in row["prepared"]:
                counts[key] = counts.pop(key, 0) + 1
        state["counts"] = dict(list(counts.items())[-2*self.size:])
        return phase
