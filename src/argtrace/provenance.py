"""Assign a provenance label to every checkable tool-call argument."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .trace import ASSISTANT, SYSTEM, TOOL_RESULT, USER, ToolCall, Trace
from .values import CHECKABLE, Matcher, expression_operands, flatten, key_of, kind_of, numbers_in

# Labels, from best to worst evidence.
OBSERVED = "observed"      # verbatim in an earlier successful tool result
ACCEPTED = "accepted"      # passed to an earlier call that succeeded
COMPUTED = "computed"      # sum/difference of two numbers from tool results
USER_STATED = "user"       # only the user said it
SYSTEM_STATED = "system"   # only the system/developer prompt contains it
REJECTED = "rejected"      # exact retry: same tool, same arguments already returned an error
SELF = "self"              # only the agent's own earlier prose contains it
FABRICATED = "fabricated"  # no earlier source anywhere in the trace

LABELS = [OBSERVED, ACCEPTED, COMPUTED, USER_STATED, SYSTEM_STATED, REJECTED, SELF, FABRICATED]
GROUNDED = {OBSERVED, ACCEPTED, COMPUTED}
UNVERIFIED = {USER_STATED, SYSTEM_STATED}
UNGROUNDED = {REJECTED, SELF, FABRICATED}
SEVERITY = {lab: i for i, lab in enumerate(LABELS)}


@dataclass
class ArgFinding:
    trace_id: str
    call_index: int
    tool: str
    path: str
    value: Any
    kind: str
    label: str
    match: str | None = None  # exact | normalized | arithmetic
    source_index: int | None = None
    source_tool: str | None = None
    call_error: bool | None = None

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class CallFinding:
    trace_id: str
    call_index: int
    tool: str
    error: bool | None
    args: list[ArgFinding] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)

    @property
    def worst(self) -> str | None:
        if not self.args:
            return None
        return max((a.label for a in self.args), key=SEVERITY.__getitem__)


@dataclass
class Options:
    max_words: int = 3
    min_number: float = 100.0
    tolerance: float = 0.005
    arithmetic: bool = True
    max_numbers: int = 300
    check_keys: re.Pattern | None = None  # always check these keys
    skip_keys: re.Pattern | None = None   # never check these keys
    skip_tools: re.Pattern | None = None  # e.g. transfer_to_human_agents
    context: str = ""  # extra system text, e.g. an agent policy missing from the logs
    check_dates: bool = False  # dates/times are usually resolved, not copied


def _call_text(call: ToolCall) -> str:
    try:
        return json.dumps(call.arguments, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(call.arguments)


def _arith(target: float, nums: list[float], tol: float) -> bool:
    seen = sorted(set(nums))
    for i, a in enumerate(seen):
        for b in seen[i:]:
            if abs(a + b - target) <= tol or abs(abs(a - b) - target) <= tol:
                return True
    return False


def audit_trace(trace: Trace, opts: Options | None = None) -> list[CallFinding]:
    opts = opts or Options()
    out: list[CallFinding] = []
    events = trace.events
    for ev in events:
        call = ev.call
        if call is None:
            continue
        if opts.skip_tools and opts.skip_tools.search(call.name):
            continue
        cf = CallFinding(trace.trace_id, call.index, call.name, call.error)
        prior = events[: call.index]
        prior_calls = [e.call for e in prior if e.call is not None
                       and e.call.result_index is not None and e.call.result_index < call.index]
        for leaf in flatten(call.arguments):
            key = key_of(leaf.path)
            if opts.skip_keys and opts.skip_keys.search(key):
                cf.skipped["skipped_key"] = cf.skipped.get("skipped_key", 0) + 1
                continue
            kind = kind_of(leaf.value, opts.max_words, opts.min_number)
            if kind == "datetime" and opts.check_dates:
                kind = "identifier"
            if kind == "expression":
                f = _label_expression(trace, leaf.path, leaf.value, call, prior, prior_calls, opts)
                if f is None:
                    cf.skipped["trivial_expression"] = cf.skipped.get("trivial_expression", 0) + 1
                else:
                    cf.args.append(f)
                continue
            if kind not in CHECKABLE:
                forced = opts.check_keys and opts.check_keys.search(key)
                if not forced or kind in ("empty", "null", "boolean"):
                    cf.skipped[kind] = cf.skipped.get(kind, 0) + 1
                    continue
                kind = "identifier"
            cf.args.append(_label(trace, leaf.path, leaf.value, kind, call, prior,
                                  prior_calls, opts))
        out.append(cf)
    return out


def _label(trace, path, value, kind, call, prior, prior_calls, opts) -> ArgFinding:
    m = Matcher(value, kind, opts.tolerance)
    f = ArgFinding(trace.trace_id, call.index, call.name, path, value, kind, FABRICATED,
                   call_error=call.error)

    def hit(label, match, src=None, tool=None):
        f.label, f.match, f.source_index, f.source_tool = label, match, src, tool
        return f

    for c in reversed(prior_calls):
        if c.error and c.name == call.name and c.arguments == call.arguments:
            return hit(REJECTED, "exact", c.index, c.name)
    for e in reversed(prior):  # most recent evidence first
        if e.kind == TOOL_RESULT and not e.error:
            r = m.find(e.text)
            if r:
                return hit(OBSERVED, r, e.index, e.tool_name)
    for c in reversed(prior_calls):
        if c.error is False:
            r = m.find(_call_text(c))
            if r:
                return hit(ACCEPTED, r, c.index, c.name)
    for kind_, label in ((USER, USER_STATED), (SYSTEM, SYSTEM_STATED)):
        for e in reversed(prior):
            if e.kind == kind_:
                r = m.find(e.text)
                if r:
                    return hit(label, r, e.index)
        if label == SYSTEM_STATED and opts.context:
            r = m.find(opts.context)
            if r:
                return hit(SYSTEM_STATED, r, None, "context")
    if opts.arithmetic and m.num is not None:
        nums: list[float] = []
        for e in reversed(prior):
            if e.kind == TOOL_RESULT and not e.error:
                nums.extend(numbers_in(e.text))
            if len(nums) >= opts.max_numbers:
                break
        if _arith(m.num, nums[: opts.max_numbers], opts.tolerance):
            return hit(COMPUTED, "arithmetic")
    for e in reversed(prior):
        if e.kind == ASSISTANT:
            r = m.find(e.text)
            if r:
                return hit(SELF, r, e.index)
    return f


def _label_expression(trace, path, value, call, prior, prior_calls, opts):
    """Label an arithmetic expression by its worst significant operand."""
    worst = None
    for x in expression_operands(str(value)):
        if x.is_integer() and abs(x) < opts.min_number:
            continue  # small constants such as "* 2" or "/ 100"
        f = _label(trace, path, x, "number", call, prior, prior_calls, opts)
        if worst is None or SEVERITY[f.label] > SEVERITY[worst.label]:
            worst = f
    if worst is None:
        return None
    worst.value, worst.kind = value, "expression"
    return worst


def audit(traces: list[Trace], opts: Options | None = None) -> list[CallFinding]:
    out: list[CallFinding] = []
    for t in traces:
        out.extend(audit_trace(t, opts))
    return out
