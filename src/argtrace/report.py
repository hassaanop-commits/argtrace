"""Aggregate findings and render them as text, Markdown or JSON."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .provenance import (FABRICATED, GROUNDED, LABELS, SELF, UNGROUNDED, UNVERIFIED,
                         CallFinding)
from .trace import Trace
from .values import key_of


def _group(label: str | None) -> str:
    if label is None:
        return "unchecked"
    if label in GROUNDED:
        return "grounded"
    if label in UNVERIFIED:
        return "unverified"
    return "ungrounded"


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


@dataclass
class Summary:
    name: str
    traces: int = 0
    calls: int = 0
    calls_checked: int = 0
    args_checked: int = 0
    labels: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    calls_by_group: Counter = field(default_factory=Counter)
    errors_by_group: Counter = field(default_factory=Counter)
    calls_by_worst: Counter = field(default_factory=Counter)
    errors_by_worst: Counter = field(default_factory=Counter)
    traces_ungrounded: int = 0
    reward_with: list = field(default_factory=list)
    reward_without: list = field(default_factory=list)
    hotspots: Counter = field(default_factory=Counter)
    examples: list = field(default_factory=list)
    invented: list = field(default_factory=list)

    def to_dict(self) -> dict:
        def pct(c: Counter, total: int) -> dict:
            return {k: {"n": c.get(k, 0), "share": _rate(c.get(k, 0), total)} for k in LABELS}

        groups = ("grounded", "unverified", "ungrounded")
        d = {
            "name": self.name,
            "traces": self.traces,
            "calls": self.calls,
            "calls_checked": self.calls_checked,
            "args_checked": self.args_checked,
            "labels": pct(self.labels, self.args_checked),
            "skipped": dict(self.skipped),
            "ungrounded_arg_share": _rate(sum(self.labels[k] for k in UNGROUNDED), self.args_checked),
            "calls_with_ungrounded": self.calls_by_group["ungrounded"],
            "call_error_rate": {
                g: {"calls": self.calls_by_group[g], "errors": self.errors_by_group[g],
                    "rate": _rate(self.errors_by_group[g], self.calls_by_group[g])}
                for g in groups},
            "call_error_rate_by_worst_label": {
                k: {"calls": self.calls_by_worst[k], "errors": self.errors_by_worst[k],
                    "rate": _rate(self.errors_by_worst[k], self.calls_by_worst[k])}
                for k in LABELS if self.calls_by_worst[k]},
            "traces_with_ungrounded": self.traces_ungrounded,
            "hotspots": [{"tool": t, "key": k, "n": n} for (t, k), n in self.hotspots.most_common(10)],
            "invented_values": self.invented,
            "examples": self.examples,
        }
        if self.reward_with or self.reward_without:
            d["mean_reward"] = {
                "traces_with_ungrounded": _mean(self.reward_with),
                "traces_without": _mean(self.reward_without),
            }
        return d


def _mean(xs: list) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _value_key(value) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.12g}"
    return str(value).strip().lstrip("#").casefold()


def group_invented(findings: list[CallFinding]) -> list[dict]:
    """Group ungrounded arguments by value within each trace, most reused first.

    Only values labelled ``self`` or ``fabricated`` at least once are kept: an exact
    retry is ``rejected`` even when its value was observed or came from the user.
    """
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for cf in findings:
        seen = set()
        for a in cf.args:
            key = _value_key(a.value)
            if a.label in UNGROUNDED:
                groups[(cf.trace_id, key)].append((cf, a, key not in seen))
                seen.add(key)
    out = []
    for (trace_id, _), hits in groups.items():
        labels = Counter(a.label for _, a, _ in hits)
        if not (labels[SELF] or labels[FABRICATED]):
            continue
        calls = [cf for cf, _, first in hits if first]
        out.append({
            "trace_id": trace_id,
            "value": hits[0][1].value,
            "calls": len(calls),
            "errors": sum(cf.error is True for cf in calls),
            "first_call_index": calls[0].call_index,
            "call_indexes": [cf.call_index for cf in calls],
            "args": sorted({f"{a.tool}.{key_of(a.path)}" for _, a, _ in hits}),
            "labels": dict(labels),
        })
    return sorted(out, key=lambda g: -g["calls"])


def summarize(name: str, traces: list[Trace], findings: list[CallFinding],
              max_examples: int = 10) -> Summary:
    s = Summary(name, traces=len(traces), invented=group_invented(findings))
    by_trace: dict[str, list[CallFinding]] = defaultdict(list)
    for cf in findings:
        by_trace[cf.trace_id].append(cf)
        s.calls += 1
        s.skipped.update(cf.skipped)
        worst = cf.worst
        if worst is None:
            continue
        s.calls_checked += 1
        s.args_checked += len(cf.args)
        for a in cf.args:
            s.labels[a.label] += 1
            if a.label in UNGROUNDED:
                s.hotspots[(a.tool, key_of(a.path))] += 1
                if len(s.examples) < max_examples:
                    s.examples.append(a.to_dict())
        g = _group(worst)
        s.calls_by_group[g] += 1
        s.calls_by_worst[worst] += 1
        if cf.error:
            s.errors_by_group[g] += 1
            s.errors_by_worst[worst] += 1
    for t in traces:
        bad = any(cf.worst in UNGROUNDED for cf in by_trace.get(t.trace_id, []))
        s.traces_ungrounded += bad
        r = t.meta.get("reward")
        if isinstance(r, (int, float)):
            (s.reward_with if bad else s.reward_without).append(float(r))
    return s


def _fmt_pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render_text(summaries: list[Summary]) -> str:
    lines: list[str] = []
    for s in summaries:
        d = s.to_dict()
        lines.append(f"== {s.name}")
        lines.append(f"traces {s.traces}  tool calls {s.calls}  calls with checkable args "
                     f"{s.calls_checked}  args checked {s.args_checked}")
        lab = "  ".join(f"{k} {d['labels'][k]['n']} ({_fmt_pct(d['labels'][k]['share'])})"
                        for k in LABELS if d["labels"][k]["n"])
        lines.append(f"labels: {lab or 'none'}")
        for g, v in d["call_error_rate"].items():
            if v["calls"]:
                lines.append(f"  calls whose worst arg is {g:<10} {v['calls']:>5}   "
                             f"error rate {_fmt_pct(v['rate'])}")
        lines.append(f"traces with an ungrounded argument: {s.traces_ungrounded}/{s.traces}")
        if "mean_reward" in d:
            mr = d["mean_reward"]
            fmt = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
            lines.append(f"mean reward: traces with an ungrounded argument "
                         f"{fmt(mr['traces_with_ungrounded'])}, without {fmt(mr['traces_without'])}")
        if d["hotspots"]:
            lines.append("hotspots: " + ", ".join(f"{h['tool']}.{h['key']} ({h['n']})"
                                                  for h in d["hotspots"][:5]))
        if s.invented:
            lines.append(f"invented values: {len(s.invented)} (one root cause each)")
            for g in s.invented[:5]:
                lines.append(f"  {g['value']!r} in {g['trace_id']}: {g['calls']} call(s), "
                             f"{g['errors']} failed, first at #{g['first_call_index']} "
                             f"({', '.join(g['args'])})")
        for ex in s.examples:
            err = {True: "error", False: "ok", None: "no result"}[ex["call_error"]]
            lines.append(f"  [{ex['label']}] {ex['trace_id']} #{ex['call_index']} "
                         f"{ex['tool']}({ex['path']}={ex['value']!r}) -> {err}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown(summaries: list[Summary]) -> str:
    head = ("| input | traces | args checked | observed | accepted | computed | user | system | "
            "rejected | self | fabricated | error rate: grounded | unverified | ungrounded |")
    sep = "|" + "---|" * 14
    rows = [head, sep]
    for s in summaries:
        d = s.to_dict()
        L = d["labels"]
        e = d["call_error_rate"]
        rows.append(
            f"| {s.name} | {s.traces} | {s.args_checked} | "
            + " | ".join(_fmt_pct(L[k]["share"]) for k in
                         ("observed", "accepted", "computed", "user", "system", "rejected", "self",
                          "fabricated"))
            + " | " + " | ".join(
                f"{_fmt_pct(e[g]['rate'])} ({e[g]['errors']}/{e[g]['calls']})"
                for g in ("grounded", "unverified", "ungrounded")) + " |")
    return "\n".join(rows) + "\n"
