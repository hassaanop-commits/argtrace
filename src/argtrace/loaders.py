"""Load agent traces from common message formats.

Supported shapes (detected per message, so mixed logs work):

* OpenAI Chat Completions: ``tool_calls[].function.{name,arguments}`` on
  assistant messages, ``role: "tool"`` results with ``tool_call_id``; legacy
  ``function_call`` / ``role: "function"``.
* Anthropic Messages: ``tool_use`` and ``tool_result`` content blocks
  (``is_error`` honoured), top-level ``system``.
* tau2-bench results files: ``{"simulations": [...]}`` with
  ``tool_calls[].{name,arguments}`` and ``role: "tool"`` results carrying
  ``error``.

Containers: a JSON object with ``simulations`` or ``messages``, a JSON list of
messages or of trace objects, or JSONL with one trace (or message list) per
line.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from .trace import ASSISTANT, SYSTEM, TOOL_RESULT, USER, Trace

DEFAULT_ERROR_RE = re.compile(r"^\s*(error\b|exception\b|traceback\b|\{\s*\"error\")", re.I)


def _text_of(content: Any) -> str:
    """Flatten message content (string, parts list, dict) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                if p.get("type") in ("tool_use", "tool_result"):
                    continue
                if "text" in p and isinstance(p["text"], str):
                    parts.append(p["text"])
                elif "content" in p:
                    parts.append(_text_of(p["content"]))
        return "\n".join(x for x in parts if x)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _parse_args(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (ValueError, TypeError):
            return raw
    return raw


def parse_messages(messages: list[dict], trace_id: str, system: Any = None,
                   error_re: re.Pattern = DEFAULT_ERROR_RE,
                   meta: dict | None = None) -> Trace:
    tr = Trace(trace_id, meta=dict(meta or {}))
    if system:
        tr.add_text(SYSTEM, _text_of(system))
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = m.get("content")
        if role in ("system", "developer"):
            tr.add_text(SYSTEM, _text_of(content))
            continue

        if role == "user":
            # Anthropic: tool results arrive inside user turns.
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_result":
                        tr.add_result(_text_of(b.get("content")), b.get("tool_use_id"),
                                      bool(b.get("is_error", False)))
            # tau2 user-simulator tool calls (telecom) are not agent calls.
            tr.add_text(USER, _text_of(content))
            continue

        if role in ("tool", "function"):
            text = _text_of(content)
            if m.get("requestor") == "user":  # tau2: result shown to the user side
                tr.add_text(USER, text)
                continue
            if "error" in m and isinstance(m["error"], bool):
                err = m["error"]
            elif "is_error" in m:
                err = bool(m["is_error"])
            else:
                err = bool(error_re.search(text))
            tr.add_result(text, m.get("tool_call_id") or m.get("id"), err, m.get("name"))
            continue

        if role == "assistant":
            tr.add_text(ASSISTANT, _text_of(content))
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        tr.add_call(b.get("name", "?"), b.get("input", {}), b.get("id"))
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                if tc.get("requestor") == "user":
                    continue
                fn = tc.get("function")
                if isinstance(fn, dict):
                    tr.add_call(fn.get("name", "?"), _parse_args(fn.get("arguments")), tc.get("id"))
                else:
                    tr.add_call(tc.get("name", "?"), _parse_args(tc.get("arguments")), tc.get("id"))
            fc = m.get("function_call")
            if isinstance(fc, dict) and fc.get("name"):
                tr.add_call(fc["name"], _parse_args(fc.get("arguments")), None)
    return tr


def _trace_from_obj(obj: Any, default_id: str, error_re: re.Pattern) -> Trace | None:
    if isinstance(obj, list):
        return parse_messages(obj, default_id, error_re=error_re)
    if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list):
        return None
    tid = obj.get("trace_id") or obj.get("id")
    meta: dict[str, Any] = {}
    if "task_id" in obj:
        meta["task_id"] = obj["task_id"]
        tid = f"task{obj['task_id']}" + (f"-t{obj['trial']}" if "trial" in obj else "")
    reward = (obj.get("reward_info") or {}).get("reward") if isinstance(obj.get("reward_info"), dict) else obj.get("reward")
    if reward is not None:
        meta["reward"] = reward
    for k in ("model", "label"):
        if k in obj:
            meta[k] = obj[k]
    return parse_messages(obj["messages"], str(tid or default_id), obj.get("system"),
                          error_re, meta)


def load_traces(path: str | Path, error_re: re.Pattern = DEFAULT_ERROR_RE) -> list[Trace]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    stem = path.stem
    try:
        data = json.loads(text)
    except ValueError:
        data = None

    if data is None:  # JSONL
        traces = []
        for i, line in enumerate(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            tr = _trace_from_obj(json.loads(line), f"{stem}:{i + 1}", error_re)
            if tr is not None:
                traces.append(tr)
        return traces

    return list(_traces_from_data(data, stem, error_re))


def _traces_from_data(data: Any, stem: str, error_re: re.Pattern) -> Iterable[Trace]:
    if isinstance(data, dict) and isinstance(data.get("simulations"), list):
        for i, sim in enumerate(data["simulations"]):
            tr = _trace_from_obj(sim, f"{stem}:{i}", error_re)
            if tr is not None:
                yield tr
        return
    if isinstance(data, dict):
        tr = _trace_from_obj(data, stem, error_re)
        if tr is not None:
            yield tr
        return
    if isinstance(data, list):
        if data and all(isinstance(x, dict) and "role" in x for x in data):
            yield parse_messages(data, stem, error_re=error_re)
            return
        for i, item in enumerate(data):
            tr = _trace_from_obj(item, f"{stem}:{i}", error_re)
            if tr is not None:
                yield tr
