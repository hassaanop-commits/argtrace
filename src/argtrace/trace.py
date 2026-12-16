"""Format-neutral representation of an agent trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Event kinds that can act as a source for a later tool-call argument.
SYSTEM = "system"
USER = "user"
ASSISTANT = "assistant"  # the agent's own natural-language text
TOOL_RESULT = "tool_result"


@dataclass
class ToolCall:
    """One tool invocation emitted by the agent."""

    index: int  # position in Trace.events
    name: str
    arguments: Any
    call_id: str | None = None
    error: bool | None = None  # filled in from the matching tool result
    result_index: int | None = None


@dataclass
class Event:
    """A message-level event: text from a role, or a tool call."""

    index: int
    kind: str  # SYSTEM | USER | ASSISTANT | TOOL_RESULT | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    tool_name: str | None = None  # for TOOL_RESULT
    call_id: str | None = None  # for TOOL_RESULT
    error: bool = False  # for TOOL_RESULT


@dataclass
class Trace:
    trace_id: str
    events: list[Event] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    # -- construction helpers -------------------------------------------------
    def add_text(self, kind: str, text: str) -> None:
        if text:
            self.events.append(Event(len(self.events), kind, text=text))

    def add_call(self, name: str, arguments: Any, call_id: str | None = None) -> ToolCall:
        ev = Event(len(self.events), "tool_call")
        call = ToolCall(ev.index, name, arguments, call_id)
        ev.call = call
        self.events.append(ev)
        return call

    def add_result(self, text: str, call_id: str | None = None, error: bool = False,
                   tool_name: str | None = None) -> None:
        ev = Event(len(self.events), TOOL_RESULT, text=text, call_id=call_id,
                   error=error, tool_name=tool_name)
        self.events.append(ev)
        call = self._match_call(call_id)
        if call is not None:
            call.error = error
            call.result_index = ev.index
            if ev.tool_name is None:
                ev.tool_name = call.name

    def _match_call(self, call_id: str | None) -> ToolCall | None:
        calls = [e.call for e in self.events if e.call is not None]
        if call_id is not None:
            for c in reversed(calls):
                if c.call_id == call_id and c.result_index is None:
                    return c
        # Fall back to the oldest call still waiting for a result.
        for c in calls:
            if c.result_index is None:
                return c
        return None

    @property
    def calls(self) -> list[ToolCall]:
        return [e.call for e in self.events if e.call is not None]
