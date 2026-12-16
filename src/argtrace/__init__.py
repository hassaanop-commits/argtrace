"""argtrace: provenance audit for tool-call arguments in LLM agent traces."""

__version__ = "0.1.0"

from .loaders import load_traces, parse_messages
from .provenance import (ACCEPTED, COMPUTED, FABRICATED, LABELS, OBSERVED, REJECTED, SELF,
                         SYSTEM_STATED, USER_STATED, Options, audit, audit_trace)
from .report import summarize

__all__ = [
    "load_traces", "parse_messages", "audit", "audit_trace", "summarize", "Options", "LABELS",
    "OBSERVED", "ACCEPTED", "COMPUTED", "USER_STATED", "SYSTEM_STATED", "REJECTED", "SELF",
    "FABRICATED", "__version__",
]
