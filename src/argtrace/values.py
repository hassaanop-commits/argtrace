"""Argument flattening, checkability heuristics and value matching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator

EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://\S+$", re.I)
NUM_TOKEN_RE = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?(?![\w])")
DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?)?$"
    r"|^\d{1,2}:\d{2}(:\d{2})?$")
EXPR_RE = re.compile(r"^[\d\s.,+\-*/()%]+$")
PHONE_RUN_RE = re.compile(r"\+?\(?\d[\d\s().-]{5,}\d")


@dataclass
class Leaf:
    path: str  # e.g. "items[0].item_id"
    value: Any


def flatten(args: Any, prefix: str = "") -> Iterator[Leaf]:
    if isinstance(args, dict):
        for k, v in args.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(args, (list, tuple)):
        for i, v in enumerate(args):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield Leaf(prefix or "<args>", args)


def key_of(path: str) -> str:
    """Last key name of a leaf path, without list indices."""
    last = path.rsplit(".", 1)[-1]
    return re.sub(r"\[\d+\]", "", last)


def kind_of(value: Any, max_words: int = 3, min_number: float = 100.0) -> str:
    """Classify a leaf.

    Returns one of: ``email``, ``url``, ``identifier``, ``phrase``, ``number``
    (checkable), ``expression`` (arithmetic; operands checked one by one) or
    ``datetime``, ``empty``, ``free_text``, ``word``, ``small_number``,
    ``boolean``, ``null`` (not checked).
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            return "number"
        return "number" if abs(value) >= min_number else "small_number"
    s = str(value).strip()
    if not s:
        return "empty"
    if EMAIL_RE.match(s):
        return "email"
    if URL_RE.match(s):
        return "url"
    if DATETIME_RE.match(s):
        return "datetime"
    if EXPR_RE.match(s) and re.search(r"\d\s*[+*/%]\s*\(?\d|\d\s+-\s*\(?\d|\d-\(", s):
        return "expression"
    words = s.split()
    if len(words) > max_words:
        return "free_text"
    if not any(ch.isdigit() for ch in s):
        return "word"
    if len(s.replace(" ", "")) < 3:
        return "small_number" if s.isdigit() else "word"
    if re.fullmatch(r"[-+]?\$?\d[\d,]*(\.\d+)?", s):
        return "number"
    return "identifier" if len(words) == 1 else "phrase"


CHECKABLE = {"email", "url", "identifier", "phrase", "number"}


def expression_operands(s: str) -> list[float]:
    """Numeric operands of an arithmetic expression such as ``'402 + 306'``."""
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]


def _boundary_pattern(s: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", re.I)


def _to_float(s: str) -> float | None:
    s = s.replace("$", "").replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def numbers_in(text: str) -> list[float]:
    out = []
    for m in NUM_TOKEN_RE.finditer(text):
        f = _to_float(m.group(0))
        if f is not None:
            out.append(f)
    return out


class Matcher:
    """Find a value inside a block of text.

    ``find`` returns ``"exact"`` for a verbatim, token-bounded, case-insensitive
    hit, ``"normalized"`` for a hit after light normalisation (leading ``#``,
    digit-only phone comparison, numeric equality with formatting) and
    ``None`` otherwise.
    """

    def __init__(self, value: Any, kind: str, tolerance: float = 0.005):
        self.value = value
        self.kind = kind
        self.tol = tolerance
        s = str(value).strip() if not isinstance(value, float) else repr(value)
        if isinstance(value, float) and value.is_integer():
            s = str(int(value))
        self.s = s
        if kind == "number":
            self.exact = re.compile(r"(?<![A-Za-z0-9])(?<!\d\.)" + re.escape(s) + r"(?!\.?\d)(?![A-Za-z0-9])")
        else:
            self.exact = _boundary_pattern(s)
        stripped = s.lstrip("#")
        self.loose = _boundary_pattern(stripped) if stripped != s and len(stripped) >= 3 else None
        self.digits = re.sub(r"\D", "", s) if kind in ("identifier", "phrase") and re.fullmatch(r"[\d\s().+-]+", s) else ""
        if len(self.digits) < 7:
            self.digits = ""
        self.num = None
        if kind == "number":
            self.num = float(value) if isinstance(value, (int, float)) else _to_float(s)

    def find(self, text: str) -> str | None:
        if not text:
            return None
        if self.exact.search(text):
            return "exact"
        if self.loose is not None and self.loose.search(text):
            return "normalized"
        if self.digits:
            for m in PHONE_RUN_RE.finditer(text):
                if re.sub(r"\D", "", m.group(0)) == self.digits:
                    return "normalized"
        if self.num is not None:
            for f in numbers_in(text):
                if abs(f - self.num) <= self.tol:
                    return "exact" if isinstance(self.value, (int, float)) else "normalized"
        if self.kind == "phrase":
            words = self.s.split()
            if len(words) > 1 and all(_boundary_pattern(w).search(text) for w in words):
                return "normalized"
        return None
