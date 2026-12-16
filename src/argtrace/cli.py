"""Command-line interface: ``argtrace audit`` and ``argtrace explain``."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import __version__
from .loaders import DEFAULT_ERROR_RE, load_traces
from .provenance import LABELS, Options, audit, audit_trace
from .report import render_markdown, render_text, summarize


def _opts(a: argparse.Namespace) -> Options:
    return Options(
        max_words=a.max_words,
        min_number=a.min_number,
        tolerance=a.tolerance,
        arithmetic=not a.no_arithmetic,
        check_keys=re.compile(a.check_keys) if a.check_keys else None,
        skip_keys=re.compile(a.skip_keys) if a.skip_keys else None,
        skip_tools=re.compile(a.skip_tools) if a.skip_tools else None,
        check_dates=a.check_dates,
        context="\n".join(Path(f).read_text(encoding="utf-8") for f in (a.context_file or [])),
    )


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-words", type=int, default=3,
                   help="strings with more words are treated as free text (default 3)")
    p.add_argument("--min-number", type=float, default=100.0,
                   help="integers below this are not checked (default 100)")
    p.add_argument("--tolerance", type=float, default=0.005, help="numeric match tolerance")
    p.add_argument("--no-arithmetic", action="store_true",
                   help="do not accept sums/differences of observed numbers")
    p.add_argument("--check-keys", metavar="REGEX", help="always check argument keys matching REGEX")
    p.add_argument("--skip-keys", metavar="REGEX", help="never check argument keys matching REGEX")
    p.add_argument("--skip-tools", metavar="REGEX", help="ignore calls to tools matching REGEX")
    p.add_argument("--context-file", metavar="PATH", action="append",
                   help="text the agent saw but the log omits (system prompt, policy); counts as 'system'")
    p.add_argument("--check-dates", action="store_true",
                   help="also check ISO dates and times (off: they are usually resolved, not copied)")
    p.add_argument("--error-regex", metavar="REGEX",
                   help="tool result text that marks an error when the format has no error flag")


def _load(path: str, a: argparse.Namespace):
    err = re.compile(a.error_regex, re.I) if a.error_regex else DEFAULT_ERROR_RE
    return load_traces(path, err)


def cmd_audit(a: argparse.Namespace) -> int:
    opts = _opts(a)
    summaries = []
    for path in a.files:
        traces = _load(path, a)
        summaries.append(summarize(Path(path).stem if not a.names else a.names.pop(0),
                                   traces, audit(traces, opts), a.examples))
    if a.json:
        payload = {"version": __version__, "inputs": [s.to_dict() for s in summaries]}
        Path(a.json).write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    out = render_markdown(summaries) if a.markdown else render_text(summaries)
    sys.stdout.write(out)
    if a.fail_on:
        bad = {x.strip() for x in a.fail_on.split(",") if x.strip()}
        unknown = bad - set(LABELS)
        if unknown:
            print(f"unknown label(s) for --fail-on: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        hits = sum(s.labels[k] for s in summaries for k in bad)
        if hits:
            print(f"argtrace: {hits} argument(s) labelled {', '.join(sorted(bad))}", file=sys.stderr)
            return 1
    return 0


def cmd_explain(a: argparse.Namespace) -> int:
    traces = _load(a.file, a)
    pick = [t for t in traces if a.trace is None or t.trace_id == a.trace]
    if not pick:
        print(f"no trace {a.trace!r}; available: {', '.join(t.trace_id for t in traces[:20])}",
              file=sys.stderr)
        return 2
    opts = _opts(a)
    for t in pick[: a.limit]:
        print(f"== {t.trace_id}" + (f"  reward={t.meta['reward']}" if "reward" in t.meta else ""))
        for cf in audit_trace(t, opts):
            status = {True: "ERROR", False: "ok", None: "no result"}[cf.error]
            print(f"  #{cf.call_index} {cf.tool} -> {status}")
            for f in cf.args:
                src = f" <- event {f.source_index}" if f.source_index is not None else ""
                if f.source_tool:
                    src += f" ({f.source_tool})"
                match = f", {f.match}" if f.match and f.match != "exact" else ""
                print(f"      {f.label:<10} {f.path} = {f.value!r}{src}{match}")
            if cf.skipped:
                print("      not checked: " + ", ".join(f"{k} {v}" for k, v in sorted(cf.skipped.items())))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="argtrace",
                                 description="Trace where every tool-call argument in an agent log came from.")
    ap.add_argument("--version", action="version", version=f"argtrace {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("audit", help="summarise argument provenance for one or more trace files")
    p.add_argument("files", nargs="+")
    p.add_argument("--names", nargs="+", help="display names for the input files, in order")
    p.add_argument("--markdown", action="store_true", help="print a Markdown comparison table")
    p.add_argument("--json", metavar="PATH", help="write the full report as JSON")
    p.add_argument("--examples", type=int, default=5, help="ungrounded examples to show per input")
    p.add_argument("--fail-on", metavar="LABELS",
                   help="exit 1 if any argument has one of these labels, e.g. fabricated,self")
    _common(p)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("explain", help="show the label and source of every argument in a trace")
    p.add_argument("file")
    p.add_argument("--trace", help="trace id (default: all traces, up to --limit)")
    p.add_argument("--limit", type=int, default=3)
    _common(p)
    p.set_defaults(func=cmd_explain)

    a = ap.parse_args(argv)
    if getattr(a, "names", None) and len(a.names) != len(a.files):
        ap.error("--names needs one name per input file")
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
