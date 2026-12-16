"""Reproduce the README benchmark on the public tau2-bench results.

Downloads the published trajectories (airline and retail, four agent models,
user simulator gpt-4.1, 4 trials each) and the domain policies at a pinned
tau2-bench commit, runs argtrace on every simulation (policy text supplied as
system context, since the results files do not contain the agent prompt;
the scratch-pad ``calculate`` tool is skipped) and prints a Markdown table plus
examples.

    python scripts/bench_tau2.py [--cache .tau2-cache] [--json bench.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from argtrace import Options, audit, load_traces, summarize  # noqa: E402
from argtrace.report import render_markdown  # noqa: E402

COMMIT = "989d3285ae669e49503324bdb9981bf14fccedeb"
RAW = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{COMMIT}/data/tau2/"
BASE = RAW + "results/final/"
MODELS = {
    "claude-3-7-sonnet": "claude-3-7-sonnet-20250219_{d}_default",
    "gpt-4.1": "gpt-4.1-2025-04-14_{d}_default",
    "gpt-4.1-mini": "gpt-4.1-mini-2025-04-14_{d}_base",
    "o4-mini": "o4-mini-2025-04-16_{d}_default",
}
DOMAINS = ["airline", "retail"]
SUFFIX = "_gpt-4.1-2025-04-14_4trials.json"


def fetch(name: str, cache: Path, base: str = BASE) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / name.replace("/", "_")
    if not dest.exists():
        print(f"downloading {name}", file=sys.stderr)
        urllib.request.urlretrieve(base + name, dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=".tau2-cache")
    ap.add_argument("--json")
    ap.add_argument("--examples", type=int, default=8)
    a = ap.parse_args()
    out = {}
    for d in DOMAINS:
        # The agent's policy is part of its system prompt but not of the results file.
        policy = fetch(f"domains/{d}/policy.md", Path(a.cache), RAW).read_text(encoding="utf-8")
        # `calculate` is a scratch-pad tool: its inputs are the agent's own
        # intermediate arithmetic, not identifiers or amounts sent to the system.
        opts = Options(context=policy, skip_tools=re.compile(r"^calculate$"))
        summaries = []
        for label, pat in MODELS.items():
            path = fetch(pat.format(d=d) + SUFFIX, Path(a.cache))
            traces = load_traces(path)
            s = summarize(f"{d} / {label}", traces, audit(traces, opts), a.examples)
            summaries.append(s)
            out[s.name] = s.to_dict()
        print(f"\n### {d}\n")
        print(render_markdown(summaries))
        for s in summaries:
            dd = s.to_dict()
            print(f"{s.name}: calls {s.calls}, checked calls {s.calls_checked}, "
                  f"traces with ungrounded {s.traces_ungrounded}/{s.traces}, "
                  f"mean reward {dd.get('mean_reward')}, skipped {dict(s.skipped)}")
            print("  by worst label: " + json.dumps(dd["call_error_rate_by_worst_label"]))
            print("  hotspots: " + json.dumps(dd["hotspots"][:6]))
            for ex in s.examples:
                print(f"    [{ex['label']}] {ex['trace_id']} #{ex['call_index']} {ex['tool']}"
                      f"({ex['path']}={ex['value']!r}) error={ex['call_error']}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
