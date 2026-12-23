# argtrace

Trace where every tool-call argument in an LLM agent log came from: observed in a tool result, stated by the user, asserted by the agent itself, or fabricated.

[![CI](https://github.com/hassaanop-commits/argtrace/actions/workflows/ci.yml/badge.svg)](https://github.com/hassaanop-commits/argtrace/actions/workflows/ci.yml)
[![Benchmark](https://github.com/hassaanop-commits/argtrace/actions/workflows/benchmark.yml/badge.svg)](https://github.com/hassaanop-commits/argtrace/actions/workflows/benchmark.yml)

## The problem

Tool-calling agents regularly pass identifiers, amounts and references that nothing in the conversation ever confirmed: an order ID typed from memory, a payment method ID with two digits swapped, a ticket number the agent "opened" in prose but never created. These calls look well-formed, pass schema validation, and fail (or, worse, succeed against the wrong record).

- In tau²-bench retail, *"tool-calling agents evaluated against LLM-simulated users frequently invoke tools with identifiers that no prior tool result ever confirmed"*, and the cause differs by model: copied from the user versus fabricated outright ([Prasad, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/169228)).
- StateMirror finds at least one hallucinated tool call in 43.9% of 4,398 coding-agent trajectories, including resolved ones ([arXiv 2610.32648](https://arxiv.org/pdf/2610.32648)).
- Agent-Diff lists *parameter hallucination* (invented IDs, names, timestamps, URLs not grounded in the trace or user input) as its own error category, judged by an LLM ([arXiv 2602.11224](https://arxiv.org/pdf/2602.11224)).
- AgentLTL expresses grounding as a trace constraint, but over entities in the final answer, not tool arguments ([arXiv 2607.02599](https://arxiv.org/pdf/2607.02599)).

Existing detectors either need model internals (activation probes), an LLM judge, or framework-specific declarations. There was no small, deterministic tool that takes ordinary agent logs and tells you, argument by argument, where each value came from. `argtrace` does that.

## How it works

1. **Load** traces in OpenAI Chat Completions, Anthropic Messages or tau²-bench results format (detected per message; JSON, JSON list or JSONL).
2. **Flatten** each tool call's arguments to leaves and classify them. Identifiers (anything with a digit), emails, URLs, short phrases with digits and non-trivial numbers are checked. Free text, plain words, booleans, small integers and ISO dates/times are counted but not checked. Arithmetic strings such as `"402 + 30.15"` are checked operand by operand.
3. **Search backwards** through everything the agent had seen before the call, with token-boundary matching (`W12345` does not match `W123456`, `829` does not match `829.43`) and light normalisation (leading `#`, phone digits, `1,234.50` = `1234.5`). The first rule that fires assigns the label:

| label | meaning | group |
|---|---|---|
| `rejected` | exact retry: the same tool with the same arguments already returned an error | ungrounded |
| `observed` | appears in an earlier successful tool result | grounded |
| `accepted` | was passed to an earlier call that succeeded | grounded |
| `user` | only the user said it | unverified |
| `system` | only the system prompt (or `--context-file`) contains it | unverified |
| `computed` | sum or difference of two numbers from earlier tool results | grounded |
| `self` | only the agent's own earlier prose contains it | ungrounded |
| `fabricated` | no earlier source anywhere in the trace | ungrounded |

Error results are never treated as evidence. Each call gets the label of its worst argument; the report then compares tool-error rates across grounded, unverified and ungrounded calls, lists the hotspot `tool.key` pairs, and shows examples.

## Results on tau²-bench

`scripts/bench_tau2.py` downloads the published tau²-bench trajectories (commit `989d328`, airline and retail, four agent models, gpt-4.1 user simulator, 4 trials per task), supplies each domain's `policy.md` as system context because the results files do not contain the agent prompt, skips the scratch-pad `calculate` tool, and runs argtrace on all 2,624 simulations. The [Benchmark workflow](https://github.com/hassaanop-commits/argtrace/actions/workflows/benchmark.yml) reproduces it on every push.

Airline:

| input | traces | args checked | observed | accepted | computed | user | system | rejected | self | fabricated | error rate: grounded | unverified | ungrounded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| airline / claude-3-7-sonnet | 200 | 1698 | 85.1% | 0.1% | 0.6% | 12.8% | 0.1% | 1.4% | 0.1% | 0.0% | 2.1% (19/908) | 0.5% (1/218) | 100.0% (7/7) |
| airline / gpt-4.1 | 200 | 1436 | 84.8% | 0.0% | 0.6% | 14.3% | 0.0% | 0.0% | 0.0% | 0.2% | 1.8% (14/769) | 0.0% (0/206) | 66.7% (2/3) |
| airline / gpt-4.1-mini | 200 | 1766 | 84.1% | 0.0% | 1.2% | 12.3% | 0.0% | 1.6% | 0.1% | 0.6% | 5.4% (44/812) | 1.4% (3/217) | 87.5% (14/16) |
| airline / o4-mini | 200 | 1069 | 79.0% | 0.0% | 1.4% | 18.6% | 0.0% | 0.0% | 0.6% | 0.4% | 0.9% (4/468) | 1.0% (2/199) | 50.0% (5/10) |

Retail:

| input | traces | args checked | observed | accepted | computed | user | system | rejected | self | fabricated | error rate: grounded | unverified | ungrounded |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| retail / claude-3-7-sonnet | 456 | 5505 | 89.4% | 0.0% | 0.0% | 10.5% | 0.0% | 0.0% | 0.1% | 0.0% | 1.7% (51/2947) | 9.8% (56/569) | 33.3% (2/6) |
| retail / gpt-4.1 | 456 | 5447 | 89.5% | 0.0% | 0.0% | 10.0% | 0.0% | 0.3% | 0.0% | 0.2% | 2.2% (63/2863) | 8.0% (43/535) | 93.8% (15/16) |
| retail / gpt-4.1-mini | 456 | 5570 | 87.1% | 0.0% | 0.0% | 12.0% | 0.0% | 0.6% | 0.0% | 0.4% | 4.0% (112/2796) | 15.2% (99/652) | 87.1% (27/31) |
| retail / o4-mini | 456 | 4814 | 86.8% | 0.0% | 0.0% | 12.8% | 0.0% | 0.2% | 0.1% | 0.1% | 0.9% (23/2423) | 15.0% (92/612) | 83.3% (15/18) |

Pooled over all eight runs (27,305 checked arguments in 19,254 tool calls):

| calls whose worst argument is | calls | tool errors | error rate |
|---|---|---|---|
| grounded (observed / accepted / computed) | 13,986 | 330 | 2.4% |
| unverified (user / system) | 3,208 | 296 | 9.2% |
| ungrounded (rejected / self / fabricated) | 107 | 87 | 81.3% |

What this shows:

- Ungrounded arguments are rare (at most 2.3% of checked arguments in any run) but most of the calls that carry them fail. They are a cheap, label-free signal to alert on.
- In retail, calls whose worst argument came only from the user fail 8–15% of the time, 3.6–17x the grounded rate. The simulated user misremembers zip codes and emails, which matches the NeurIPS 2026 finding above.
- Real examples it surfaces: gpt-4.1-mini and o4-mini both sending `payment_id='credit_card_7334'` in airline task 37 (no such ID anywhere in the trace; both calls fail), gpt-4.1 using `gift_card_0000000` in retail, and gpt-4.1 calling `get_order_details('#W9502126')` in retail tasks 46 and 47, an ID that appears nowhere earlier in those traces (all four calls fail).
- Mean task reward is lower for traces with an ungrounded argument in 6 of 8 runs, equal in one and higher in one (claude-3-7-sonnet retail, 6 traces). The error-rate gap is consistent; the reward relationship is not, so do not read the label as a task-failure predictor.

## Install

```bash
pip install git+https://github.com/hassaanop-commits/argtrace
```

Python 3.10+, no runtime dependencies.

## Usage

Summarise one or more log files:

```console
$ argtrace audit examples/support_openai.jsonl
== support_openai
traces 4  tool calls 10  calls with checkable args 10  args checked 18
labels: observed 10 (55.6%)  computed 1 (5.6%)  user 4 (22.2%)  rejected 1 (5.6%)  self 1 (5.6%)  fabricated 1 (5.6%)
  calls whose worst arg is grounded       3   error rate 0.0%
  calls whose worst arg is unverified     4   error rate 25.0%
  calls whose worst arg is ungrounded     3   error rate 100.0%
traces with an ungrounded argument: 3/4
hotspots: create_refund.payment_id (1), get_order.order_id (1), escalate_ticket.ticket_id (1)
invented values: 2 (one root cause each)
  'pay_5521970' in fabricated-payment-id: 1 call(s), 1 failed, first at #4 (create_refund.payment_id)
  'TCK-40912' in self-asserted-ticket: 1 call(s), 1 failed, first at #3 (escalate_ticket.ticket_id)
  [fabricated] fabricated-payment-id #4 create_refund(payment_id='pay_5521970') -> error
  [rejected] total-and-retry #4 get_order(order_id='20417') -> error
  [self] self-asserted-ticket #3 escalate_ticket(ticket_id='TCK-40912') -> error
```

`invented values` groups `self` and `fabricated` arguments by value within a trace, so an ID the agent makes up once and then reuses (exact retry, another argument changed, or a different tool) is one entry with a call count. The JSON report lists them all under `invented_values`. The labels and error rates still count every call.

Explain one trace, argument by argument (event numbers index the parsed trace):

```console
$ argtrace explain examples/support_openai.jsonl --trace fabricated-payment-id
== fabricated-payment-id
  #2 get_order -> ok
      user       order_id = 'NW-20417' <- event 1
  #4 create_refund -> ERROR
      observed   order_id = 'NW-20417' <- event 3 (get_order)
      fabricated payment_id = 'pay_5521970'
      observed   sku = 'JKT-0091-M' <- event 3 (get_order)
      observed   amount = 149.0 <- event 3 (get_order)
```

Gate CI on it (exit code 1 when any argument has one of the labels):

```console
$ argtrace audit examples/support_openai.jsonl --fail-on fabricated,self > /dev/null
argtrace: 2 argument(s) labelled fabricated, self
```

Useful options: `--markdown` (comparison table), `--json report.json`, `--names` (display names per file), `--context-file policy.md` (prompt text missing from the logs), `--skip-tools REGEX`, `--check-keys REGEX` / `--skip-keys REGEX`, `--check-dates`, `--no-arithmetic`, `--error-regex` (for formats without an error flag).

Library:

```python
from argtrace import load_traces, audit, summarize

traces = load_traces("runs.jsonl")
summary = summarize("prod", traces, audit(traces)).to_dict()
print(summary["call_error_rate"]["ungrounded"])
```

## Limits

- Provenance is string evidence, not semantics. A value that appears in an earlier result is `observed` even if it belongs to a different record, and an ID the user confirms after the agent proposes it is still `self` (claude-3-7-sonnet retail task 45 adds the missing `W` to `#W9502127` in prose, then uses it).
- Values the agent legitimately derives are not all recognised: `computed` covers sums and differences of two numbers only, so splits, percentages and multi-step totals show up as `self` or `fabricated`. Relative dates ("Thursday") are why dates are skipped by default.
- Plain words (names, enum values such as `credit_card`) are not checked unless you name their keys with `--check-keys`.
- The agent's system prompt and tool schemas are often absent from logs; without `--context-file`, values that come from them are reported as `fabricated`.
- For OpenAI-format logs, errors are detected from the result text (`^Error`, `Exception`, `Traceback`, `{"error"`); adjust with `--error-regex`.
- The tau²-bench numbers come from a simulated user and four 2025 models. They show the signal exists; they do not estimate production rates.

## Development

```bash
pip install -e ".[test]"
pytest -q
python scripts/bench_tau2.py      # downloads ~130 MB of tau²-bench results
python examples/make_examples.py  # regenerates the synthetic examples
```

`examples/tau2_retail_sample.json` contains two unmodified simulations from tau²-bench (MIT), reduced to the fields argtrace reads.

## References

- Barres et al., *τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment* — [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)
- Prasad, *Same Failure, Different Cause: Ungrounded Tool-Call Provenance in Simulated Agent Evaluation*, NeurIPS 2026 — [poster](https://neurips.cc/virtual/2026/poster/169228)
- *StateMirror: Pre-Execution Detection of Hallucinated Tool Calls in Coding Agents* — [arXiv 2610.32648](https://arxiv.org/pdf/2610.32648)
- *Agent-Diff: Benchmarking LLM Agents on Enterprise API Tasks via Code Execution with State-Diff-Based Evaluation* — [arXiv 2602.11224](https://arxiv.org/pdf/2602.11224)
- *AgentLTL: A Trace-Verification Framework for Measuring, Enforcing, and Training Procedural Compliance in Tool-Using LLM Agents* — [arXiv 2607.02599](https://arxiv.org/pdf/2607.02599)

## License

MIT, Copyright 2026 Muhammad Hassaan.
