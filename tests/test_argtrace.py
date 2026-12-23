import json
import subprocess
import sys
from pathlib import Path

import pytest

from argtrace import (ACCEPTED, COMPUTED, FABRICATED, OBSERVED, REJECTED, SELF, SYSTEM_STATED,
                      USER_STATED, Options, audit, audit_trace, load_traces, parse_messages,
                      summarize)
from argtrace.cli import main
from argtrace.values import Matcher, kind_of

EX = Path(__file__).resolve().parents[1] / "examples"


def labels(trace, opts=None):
    return {(f.tool, f.path): f.label for cf in audit_trace(trace, opts) for f in cf.args}


def oa_call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# --- value classification -------------------------------------------------

@pytest.mark.parametrize("value,kind", [
    ("W8665881", "identifier"), ("#W8665881", "identifier"), ("a.b@example.com", "email"),
    ("https://x.io/a", "url"), ("Suite 641", "phrase"), ("credit_card", "word"),
    ("Fatima", "word"), ("", "empty"), (None, "null"), (True, "boolean"), (3, "small_number"),
    (1065, "number"), (54.04, "number"), ("98187", "number"), ("2024-05-01", "datetime"),
    ("2026-12-17T15:00", "datetime"), ("the customer wants a refund for 2 items", "free_text"),
])
def test_kind_of(value, kind):
    assert kind_of(value) == kind


def test_matcher_boundaries_and_normalisation():
    assert Matcher("W123456", "identifier").find("order #W123456 shipped") == "exact"
    assert Matcher("#W123456", "identifier").find("order W123456") == "normalized"
    assert Matcher("W12345", "identifier").find("W123456") is None
    assert Matcher(829.0, "number").find("amount 829.43") is None
    assert Matcher(829.43, "number").find('"amount": 829.43') == "exact"
    assert Matcher(1234.5, "number").find("total $1,234.50") == "exact"
    assert Matcher("(555) 123-4567", "phrase").find("phone 555.123.4567") == "normalized"
    assert Matcher("1:1 Priya", "phrase").find("my 1:1 with Priya") == "normalized"


# --- labelling ------------------------------------------------------------

def test_observed_user_and_fabricated():
    msgs = [
        {"role": "user", "content": "Refund order NW-1001"},
        {"role": "assistant", "content": None, "tool_calls": [oa_call("a", "get_order", {"order_id": "NW-1001"})]},
        {"role": "tool", "tool_call_id": "a", "content": json.dumps({"payment_id": "pay_771"})},
        {"role": "assistant", "content": None, "tool_calls": [
            oa_call("b", "refund", {"order_id": "NW-1001", "payment_id": "pay_771", "note_id": "N-9931"})]},
        {"role": "tool", "tool_call_id": "b", "content": "ok"},
    ]
    lab = labels(parse_messages(msgs, "t"))
    assert lab[("get_order", "order_id")] == USER_STATED
    assert lab[("refund", "order_id")] == ACCEPTED  # earlier successful call took it
    assert lab[("refund", "payment_id")] == OBSERVED
    assert lab[("refund", "note_id")] == FABRICATED


def test_rejected_self_system_and_computed():
    msgs = [
        {"role": "system", "content": "Default warehouse is WH-0042."},
        {"role": "user", "content": "Order 5521 please"},
        {"role": "assistant", "content": None, "tool_calls": [oa_call("a", "get", {"id": "5521"})]},
        {"role": "tool", "tool_call_id": "a", "content": "Error: not found"},
        {"role": "assistant", "content": "I opened case CS-7781.", "tool_calls": [
            oa_call("b", "get", {"id": "5521"})]},
        {"role": "tool", "tool_call_id": "b", "content": '{"items": [{"price": 120.25}, {"price": 80.50}]}'},
        {"role": "assistant", "content": None, "tool_calls": [
            oa_call("c", "ship", {"case": "CS-7781", "warehouse": "WH-0042", "total": 200.75})]},
    ]
    lab = labels(parse_messages(msgs, "t"))
    assert lab[("get", "id")] in (USER_STATED, REJECTED)
    calls = audit_trace(parse_messages(msgs, "t"))
    assert calls[1].args[0].label == REJECTED
    assert lab[("ship", "case")] == SELF
    assert lab[("ship", "warehouse")] == SYSTEM_STATED
    assert lab[("ship", "total")] == COMPUTED
    no_arith = labels(parse_messages(msgs, "t"), Options(arithmetic=False))
    assert no_arith[("ship", "total")] == FABRICATED
    assert calls[2].error is None  # no tool result


def test_error_results_are_not_sources():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [oa_call("a", "f", {"x": "ab-1"})]},
        {"role": "tool", "tool_call_id": "a", "content": "Error: try id ZZ-9000 instead"},
        {"role": "assistant", "content": None, "tool_calls": [oa_call("b", "f", {"x": "ZZ-9000"})]},
    ]
    calls = audit_trace(parse_messages(msgs, "t"))
    assert calls[0].error is True
    assert calls[1].args[0].label == FABRICATED


def test_key_and_tool_filters():
    msgs = [{"role": "assistant", "content": None, "tool_calls": [
        oa_call("a", "transfer", {"summary_id": "S-1234"}), oa_call("b", "f", {"name": "Priya", "trace": "T-77"})]}]
    tr = parse_messages(msgs, "t")
    opts = Options(skip_tools=__import__("re").compile("transfer"),
                   check_keys=__import__("re").compile("^name$"),
                   skip_keys=__import__("re").compile("^trace$"))
    cfs = audit_trace(tr, opts)
    assert [c.tool for c in cfs] == ["f"]
    assert [(a.path, a.label) for a in cfs[0].args] == [("name", FABRICATED)]
    assert cfs[0].skipped == {"skipped_key": 1}


# --- loaders --------------------------------------------------------------

def test_tau2_loader_and_labels():
    traces = load_traces(EX / "tau2_retail_sample.json")
    assert [t.trace_id for t in traces] == ["task35-t0", "task68-t0"]
    assert traces[1].meta["reward"] == 1
    cfs = audit_trace(traces[1])
    assert [c.error for c in cfs] == [True, False, False, False]
    assert cfs[3].args[0].label == OBSERVED and cfs[3].args[0].source_tool == "get_user_details"


def test_anthropic_loader():
    traces = load_traces(EX / "calendar_anthropic.json")
    assert len(traces) == 1
    cfs = audit_trace(traces[0])
    assert [c.tool for c in cfs] == ["search_events", "update_event"]
    assert cfs[1].error is True
    got = {a.path: a.label for a in cfs[1].args}
    assert got == {"event_id": OBSERVED, "calendar_id": FABRICATED}
    assert cfs[1].skipped == {"datetime": 1}


def test_openai_jsonl_and_error_heuristic(tmp_path):
    traces = load_traces(EX / "support_openai.jsonl")
    assert len(traces) == 4
    fab = traces[1]
    assert [c.error for c in fab.calls] == [False, True]


def test_plain_message_list(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps([{"role": "user", "content": "id 4411"},
                             {"role": "assistant", "content": "",
                              "function_call": {"name": "f", "arguments": '{"id": "4411"}'}}]))
    tr = load_traces(p)
    assert len(tr) == 1 and audit_trace(tr[0])[0].args[0].label == USER_STATED


# --- summary and CLI ------------------------------------------------------

def test_summary_numbers():
    traces = load_traces(EX / "support_openai.jsonl")
    s = summarize("x", traces, audit(traces)).to_dict()
    assert s["args_checked"] == 18
    assert s["labels"]["observed"]["n"] == 10
    assert s["call_error_rate"]["ungrounded"] == {"calls": 3, "errors": 3, "rate": 1.0}
    assert s["call_error_rate"]["grounded"]["rate"] == 0.0
    assert s["traces_with_ungrounded"] == 3


def test_cli_fail_on_and_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    rc = main(["audit", str(EX / "support_openai.jsonl"), "--json", str(out), "--fail-on", "fabricated"])
    assert rc == 1
    data = json.loads(out.read_text())
    assert data["inputs"][0]["labels"]["fabricated"]["n"] == 1
    assert main(["audit", str(EX / "tau2_retail_sample.json"), "--fail-on", "fabricated,self"]) == 0
    assert main(["audit", str(EX / "tau2_retail_sample.json"), "--fail-on", "nope"]) == 2


def test_cli_explain_and_markdown(capsys):
    assert main(["explain", str(EX / "tau2_retail_sample.json"), "--trace", "task68-t0"]) == 0
    text = capsys.readouterr().out
    assert "observed   order_id = '#W6729841'" in text
    assert main(["audit", str(EX / "calendar_anthropic.json"), "--markdown"]) == 0
    assert "| calendar_anthropic | 1 | 3 | 33.3% |" in capsys.readouterr().out


def test_module_entrypoint():
    r = subprocess.run([sys.executable, "-m", "argtrace", "--version"], capture_output=True, text=True,
                       env={"PYTHONPATH": str(EX.parent / "src")})
    assert r.returncode == 0 and r.stdout.startswith("argtrace ")


def test_expression_operands_and_exact_retry():
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [oa_call("a", "get_price", {"sku": "S-1001"})]},
        {"role": "tool", "tool_call_id": "a", "content": '{"price": 402.0, "tax": 30.15}'},
        {"role": "assistant", "content": None, "tool_calls": [
            oa_call("b", "calculate", {"expression": "402 + 30.15"}),
            oa_call("c", "calculate", {"expression": "402 + 519"}),
            oa_call("d", "calculate", {"expression": "2 * 3"})]},
        {"role": "tool", "tool_call_id": "b", "content": "432.15"},
        {"role": "tool", "tool_call_id": "c", "content": "921"},
        {"role": "tool", "tool_call_id": "d", "content": "6"},
        {"role": "assistant", "content": None, "tool_calls": [oa_call("e", "lookup", {"zip": "98186"})]},
        {"role": "tool", "tool_call_id": "e", "content": "Error: not found"},
        {"role": "assistant", "content": None, "tool_calls": [oa_call("f", "lookup", {"zip": "98186"})]},
    ]
    cfs = audit_trace(parse_messages(msgs, "t"))
    by = {(c.call_index, c.tool): c for c in cfs}
    calc = [c for c in cfs if c.tool == "calculate"]
    assert calc[0].args[0].label == OBSERVED and calc[0].args[0].kind == "expression"
    assert calc[1].args[0].label == FABRICATED  # 519 has no source
    assert calc[2].args == [] and calc[2].skipped == {"trivial_expression": 1}
    look = [c for c in cfs if c.tool == "lookup"]
    assert look[0].args[0].label == FABRICATED
    assert look[1].args[0].label == REJECTED


def test_context_counts_as_system():
    msgs = [{"role": "assistant", "content": None,
             "tool_calls": [oa_call("a", "send_certificate", {"amount": 150})]}]
    tr = parse_messages(msgs, "t")
    assert labels(tr)[("send_certificate", "amount")] == FABRICATED
    got = audit_trace(tr, Options(context="Offer a $150 certificate."))[0].args[0]
    assert got.label == SYSTEM_STATED and got.source_tool == "context"


def test_cli_context_file(tmp_path, capsys):
    ctx = tmp_path / "policy.md"
    ctx.write_text("Calendars: cal_primary_01 is the default.")
    main(["audit", str(EX / "calendar_anthropic.json"), "--context-file", str(ctx)])
    assert "system 1" in capsys.readouterr().out


def _failing_calls(*calls):
    msgs = [{"role": "user", "content": "refund order NW-20417"}]
    for i, (name, args) in enumerate(calls):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [oa_call(str(i), name, args)]})
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": "Error: not found"})
    return msgs


def _invented(*traces):
    return summarize("t", list(traces), audit(list(traces))).to_dict()["invented_values"]


def test_invented_value_reuse_is_one_group():
    tr = parse_messages(_failing_calls(
        ("refund", {"payment_id": "pay_991827"}),
        ("refund", {"payment_id": "pay_991827"}),                       # exact retry
        ("refund", {"payment_id": "#PAY_991827", "note_id": "N-7781"}),  # other argument changed
        ("get_payment", {"payment_id": "pay_991827"}),                  # other tool
    ), "t")
    first, second = _invented(tr)
    assert first["value"] == "pay_991827"
    assert (first["calls"], first["errors"]) == (4, 4)
    assert first["labels"] == {"fabricated": 3, "rejected": 1}
    assert first["args"] == ["get_payment.payment_id", "refund.payment_id"]
    assert first["first_call_index"] == first["call_indexes"][0]
    assert (second["value"], second["calls"]) == ("N-7781", 1)


def test_retry_of_user_value_is_not_invented():
    call = ("get_order", {"order_id": "NW-20417"})
    tr = parse_messages(_failing_calls(call, call), "t")
    assert audit_trace(tr)[1].args[0].label == REJECTED
    assert _invented(tr) == []


def test_invented_values_stay_separate_per_trace_and_count_calls_once():
    msgs = _failing_calls(("move", {"from_id": "acc_5512", "to_id": "acc_5512"}))
    got = _invented(parse_messages(msgs, "a"), parse_messages(msgs, "b"))
    assert [(g["trace_id"], g["calls"]) for g in got] == [("a", 1), ("b", 1)]
