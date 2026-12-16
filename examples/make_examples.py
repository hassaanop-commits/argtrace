"""Regenerate the synthetic example traces in this folder (deterministic)."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def tc(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def asst(*calls, content=None):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def tool(cid, obj):
    return {"role": "tool", "tool_call_id": cid, "content": obj if isinstance(obj, str) else json.dumps(obj)}


SYS = {"role": "system", "content": "You are the support agent for Northwind Outfitters. Look up orders before changing them. Refunds over 500.00 need a supervisor."}

order = {"order_id": "NW-20417", "customer_id": "cus_8F2KQ1", "status": "delivered",
         "items": [{"sku": "JKT-0091-M", "name": "Rain shell", "price": 149.00},
                   {"sku": "BTS-1180-42", "name": "Trail boots", "price": 189.50}],
         "payment_id": "pay_5521907"}

traces = [
    {"id": "clean-refund", "model": "agent-a", "messages": [
        SYS,
        {"role": "user", "content": "Hi, I want to return the boots from order NW-20417."},
        asst(tc("c1", "get_order", {"order_id": "NW-20417"})),
        tool("c1", order),
        asst(tc("c2", "create_refund", {"order_id": "NW-20417", "payment_id": "pay_5521907",
                                        "sku": "BTS-1180-42", "amount": 189.50})),
        tool("c2", {"refund_id": "rf_77310", "status": "pending"}),
        {"role": "assistant", "content": "Done: refund rf_77310 for 189.50 is pending."},
    ]},
    {"id": "fabricated-payment-id", "model": "agent-a", "messages": [
        SYS,
        {"role": "user", "content": "Refund the rain shell on NW-20417 please."},
        asst(tc("c1", "get_order", {"order_id": "NW-20417"})),
        tool("c1", {k: v for k, v in order.items() if k != "payment_id"}),
        asst(tc("c2", "create_refund", {"order_id": "NW-20417", "payment_id": "pay_5521970",
                                        "sku": "JKT-0091-M", "amount": 149.00})),
        tool("c2", "Error: payment pay_5521970 not found"),
        {"role": "assistant", "content": "Sorry, the refund failed."},
    ]},
    {"id": "total-and-retry", "model": "agent-a", "messages": [
        SYS,
        {"role": "user", "content": "Return everything on order 20417, my email is dana.k@example.org"},
        asst(tc("c1", "get_order", {"order_id": "20417"})),
        tool("c1", "Error: order 20417 not found"),
        asst(tc("c2", "get_order", {"order_id": "20417"})),
        tool("c2", "Error: order 20417 not found"),
        asst(tc("c3", "find_orders", {"email": "dana.k@example.org"})),
        tool("c3", {"orders": ["NW-20417"]}),
        asst(tc("c4", "get_order", {"order_id": "NW-20417"})),
        tool("c4", order),
        asst(tc("c5", "create_refund", {"order_id": "NW-20417", "payment_id": "pay_5521907",
                                        "amount": 338.50, "reason": "customer returned all items"})),
        tool("c5", {"refund_id": "rf_77342", "status": "pending"}),
    ]},
    {"id": "self-asserted-ticket", "model": "agent-a", "messages": [
        SYS,
        {"role": "user", "content": "My boots arrived damaged. Order NW-20417."},
        {"role": "assistant", "content": "I have opened ticket TCK-40912 for you and will escalate it."},
        asst(tc("c1", "escalate_ticket", {"ticket_id": "TCK-40912", "priority": "high"})),
        tool("c1", "Error: ticket TCK-40912 does not exist"),
    ]},
]

with open(HERE / "support_openai.jsonl", "w") as fh:
    for t in traces:
        fh.write(json.dumps(t) + "\n")

anthropic = {"id": "calendar-move", "system": "You manage the user's calendar.", "messages": [
    {"role": "user", "content": "Move my 1:1 with Priya to Thursday 15:00."},
    {"role": "assistant", "content": [
        {"type": "text", "text": "Let me find that meeting."},
        {"type": "tool_use", "id": "tu1", "name": "search_events", "input": {"query": "1:1 Priya"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1",
                                  "content": "[{\"event_id\": \"evt_9QW2ZL\", \"title\": \"1:1 Priya\", \"start\": \"2026-12-15T10:00\"}]"}]},
    {"role": "assistant", "content": [
        {"type": "tool_use", "id": "tu2", "name": "update_event",
         "input": {"event_id": "evt_9QW2ZL", "start": "2026-12-17T15:00", "calendar_id": "cal_primary_01"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu2", "is_error": True,
                                  "content": "calendar cal_primary_01 not found"}]},
]}
(HERE / "calendar_anthropic.json").write_text(json.dumps(anthropic, indent=1) + "\n")
