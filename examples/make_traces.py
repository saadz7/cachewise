"""Generate the two synthetic support-agent traces used in the README.

Both are the same ten-turn conversation. ``leaky`` has three common mistakes: the current
time in the system prompt, tools listed in a varying order, and a tool_choice that flips
half-way. ``steady`` has none of them.
"""

import json
import random
from pathlib import Path

RULE = "Use it only when the customer has given the identifiers it needs. "
TOOLS = [
    {
        "name": name,
        "description": f"{purpose} " + RULE * 6,
        "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    }
    for name, purpose in [
        ("get_order", "Look up an order."),
        ("get_invoice", "Fetch an invoice."),
        ("open_ticket", "Open a support ticket."),
        ("track_shipment", "Track a shipment."),
    ]
]
POLICY = "You are a support agent for an office equipment supplier. " + (
    "Answer from the order system, quote the invoice number, and never promise a delivery date. " * 60
)


def trace(leaky: bool) -> list[dict]:
    rng = random.Random(7)
    messages, rows = [], []
    for turn in range(10):
        messages.append({"role": "user", "content": f"Question {turn}: where is order AX-{1000 + turn}?"})
        clock = f"2026-03-02T09:{turn:02d}:00"
        tools = rng.sample(TOOLS, len(TOOLS)) if leaky and turn % 3 == 2 else TOOLS
        request = {
            "model": "claude-sonnet-5-5",
            "max_tokens": 1024,
            "cache_control": {"type": "ephemeral"},
            "tools": tools,
            "system": (f"Current time: {clock}. " if leaky else "") + POLICY,
            "messages": list(messages),
        }
        if leaky and turn >= 5:
            request["tool_choice"] = {"type": "any"}
        rows.append({"at": clock, "request": request})
        messages.append({"role": "assistant", "content": f"Order AX-{1000 + turn} left the warehouse. " * 8})
    return rows


if __name__ == "__main__":
    here = Path(__file__).parent
    for name, leaky in (("leaky", True), ("steady", False)):
        lines = [json.dumps(row) for row in trace(leaky)]
        (here / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
