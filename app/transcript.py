"""His older history sent as one message, a transcript, at the point a request is sent.

LM Studio spends time on every message of a request before its engine starts, and more than in
proportion: cached, 50 messages cost 0.22 s to the first word, 150 0.42 s, 250 0.90 s, 400 1.88 s,
where 24K tokens in 40 messages took 0.22 s (5 December). Late in a long talk he sent 222 to 332
messages, and his first word came 0.9 to 1.4 s later than early on. A real request of 308
messages went from 1.25 s to 0.27 s, sent as 41.

So, past `after` exchanges, the oldest go into one message after his system prompt, word for
word with their times, his tools' answers as narration (never call-like: a model that reads
calls as text may start writing them). The exchanges kept as messages run from `after` to
`after + every - 1`: the transcript grows by `every` exchanges at a time and only by adding to
its end, so LM Studio's cache holds between. It works on the whole request, after everything
that shapes it (notes, stubs, stamps), so nothing else needs to know.
"""

from __future__ import annotations

HEADING = "Earlier in this conversation, word for word:"


def _line(m: dict, called: dict[str, str]) -> str:
    text = (m.get("content") or "").strip()
    role = m["role"]
    if role == "user":
        stamp = ""
        if text.startswith("[") and "] " in text[:24]:  # "[Sat 22:10] ": when, before who
            stamp, text = text[:text.index("] ") + 2], text[text.index("] ") + 2:]
        return f"{stamp}Crew: {text}"
    if role == "assistant":
        tools = [c["function"]["name"] for c in m.get("tool_calls") or []]
        used = f"(Holly used his {' and '.join(tools)} tool{'s' if len(tools) > 1 else ''}.)" if tools else ""
        return " ".join(p for p in (f"Holly: {text}" if text else "", used) if p)
    if role == "tool":
        name = called.get(m.get("tool_call_id"), "tool")
        return f"(His {name} tool said: {text})"
    return text


def merged(messages: list[dict], after: int, every: int = 8) -> list[dict]:
    """`messages` (a system message first, then the talk) with all but the last `after` to
    `after + every - 1` exchanges as one transcript message. `after` 0: as they are. An exchange
    starts at each of the crew's lines; counted over the whole request, the line just said
    included, so it doesn't move while his tools answer within a turn."""
    if after <= 0 or not messages or messages[0]["role"] != "system":
        return messages
    starts = [i for i, m in enumerate(messages) if i and m["role"] == "user"]
    moved = max(0, (len(starts) - after) // every * every)
    if not moved:
        return messages
    cut = starts[moved]  # the first exchange kept as messages
    called = {c.get("id"): c["function"]["name"] for m in messages[1:cut] for c in m.get("tool_calls") or []}
    lines = [_line(m, called) for m in messages[1:cut]]
    block = {"role": "user", "content": HEADING + "\n" + "\n".join(line for line in lines if line)}
    return [messages[0], block, *messages[cut:]]
