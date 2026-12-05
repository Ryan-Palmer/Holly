"""His older history as one transcript message (app/transcript.py): LM Studio's time per message
made his first word ~1 s later late in a long talk (5 December). A real request of 308 messages
went from 1.25 s to 0.27 s to the first word, sent as 41."""

from app import transcript as tr
from app.config import LlmConfig
from app.lmstudio import LmStudio


def talk(exchanges: int, tools_every: int = 3) -> list[dict]:
    """A system prompt and `exchanges` exchanges, every `tools_every`th with a tool call."""
    out = [{"role": "system", "content": "You are Holly."}]
    for i in range(exchanges):
        out.append({"role": "user", "content": f"[Sat 10:{i:02d}] line {i}"})
        if i % tools_every == 0:
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]})
            out.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"rain {i}"})
        out.append({"role": "assistant", "content": f"reply {i}"})
    return out


def test_off_or_short_it_is_as_it_was():
    m = talk(30)
    assert tr.merged(m, 0) is m
    assert tr.merged(talk(10), 12, 8) == talk(10)


def test_the_oldest_become_one_message_word_for_word():
    m = talk(30)
    out = tr.merged(m, 12, 8)
    users = [x for x in out[2:] if x["role"] == "user"]
    assert out[0] == m[0] and 12 <= len(users) < 20  # 30 - 16 moved = 14 kept
    block = out[1]["content"]
    assert block.startswith(tr.HEADING) and "[Sat 10:00] Crew: line 0\n(Holly used his weather tool.)" in block
    assert "(His weather tool said: rain 0)\nHolly: reply 0" in block and "line 15" in block and "line 16" not in block
    assert out[2]["content"] == "[Sat 10:16] line 16" and len(out) < len(m) // 2


def test_it_grows_only_at_its_end_and_only_every_few_turns():
    """LM Studio's cache holds up to where the request first differs: the transcript at one turn
    must be the start of the next's, and the same between steps."""
    blocks = [tr.merged(talk(n), 12, 8)[1]["content"] for n in range(20, 45)]
    changes = sum(a != b for a, b in zip(blocks, blocks[1:]))
    assert all(b.startswith(a) for a, b in zip(blocks, blocks[1:])) and changes == 3


def test_a_tool_answering_mid_turn_doesnt_move_it():
    m = talk(29)
    m.append({"role": "user", "content": "[Sat 11:00] the weather?"})
    before = tr.merged(m, 12, 8)
    m += [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": "weather", "arguments": "{}"}}]},
          {"role": "tool", "tool_call_id": "x", "content": "sun"}]
    after = tr.merged(m, 12, 8)
    assert after[1] == before[1] and after[-1]["content"] == "sun"


def test_it_goes_with_every_reply_sent():
    cfg = LlmConfig(base_url="http://x", model="m", context_length=1, parallel=1, eval_batch_size=1,
                    reasoning_effort="none", temperature=0.5, max_tokens=10, merge_history_after=12)
    args = LmStudio(cfg)._chat_args(talk(30), None)
    assert len(args["messages"]) < 50 and args["messages"][1]["content"].startswith(tr.HEADING)
