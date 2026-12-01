

def test_the_last_lookup_stays_whole_for_a_question_only():
    """"What's the temperature going to be?", a turn after the forecast: stubbed, he said "11
    degrees" for -1 to 6 (1 December). Whole for a question; stubbed for "Fair enough" (whole,
    it was recited again); the clock's, stale, always stubbed; older lookups stubbed."""
    from app import context
    from app.config import load_config

    notes = context.load_notes(load_config().persona.notes)

    def exchange(i, tool, said, told):
        return [{"role": "user", "content": said},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c{i}", "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"c{i}", "content": told},
                {"role": "assistant", "content": "Right."}]

    history = (exchange(1, "weather", "Weather today?", "Today: rain, 3 to 9 degrees.")
               + exchange(2, "weather", "Will it rain on Saturday?", "Saturday: overcast, -1 to 6 degrees."))
    tools = lambda sent: [m["content"] for m in sent if m["role"] == "tool"]  # noqa: E731
    assert tools(context.history_as_sent(history, True, notes, asking=True)) == [
        notes.told, "Saturday: overcast, -1 to 6 degrees."]
    assert tools(context.history_as_sent(history, True, notes, asking=False)) == [notes.told, notes.told]
    clocked = history + exchange(3, "clock", "What time is it?", "It's 10:52.")
    assert tools(context.history_as_sent(clocked, True, notes, asking=True))[-1] == notes.told
    assert context.QUESTION.search("What's the temperature going to be?") and not context.QUESTION.search("Fair enough.")


def test_the_newest_line_goes_with_its_day_and_its_time_for_the_past():
    """Its time is now, the clock's to give: in front of him he called the clock unasked. Put back
    in full for a question about the past, which needs now to place his history (1 December)."""
    import datetime
    from types import SimpleNamespace

    from app import context

    convo = SimpleNamespace(newest_stamp="day", stamps=True)
    at = datetime.datetime(2026, 12, 1, 12, 35)
    said = context.stamp(at, None)
    assert said == "[Tue 12:35] "
    convo.full_stamp, convo.last_stamp = said, "[Tue] "
    messages = [{"role": "system", "content": "x"}, {"role": "user", "content": "[Tue] What was I saying an hour ago?"}]
    out = context.with_full_stamp(convo, messages, 2)
    assert out[1]["content"] == "[Tue 12:35] What was I saying an hour ago?" and convo.last_stamp == said
    assert context.with_full_stamp(convo, out, 2) == out  # once only
