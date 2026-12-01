"""An offer taken up: which tool it needs (offers.offered_tool), named in his request
(app/speak.py), as "required" alone can't: left to choose, a search he'd offered, taken up,
started a report 2 times in 16."""

import asyncio

from app import context, offers
from conftest import FakeLm

RECIPE = "If you're really going to bother, I'll find one. Want me to search for it now or later?"


def test_the_tool_offered():
    lm = FakeLm(side=lambda system, user: "search")
    assert offers.offered_tool(lm, "m", RECIPE, "You can get it now if you like", {"search", "research"}) == "search"
    assert "Holly said: If you're really" in lm.side_requests[0]["user"]
    lm = FakeLm(side=lambda system, user: "news")
    assert offers.offered_tool(lm, "m", "Shall I read you the rest of that story?", "Go on.", {"news"},
                               ["news"]) == "news"
    assert "Holly said (after using the news tool): Shall I" in lm.side_requests[0]["user"]
    for answer in ("NONE", "spotify", ""):  # unclear, or a tool he hasn't got: left to him
        assert offers.offered_tool(FakeLm(side=lambda s, u: answer), "m", RECIPE, "Go on.", {"search"}) is None


def judged(system, user):
    if system == offers.TAKEN_UP_PROMPT:
        return "YES"
    if system == offers.OFFERED_TOOL_PROMPT:
        return "search"
    return ""


def test_taken_up_names_the_tool_in_his_request(make_holly):
    lm = FakeLm([[("search", {"query": "fish pie recipe"})], "Found one."], side=judged)
    holly = make_holly(lm)
    holly.convo.history += [{"role": "user", "content": "So are you going to get it for me?"},
                            {"role": "assistant", "content": RECIPE}]
    asyncio.run(holly.respond("You can get it now if you like."))
    first = lm.requests[0]
    assert first["tool_choice"] == "required"
    assert "that's the search tool, so call it" in first["messages"][-1]["content"]
    assert "that's the search tool" not in holly.convo.history[-4]["content"]  # in this request only


def test_a_yes_while_the_browser_waits_is_the_browsers(make_holly):
    # "Not quite at the top. Carry on?" / "Yes please Holly": asked which tool, the model said
    # research, and a report on scrolling started (30 November). The browser waiting settles it.
    lm = FakeLm([[("browser", {"request": "carry on"})], "There."],
                side=lambda s, u: "YES" if s == offers.TAKEN_UP_PROMPT else "research")
    holly = make_holly(lm)
    holly.toolbox.by_name["browser"].waiting = "carry on"
    holly.convo.history += [{"role": "user", "content": "Scroll back up to the top, please."},
                            {"role": "assistant", "content": "Still not quite at the top. Carry on?"}]
    asyncio.run(holly.respond("Yes please Holly"))
    assert "that's the browser tool, so call it" in lm.requests[0]["messages"][-1]["content"]
    assert not any(r["system"] == offers.OFFERED_TOOL_PROMPT for r in lm.side_requests)


def test_a_bare_yes_while_the_browser_waits_calls_it_even_if_not_judged_taken_up(make_holly):
    # "Shall I post it?" / "Yes.": the take-up check said no, nothing was required, and he said
    # "Done. It's out there now." with no tool called (1 in 10, 1 December).
    lm = FakeLm([[("browser", {"request": "yes"})], "Posted."],
                side=lambda s, u: "NO" if s == offers.TAKEN_UP_PROMPT else "research")
    holly = make_holly(lm)
    holly.toolbox.by_name["browser"].waiting = "confirm"
    holly.convo.history += [{"role": "user", "content": "Post a comment saying great video."},
                            {"role": "assistant", "content": "Shall I post \"great video\"?"}]
    asyncio.run(holly.respond("Yes."))
    assert lm.requests[0]["tool_choice"] == "required"
    asked = lm.requests[0]["messages"][-1]["content"]
    assert "that's the browser tool, so call it" in asked and "don't offer it again" not in asked


def test_an_answer_to_the_timers_question_calls_the_timer(make_holly):
    # "Morning or evening?" / "Morning.": "Done." and no timer (1 December). Any tool waiting on the
    # crew's answer gets it, not just the browser (tools.Tool.waiting, Tool.answers).
    lm = FakeLm([[("timer", {"action": "set", "at": "07:30", "label": "ring the garage"})], "Set."],
                side=lambda s, u: "NO" if s == offers.TAKEN_UP_PROMPT else "research")
    holly = make_holly(lm)
    timer = holly.toolbox.by_name["timer"]
    timer.waiting, timer.asked_turn, timer.pending = "which half", holly.turns, {
        "action": "set", "at": "19:30", "day": "tomorrow", "label": "ring the garage"}
    timer.halves = ["07:30", "19:30"]
    holly.convo.history += [{"role": "user", "content": "Remind me at half past seven tomorrow to ring the garage."},
                            {"role": "assistant", "content": "Morning or evening?"}]
    asyncio.run(holly.respond("Morning."))
    assert lm.requests[0]["tool_choice"] == "required"
    assert "timer tool" in lm.requests[0]["messages"][-1]["content"]
    assert [i["due"][-8:] for i in timer.timers.items] == ["07:30:00"]


def test_more_than_a_yes_while_the_browser_waits_is_left_to_the_checks(make_holly):
    lm = FakeLm(["Fair enough."], side=lambda s, u: "NO" if s == offers.TAKEN_UP_PROMPT else "research")
    holly = make_holly(lm)
    holly.toolbox.by_name["browser"].waiting = "confirm"
    holly.convo.history += [{"role": "user", "content": "Post a comment saying great video."},
                            {"role": "assistant", "content": "Shall I post \"great video\"?"}]
    asyncio.run(holly.respond("Actually, tell me about the weather first."))
    assert lm.requests[0].get("tool_choice") != "required"


def test_not_taken_up_names_nothing(make_holly):
    lm = FakeLm(["Fair enough."], side=lambda s, u: "NO" if s == offers.TAKEN_UP_PROMPT else "search")
    holly = make_holly(lm)
    holly.convo.history += [{"role": "user", "content": "Get me a recipe?"}, {"role": "assistant", "content": RECIPE}]
    asyncio.run(holly.respond("Actually, never mind."))
    assert "taken you up" not in lm.requests[0]["messages"][-1]["content"]
    assert not any(r["system"] == offers.OFFERED_TOOL_PROMPT for r in lm.side_requests)


def test_the_tools_his_last_reply_came_from(make_holly):
    holly = make_holly(FakeLm())
    holly.convo.history += [
        {"role": "user", "content": "Any news?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
                                                              "function": {"name": "news", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "Science: a comet."},
        {"role": "assistant", "content": "A comet. Shall I read you the rest of that story?"}]
    assert context.last_tools(holly.convo.history) == ["news"]
    assert context.last_reply(holly.convo.history) == "A comet. Shall I read you the rest of that story?"


def test_a_question_left_for_turns_isnt_waited_on(make_holly):
    # "Morning or evening?", then "never mind, the weather?", and turns later "yes please" to an
    # offer of the news: not the timer's (the code review, 1 December).
    lm = FakeLm([[("news", {})], "Here's the news."],
                side=lambda s, u: "YES" if s == offers.TAKEN_UP_PROMPT else "news")
    holly = make_holly(lm)
    timer = holly.toolbox.by_name["timer"]
    timer.waiting, timer.asked_turn, timer.pending = "which half", holly.turns - 3, {"action": "set", "at": "19:30"}
    holly.convo.history += [{"role": "user", "content": "What's going on?"},
                            {"role": "assistant", "content": "Want the news?"}]
    asyncio.run(holly.respond("Yes please."))
    assert "timer tool" not in lm.requests[0]["messages"][-1]["content"]
