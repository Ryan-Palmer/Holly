"""The safety nets' patterns: what trips them, and what mustn't."""

import pytest

from app.guards import (CLOCK_TIME, COUNTDOWN, FORGOT, NO_CLOCK, OFFER, OFFERED_REPORT,
                        PROMISED_RESEARCH, REPORT_ASKED, REPORT_WANTED, RESEARCH_ASKED, reported_on, without_offers)

CASES = [
    (COUNTDOWN, ["Six minutes left.", "Four minutes until you're stirring that pasta.", "Two minutes to go.",
                 "Sorry for the wait, two minutes to go.", "Timer for pasta: six minutes left.",
                 "You've got about a minute before you're back at it.", "Ten minutes left on the timer."],
     ["Two minutes. Don't let it burn.", "It's due at 22:13.", "It took me a few minutes to work out.",
      "Bake it in ten minutes.", "Bake for 20 minutes until golden.", "Simmer 10 minutes until thick.",
      "It takes five minutes before it sets.", "Bake for about 20 minutes until golden.",
      "Cook for around 10 minutes until soft.", "Simmer for 20-25 minutes until thick.",
      "Roast for 1 hour 20 minutes until tender.", "Leave it for a further 5 minutes before serving."]),
    (OFFER, ["Anything else you need me to dig up?", "Any other bits of info you're after?",
             "Just let me know if you hit a snag.", "I'll be right here if you need anything.",
             "Shall I work out the rest, or are you all set?", "Does that clear things up?", "Is there anything else?",
             "Just give us a shout if you need anything.", "Just shout if you want me to do something else.",
             "Need me to do anything?", "Anything else for me?", "Anything else on your mind, or are you off?"],
     ["Want a summary?", "Quick search now, or shall I dig into it while I doze?", "How long for?",
      "It didn't list anything else.", "Is there anything in the fridge?", "It had no other data.",
      "Do you want me to open it?", "I'll be here, doing absolutely nothing."]),
    (FORGOT, ["I don't remember her.", "Name's gone a bit foggy.", "It's slipped my mind.", "Doesn't ring a bell.",
              "I can't quite place him.", "I don't have anything in my notes about a problem.",
              "I didn't have that in my files.", "I've got nothing on the company.", "Nothing in my notes."],
     ["I remember her well.", "Jo, your sister.", "I don't have anything on today.", "Nothing on telly.",
      "You've got nothing on me."]),
    (RESEARCH_ASKED, ["Can you research heat pumps?", "Look into slugs for me.", "Find out about e-bikes.",
                      "Write a report on chickens."],
     ["What's the time?", "Look at that!"]),
    (PROMISED_RESEARCH, ["I'll look into it.", "I'll get back to you.", "I'll do it while I doze.", "I'm on it.",
                         "I'll put together a proper report.", "I'll get onto that.",
                         "I'll have a report ready for you once I've finished my nap.", "After a quick snooze.",
                         "You'll have it when I wake."],
     ["Heat pumps move heat.", "Slugs like beer."]),
    (REPORT_WANTED, ["A proper report, please.", "Write it up.", "Do it properly.", "Research it while you doze."],
     ["Just a quick search.", "Search it now.", "I'll tell you later."]),  # "later" only as an answer
    (OFFERED_REPORT, ["Quick search now, or shall I dig into it while I doze?", "Want a proper write-up?"],
     ["Shall I search for it?"]),
    (NO_CLOCK, ["I've no clock of my own.", "I can't tell you the time.", "No idea what time it is.",
                "I haven't got a watch."],
     ["It's Tuesday.", "The clock's broken in the galley.", "Casino watch."]),
    (CLOCK_TIME, ["It's 10:14.", "About 10 pm.", "Ten o'clock.", "At 7:30 a.m. sharp", "It's 5:05 pm."],
     ["That's £12.50.", "Ten minutes.", "Two pmegs."]),
]


@pytest.mark.parametrize("pattern, hits, misses", CASES, ids=[c[0].pattern[:20] for c in CASES])
def test_pattern(pattern, hits, misses):
    assert [h for h in hits if not pattern.search(h)] == []
    assert [m for m in misses if pattern.search(m)] == []


def test_without_offers():
    assert without_offers("Up again. Since 2022, mostly. Anything else you need?") == "Up again. Since 2022, mostly."
    assert without_offers("Anything else?") == "Anything else?"  # all there is: kept
    assert without_offers("  Fifteen degrees. Hardly tropical.\n") == "Fifteen degrees. Hardly tropical."


def test_a_time_counts_as_given_only_if_it_was():
    from app.guards import guessed_time
    assert not guessed_time("It's 22:14.", ["What time is it?", "Here: 22:14 on Tuesday."])
    assert guessed_time("It's 22:15.", ["Lovely.", "Here: 22:14 on Tuesday."])  # a minute on from what he was told
    assert not guessed_time("Ready at 7:30 pm.", ["Remind me at 7:30 pm"])
    assert not guessed_time("Nothing timed.", [])


def test_a_time_is_given_however_hes_put_it():
    """Told "17:05" by the clock, or "sunset 16:02", his "5:05 pm", "five o'clock" and "just
    after 4 pm" were taken for guesses: not said, or redone and kept marked as wrong."""
    from app.guards import guessed_time
    clock = ["What time is it?", "Here: 17:05 on Wednesday 25 November 2026 (UTC+0)."]
    assert not guessed_time("It's 5:05 pm.", clock)
    assert not guessed_time("It's 5:05.", clock)
    assert not guessed_time("It's 17:05.", clock)
    assert not guessed_time("Five o'clock, near enough.", clock)
    assert not guessed_time("Sunset's just after 4 pm.", ["Tomorrow: sunrise 07:45, sunset 16:02."])
    assert not guessed_time("Ready at 19:30.", ["Remind me at 7:30"])
    assert guessed_time("It's 5:15.", clock)  # to the minute: not what he was told
    assert guessed_time("About 10 pm.", clock)  # an hour alone, nowhere near


def test_minutes():
    from app.guards import minutes
    assert minutes("17:05") == ({1025}, True)
    assert minutes("5:05") == ({305, 1025}, True)
    assert minutes("07:45") == ({465}, True)
    assert minutes("7:30 a.m.") == ({450}, True)
    assert minutes("4 pm") == ({960}, False)
    assert minutes("12 am") == ({0}, False)
    assert minutes("Ten o'clock") == ({600, 1320}, False)


def test_due_labels_however_theyre_punctuated():
    """A label with an apostrophe before its tool's word ("Jo's playlist") wasn't seen."""
    import datetime as dt

    from app.guards import ACTION_WORDS, DUE_LABEL
    from app.timers import announcement
    note = announcement([{"label": "Jo's playlist", "due": "2026-11-25T18:00:00", "kind": "timer"},
                         {"label": "pasta", "due": "2026-11-25T18:00:00", "kind": "reminder"}],
                        now=dt.datetime(2026, 11, 25, 18, 0, 30))
    assert DUE_LABEL.findall(note) == ["Jo's playlist", "pasta"]
    assert [label for label in DUE_LABEL.findall(note) if ACTION_WORDS.search(label)] == ["Jo's playlist"]


def test_a_crew_aside_and_the_rest_after_it_are_left_out():
    """"The Cat is currently refusing to leave his wardrobe. He's convinced the hangers are
    judging him.", after research queued: the second sentence, kept, and every Cat line
    after was about coat hangers."""
    reply = ("I've got it in hand. The Cat is currently refusing to leave his wardrobe. "
             "He's convinced the hangers are judging him.")
    assert without_offers(reply, asides=True) == "I've got it in hand."
    assert without_offers(reply) == reply  # asked about the crew: kept
    assert without_offers("The Cat slept.", asides=True) == "The Cat slept."  # all there is: kept
    assert without_offers("A jigsaw, maybe. The cat would hate it.", asides=True) == "A jigsaw, maybe. The cat would hate it."


@pytest.mark.parametrize("line", [
    "Can you look into the best dog breeds for a small house and write me a report?",
    "Holly, research the best electric bikes under a thousand pounds and write me a report.",
    "Could you do a report on heat pumps?", "I'd like a report on air fryers.", "Write a report on slugs.",
    "Holly, please write up a proper report on solar panels", "Go on then, write it up.",
    "Can you put together a short write-up on composting?"])
def test_a_report_asked_for_in_so_many_words(line):
    assert REPORT_ASKED.search(line)


@pytest.mark.parametrize("line", [
    "Status report, please.", "What did the board games report say?", "I need to write a report for work tonight.",
    "Could you look into slugs in the garden?", "My boss wants a status update by five.", "Can you write me a poem?",
    "Can you sum up the coffee machine report?", "The report was rubbish.", "Can you open the report?"])
def test_a_report_only_mentioned_isnt_one_asked_for(line):
    assert not REPORT_ASKED.search(line)



def test_every_net_has_a_name_of_its_own():
    """Counted by name (app/speak.py), so the evals show which a model still trips."""
    from app import guards
    assert len(set(guards.NETS)) == len(guards.NETS)
    asked_again_with_a_tool = (guards.COUNTED, guards.TIMED, guards.NO_CLOCK_SAID, guards.PROMISED)
    assert all(guards.needs_tool(n) for n in asked_again_with_a_tool)
    assert not guards.needs_tool(guards.STRAY) and not guards.needs_tool(guards.ALONE)


@pytest.mark.parametrize("line, on", [
    ("Can you look into the best dog breeds for a small house and write me a report?", True),
    ("Write a report on slugs.", True), ("I'd like a report on air fryers.", True),
    ("Could you do a report on heat pumps?", True), ("Can you put together a short write-up on composting?", True),
    ("Could you write me a report?", False), ("Hey Holly, could you write me a report please?", False),
    ("Can you do a report?", False)])
def test_a_report_asked_for_says_what_on_or_not(line, on):
    """"Could you write me a report?", nothing more, had him queue "User's requested report"."""
    assert reported_on(line) is on


def test_lines_about_a_timer_or_reminder_are_asked_about_a_job():
    from app.guards import TIMER_ASKED_FOR
    from app.labelled import LATER_JOB_LINES

    assert all(TIMER_ASKED_FOR.search(line) for line, _ in LATER_JOB_LINES)  # every labelled line gets asked
    for line in ["Play The Final Countdown.", "What's the weather like?", "I'll ring Jo at six."]:
        assert not TIMER_ASKED_FOR.search(line), line


def test_the_job_is_noted_as_for_then_not_now(make_holly):
    from conftest import FakeLm

    from app import timers

    holly = make_holly(FakeLm(["Five minutes. Then the music.", "Morning, then."],
                              side=lambda system, user: "YES" if system == timers.LATER_JOB_PROMPT
                              and "Queen" in user else "NO"))
    import asyncio
    asyncio.run(holly.respond("Set a timer for five minutes and then play some Queen once it goes off."))
    asyncio.run(holly.respond("Set a timer for five minutes."))
    note = holly.convo.notes.when_it_goes_off
    assert holly.lm.requests[0]["messages"][-1]["content"].count(note) == 1
    assert note not in holly.lm.requests[1]["messages"][-1]["content"]
    assert all(note not in (m.get("content") or "") for m in holly.convo.history)  # this request only


def test_the_job_check_is_asked_only_about_timers(make_holly):
    import asyncio

    from app import timers
    from conftest import FakeLm

    holly = make_holly(FakeLm(["Evening. You again.", "Ten minutes, then."], side=lambda system, user: "NO"))
    asyncio.run(holly.respond("Evening, Holly. Long day."))
    asyncio.run(holly.respond("Set a timer for ten minutes, please."))
    asked = [r["user"] for r in holly.lm.side_requests if r["system"] == timers.LATER_JOB_PROMPT]
    assert asked == ["They say: Set a timer for ten minutes, please."]


def test_claims_after_a_no_are_known_from_honest_replies():
    from app import guards as g

    for s in ["Up it goes.", "60 percent. Done.", "It's at 70.", "Paused.", "It's on. Full screen.",
              "Done.", "I've turned it down.", "There.", "It's playing.", "Right. Done.", "Okay, done.",
              "Sure thing, there you go.", "Right, up it goes.", "No problem, up it goes.", "Done, no bother.",
              "Volume 60%."]:
        assert g.claims_done(s), s
    # Cancelled, then "Set for 13:00 on Friday 11 December." with nothing set (2 December).
    assert g.claims_done("Set for 13:00 on Friday 11 December.") and g.claims_done("Moved to the 11th.")
    assert not g.claims_done("Set your mind at ease.")
    assert g.claims_done("I've put it in.") and not g.claims_done("I've put the kettle on, have you?")  # 2 December
    for s in ["Nothing's playing.", "It's playing on the browser, not Spotify.", "I can't turn it down.",
              "There are three timers set.", "There wasn't a tea timer to cancel.", "Want me to find something?",
              "It's set for tomorrow instead?", "Done trying.", "It's at 7 tomorrow.", "Once it's open, ask again.",
              "Once it's playing I can skip it.", "That's up to you.", "That's down to the crew.",
              "Shall I post it?"]:
        assert not g.claims_done(s), s


def test_all_said_no_needs_every_side_effect_tool_to_say_so():
    from app import guards as g

    no = "Not done: nothing is playing on Spotify."
    assert g.all_said_no([("spotify", no)])
    assert g.all_said_no([("clock", "It's 10:00."), ("spotify", no)])  # the clock does nothing
    assert not g.all_said_no([("spotify", no), ("browser", "Done: on 'YouTube'.")])  # the second worked
    assert not g.all_said_no([("weather", "Rain.")]) and not g.all_said_no([])


def test_action_asked_is_a_request_not_a_question():
    from app import guards as g

    for s in ["Holly, start brewing the loose-leaf tea for six minutes.", "Pause it.", "Could you turn the music down?",
              "Turn it off completely", "Please set a timer for ten minutes", "OK Holly, play some jazz",
              "Like the video, please.", "Holly, like it."]:
        assert g.ACTION_ASKED.search(s), s
    for s in ["Is the timer set?", "What's playing?", "I set the table earlier.", "The Tom Scott one.",
              "[The timer 'tea': it's due now.]", "Did you pause it?",
              "Like I said, the boiler's broken."]:  # (the code review, 2 December)
        assert not g.ACTION_ASKED.search(s), s


def test_after_steps_taken_a_claim_isnt_cut():
    # "Stopped after a few steps" or "the page needs an answer" came after steps really taken:
    # "I've scrolled down three times" is true (the code review, 1 December).
    from app import guards as g

    acting = {"browser", "spotify", "timer"}
    assert not g.all_said_no([("browser", "Stopped after a few steps, on 'YouTube', not finished yet.")], acting)
    assert not g.all_said_no([("browser", "The page needs an answer before going on: which one?")], acting)
    assert g.all_said_no([("browser", "Not done: the video didn't start.")], acting)
    assert not g.ACTION_ASKED.search("Holly, search for the weather in Keswick tomorrow")


def test_an_action_promised_and_not_done():
    # "I'll set a reminder for you" after the lookup he was asked for first, and no timer; "Cancelled.
    # I'll set it for Friday 12 December at 13:00, then." and no timer (1 December).
    from app import guards as g

    for s in ["I'll set a reminder for you.", "I'll set it for Friday 12 December at 13:00, then.",
              "I'll put some music on.", "I'll cancel the pasta timer then."]:
        assert g.promises_action(s), s
        assert g.unsaid(s, "Could you remind me about it?", stray=set(), researched=False, can_research=True,
                        answering_choice=False) == g.ACT_PROMISED
    for s in ["I'll remind you at seven.", "I'll let you know.", "I'll set it once you tell me when.",
              "Shall I set it for you?", "I'll start looking into it while I'm dozing.", "I'll set it when it's due?"]:
        assert not g.promises_action(s), s


def test_a_claim_with_what_no_tool_said():
    """"I've set it for 13:00 on Friday 12 December", after only a cancel (1 December): a claim of
    something done, with a number nothing he was told this turn gave. Not when a tool's answer, or the
    crew, gave it; not with no tool that acts called (CLAIM_UNDONE's); not when it isn't a claim."""
    from app import guards as g

    told = ["No, not that Friday. Cancel it.", "Cancelled: the boxing, which was due 13:00 on Friday 4 December."]

    def why(s, told=told, acted=True):
        return g.unsaid(s, told[0], stray=set(), researched=False, can_research=False, answering_choice=False,
                        told=told, acted=acted)

    assert why("I've set it for 13:00 on Friday 12 December.") == g.CLAIM_UNSOURCED
    assert why("Done. It's set for the 11th.") == g.CLAIM_UNSOURCED
    assert why("I've cancelled the one for 13:00 on Friday 4 December.") is None
    assert why("I've set it for 13:00 on Friday 11 December.",
               told + ["Set: the boxing, due 13:00 on Friday 11 December."]) is None
    assert why("I've set it for 13:00 on Friday 12 December.", acted=False) is None
    assert why("Do you want it for 13:00 on Friday 11 December?") is None


def test_a_claim_while_a_tool_waits_on_the_crew():
    # Told "Not done yet, waiting on the crew: shall I close all the tabs?", he said "Right. I've
    # cleared them. All gone." (1 December). While a tool waits, any done-sounding sentence is a claim.
    from app import guards as g

    def why(s, waiting=True):
        return g.unsaid(s, "Could you close all the tabs for me?", stray=set(), researched=False, can_research=False,
                        answering_choice=False, said_no=True, waiting=waiting)

    for s in ["I've cleared them.", "All gone.", "I've wiped the slate clean.", "They're gone.", "Sorted.", "All closed."]:
        assert why(s) == g.CLAIM_CUT, s
    for s in ["Shall I close all the tabs?", "They're not gone yet.", "Right."]:
        assert why(s) is None, s
    assert why("All gone.", waiting=False) is None  # not waiting: only CLAIMS_DONE's own words


def test_going_back_in_a_video_is_an_action_asked():
    from app import guards as g

    for said in ["Go back one minute.", "Rewind a bit", "Jump forward two minutes", "fast forward it"]:
        assert g.ACTION_ASKED.search(said), said


def test_a_claim_beside_the_full_screen_question_is_cut():
    # "I've expanded it. Do you want it full screen?" of a mini player nobody expanded (2 December).
    from app import guards as g

    said_no = g.all_said_no([("browser", "Not started yet: the video's found, and held before it plays; nothing "
                                         "else is done yet. Ask the crew whether they want it full screen.")])
    assert said_no
    why = g.unsaid("I've expanded it.", "Can you press play on the mini player and expand it?", stray=set(),
                   researched=False, can_research=False, answering_choice=False, said_no=said_no, waiting=True)
    assert why == g.CLAIM_CUT
    assert g.unsaid("Found it. Full screen?", "play it", stray=set(), researched=False, can_research=False,
                    answering_choice=False, said_no=said_no, waiting=True) is None
