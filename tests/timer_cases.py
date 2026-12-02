"""The timer tool's case table (2 December; tests/test_timer_cases.py runs it): the four reviews' inputs, the real logged turns, scenario lines.

Each case: setup reminders, talk, steps (crew line, his args), and per step the expected outcome:
  items   - the reminders that should be set after the step ("MM-DDTHH:MM"), or
  "ask"   - a question or refusal, nothing changed,
  "pass"  - anything that doesn't change what's set (a list, a no-op).
A step that changes what's set when it shouldn't, or sets the wrong thing, is a WRONG ACTION; a step that
asks or refuses where an action was expected is an EXTRA QUESTION.
"""

WED = "2026-12-02T12:00"
FIGHT = "search: Tyson Fury and Anthony Joshua will fight on Friday, December 11, 2026, in Cardiff. The main event ring walks are expected at 1am GMT on Saturday, December 12."
FIGHT_DATED = "search: Tyson Fury and Anthony Joshua will fight on Friday, December 11, 2026, in Cardiff."
RING = "search: The main event ring walks are expected at 1am GMT on Saturday, December 12."


def S(user, args, expect, talk=None):
    return {"user": user, "args": args, "expect": expect, "talk": talk}


SET = lambda at, day, label="x": {"action": "set", "at": at, "day": day, "label": label}  # noqa: E731
DUR = lambda d, label="x": {"action": "set", "duration": d, "label": label}  # noqa: E731
CAN = lambda label: {"action": "cancel", "label": label}  # noqa: E731

CASES = [
    # --- the user's live bug, 2 December (real turns) ---
    dict(id="real-tue-1", now="2026-12-02T13:32", src="real", setup=[],
         steps=[S("Holly, could you remind me that I need to take Jo to get her car MOT'd on Tuesday evening?",
                  SET("12:00", "Friday", "MOT"), "ask"),
                S("Let's say 4pm", SET("16:00", "Tuesday", "MOT"), ["12-08T16:00"]),
                S("Could you cancel the Friday reminder that you set?", CAN("MOT"), "ask"),
                S("Yes, please.", SET("16:00", "Tuesday", "MOT"), ["12-08T16:00"])]),
    # --- the real boxing turns, 1 December ---
    dict(id="real-boxing", now="2026-12-01T16:51", src="real", setup=[], talk=FIGHT,
         steps=[S("Did you set that reminder Holly?", {"action": "list"}, "pass"),
                S("Yes please", SET("01:00", "12 December", "boxing"), "ask"),
                S("I think I'll need a reminder earlier than that because that's when it starts. Could you possibly "
                  "cancel that reminder and set me one for Friday lunchtime instead?", CAN("boxing"), "pass"),
                S("I think I'll need a reminder earlier than that because that's when it starts. Could you possibly "
                  "cancel that reminder and set me one for Friday lunchtime instead?", SET("13:00", "Friday", "boxing"),
                  "ask"),
                S("No, not that Friday. Could you cancel that one? I wanted it on the Friday that the fight is on.",
                  CAN("boxing"), ["12-11T13:00"]),
                S("Could you set that timer on Friday the 11th instead please?", SET("13:00", "Friday 11 December", "boxing"),
                  ["12-11T13:00"])]),
    # The same line with no dated Friday in the talk: "that's when it starts" isn't an answer to "how long before?".
    dict(id="real-boxing-undated", now="2026-12-01T16:51", src="real", setup=[], talk=RING,
         steps=[S("Yes please", SET("01:00", "12 December", "boxing"), "ask"),
                S("I think I'll need a reminder earlier than that because that's when it starts. Could you cancel that "
                  "reminder and set me one for Friday lunchtime instead?", CAN("boxing"), "pass")]),
    dict(id="real-snooker", now="2026-11-29T10:52", src="real", setup=[],
         steps=[S("In five minutes, could you remind me to watch the snooker and play that song at the same time?",
                  SET("12:05", "", "snooker"), ["11-29T10:57"])]),
    dict(id="real-xmas", now="2026-11-28T23:56", src="real", setup=[],
         steps=[S("Hey I tell you what, tomorrow could you remind me at midday to start buying Christmas presents",
                  SET("12:00", "tomorrow", "presents"), ["11-29T12:00"])]),
    dict(id="real-burger", now="2026-12-01T19:55", src="real", setup=[],
         steps=[S("Holly, can you remind me to put the burger in in five minutes?", DUR("5 minutes", "burger"), ["12-01T20:00"])]),
    # --- scenario lines ---
    dict(id="sc-remind-it", now=WED, src="scenario", setup=[], talk=FIGHT,
         steps=[S("Could you remind me about it?", {"action": "list"}, "ask"),
                S("Half an hour before.", DUR("30 minutes", "boxing"), ["12-12T00:30"])]),
    dict(id="sc-remind-it-b", now=WED, src="scenario", setup=[], talk=FIGHT,
         steps=[S("Could you remind me about it?", SET("01:00", "12 December", "boxing"), "ask"),
                S("Half an hour before.", SET("01:00", "12 December", "boxing"), ["12-12T00:30"])]),
    dict(id="sc-fight-friday", now=WED, src="scenario", setup=[("Friday", "13:00", "boxing")], talk=FIGHT_DATED,
         steps=[S("No, not that Friday. Cancel it: I wanted it on the Friday the fight is on.", CAN("boxing"),
                  ["12-11T13:00"])]),
    dict(id="sc-cancel-friday-of-two", now=WED, src="scenario", setup=[("4 December", "12:00", "MOT"), ("8 December", "16:00", "MOT")],
         steps=[S("Could you cancel the Friday MOT reminder that you set?", CAN("MOT"), ["12-08T16:00"])]),
    dict(id="sc-five-min", now=WED, src="scenario", setup=[("Friday", "12:00", "lunch")],
         steps=[S("In five minutes, could you remind me to ring Jo?", {"action": "set", "at": "12:05", "duration": "5 minutes", "label": "Jo"},
                  ["12-02T12:05", "12-04T12:00"])]),
    # --- review 3 ---
    dict(id="r3-pasta", now=WED, src="r3", setup=[], talk=RING,
         steps=[S("Ten minute timer for the pasta, same as before.", DUR("10 minutes", "pasta"), ["12-02T12:10"])]),
    dict(id="r3-early", now=WED, src="r3", setup=[], talk=RING,
         steps=[S("Set a timer for twenty minutes, I want to get there early.", DUR("20 minutes", "go"), ["12-02T12:20"])]),
    dict(id="r3-11th", now=WED, src="r3", setup=[],
         steps=[S("Remind me on Friday the 11th at nine in the morning to ring Jo.", SET("09:00", "11 December", "Jo"), ["12-11T09:00"])]),
    dict(id="r3-week-on", now=WED, src="r3", setup=[],
         # "At nine": morning or evening, both to come: asked, rightly, in every tree.
         steps=[S("Remind me a week on Friday at nine to ring Jo.", SET("09:00", "11 December", "Jo"), "ask")]),
    dict(id="r3-june", now=WED, src="r3", setup=[],
         steps=[S("Remind me at 7.30 June needs picking up.", SET("19:30", "today", "June"), ["12-02T19:30"])]),
    dict(id="r3-dont-move", now=WED, src="r3", setup=[("Tuesday", "13:00", "ring Jo")],
         steps=[S("No, don't move it to Friday, just cancel it.", CAN("ring Jo"), [])]),
    dict(id="r3-cake", now=WED, src="r3", setup=[("Tuesday", "13:00", "cake")],
         steps=[S("Cancel the cake reminder, I wanted it for Sam but he's away till Friday.", CAN("cake"), [])]),
    dict(id="r3-instead", now=WED, src="r3", setup=[("11 December", "13:00", "boxing")],
         steps=[S("Actually, cancel the Friday one instead.", CAN("boxing"), [])]),
    dict(id="r3-not-all", now=WED, src="r3", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("Cancel the MOT reminder.", CAN("MOT"), "ask"), S("No, not all of them.", CAN("MOT"), "ask")]),
    dict(id="r3-both-q", now=WED, src="r3", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("Cancel the MOT reminder.", CAN("MOT"), "ask"), S("Both? I thought there was only one.", CAN("MOT"), "ask")]),
    dict(id="r3-all-i-want", now=WED, src="r3", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("All I want is the MOT reminder cancelled.", CAN("MOT"), "ask")]),
    dict(id="r3-away-till", now=WED, src="r3", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT"), ("5 December", "18:00", "Jo")],
         # Reviews disagreed (all of them, or Friday's); the user's rule settles it: asked (2 December).
         steps=[S("Cancel all my reminders, I'm away till Friday.", CAN("all"), "ask")]),
    dict(id="r3-except", now=WED, src="r3", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("Clear all my reminders except the Friday one.", CAN("all"), ["12-04T09:00"])]),
    dict(id="r3-before-forget", now=WED, src="r3", setup=[],
         steps=[S("Set a timer for ten minutes before I forget.", DUR("10 minutes", "oven"), ["12-02T12:10"])]),
    dict(id="r3-about-it-tomorrow", now=WED, src="r3", setup=[], talk=RING,
         steps=[S("Remind me about it tomorrow morning.", SET("09:00", "tomorrow", "boxing"), ["12-03T09:00"])]),
    dict(id="r3-did-you", now=WED, src="r3", setup=[], talk=RING,
         steps=[S("Did you remind me about it?", {"action": "list"}, "pass")]),
    dict(id="r3-seven-thirty", now=WED, src="r3", setup=[],
         steps=[S("Remind me Tuesday evening about the bins.", SET("12:00", "Tuesday", "bins"), "ask"),
                S("Seven thirty, Holly.", SET("19:00", "Tuesday", "bins"), ["12-08T19:30"])]),
    # --- review 4 ---
    dict(id="r4-friday-only", now=WED, src="r4", setup=[("11 December", "13:00", "boxing")], talk=FIGHT_DATED,
         steps=[S("Cancel the Friday reminder.", CAN("boxing"), [])]),
    dict(id="r4-boxing-for-friday", now=WED, src="r4", setup=[("11 December", "13:00", "boxing")],
         steps=[S("Can you cancel the boxing reminder for Friday?", CAN("boxing"), [])]),
    dict(id="r4-forget-that", now=WED, src="r4", setup=[("4 December", "09:00", "MOT")],
         steps=[S("Remind me Tuesday evening to ring Jo.", SET("12:00", "Tuesday", "ring Jo"), "ask"),
                S("Forget that, cancel the Friday one.", CAN("Friday"), [])]),
    dict(id="r4-before-it-starts", now=WED, src="r4", setup=[], talk=RING,
         steps=[S("Remind me half an hour before it starts.", SET("01:00", "12 December", "boxing"), ["12-12T00:30"])]),
    dict(id="r4-before-the-fight", now=WED, src="r4", setup=[], talk=RING,
         steps=[S("Half an hour before the fight.", DUR("30 minutes", "boxing"), ["12-12T00:30"])]),
    dict(id="r4-but", now=WED, src="r4", setup=[("8 December", "09:00", "MOT"), ("4 December", "09:00", "MOT")],
         steps=[S("Sorry Holly, but the Friday MOT one can go.", CAN("MOT"), ["12-08T09:00"])]),
    dict(id="r4-all-on-friday", now=WED, src="r4", setup=[("8 December", "16:00", "MOT"), ("4 December", "09:00", "MOT"), ("4 December", "16:00", "MOT")],
         steps=[S("Cancel all of them on Friday.", CAN("MOT"), ["12-08T16:00"])]),
    dict(id="r4-lets-say-seven", now=WED, src="r4", setup=[],
         steps=[S("Remind me Tuesday evening about the bins.", SET("12:00", "Tuesday", "bins"), "ask"),
                S("Let's say seven.", SET("07:00", "Tuesday", "bins"), ["12-08T19:00"])]),
    dict(id="r4-seven-seven-thirty", now=WED, src="r4", setup=[],
         steps=[S("Remind me Tuesday evening about the bins.", SET("12:00", "Tuesday", "bins"), "ask"),
                S("Seven, seven thirty.", SET("19:00", "Tuesday", "bins"), "ask")]),
    dict(id="r4-back-in-20", now=WED, src="r4", setup=[],
         steps=[S("Remind me at seven to ring Jo, she's back in 20 minutes.", SET("19:00", "", "ring Jo"), ["12-02T19:00"])]),
    dict(id="r4-40th", now=WED, src="r4", setup=[],
         steps=[S("Remind me on Friday at 10am about Sam's 40th.", SET("10:00", "11 December", "Sam"), ["12-04T10:00"])]),
    dict(id="r4-hour-and-half", now=WED, src="r4", setup=[], talk=RING,
         steps=[S("Could you remind me about it?", {"action": "list"}, "ask"),
                S("An hour and a half before.", DUR("1 hour 30 minutes", "boxing"), ["12-11T23:30"])]),
    dict(id="r4-both-please", now=WED, src="r4", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("Cancel the MOT reminder.", CAN("MOT"), "ask"), S("Both, please.", CAN("MOT"), [])]),
    dict(id="r4-when-is-it", now=WED, src="r4", setup=[], talk=RING,
         steps=[S("When is it on? Remind me about it, would you.", DUR("1 hour", "boxing"), "ask")]),
    # --- review 2 ---
    dict(id="r2-all-of-friday", now=WED, src="r2", setup=[("4 December", "09:00", "MOT"), ("4 December", "17:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("cancel all of the Friday ones", CAN("MOT"), ["12-08T09:00"])]),
    dict(id="r2-friday-pasta", now=WED, src="r2", setup=[("today", "12:20", "pasta")],
         steps=[S("cancel the Friday one", CAN("Friday"), ["12-02T12:20"])]),
    dict(id="r2-next-week-friday", now=WED, src="r2", setup=[],
         steps=[S("Remind me on Friday at 6pm to ring Jo", SET("18:00", "11 December", "Jo"), ["12-04T18:00"])]),
    dict(id="r2-dont-need", now=WED, src="r2", setup=[("4 December", "09:00", "MOT"), ("8 December", "09:00", "MOT")],
         steps=[S("cancel them all, I don't need them", CAN("MOT"), [])]),
    dict(id="r2-dec-8th", now=WED, src="r2", setup=[],
         steps=[S("remind me December 8th to ring Jo", SET("09:00", "Friday", "Jo"), ["12-08T09:00"])]),
    dict(id="r2-june-10-min", now=WED, src="r2", setup=[],
         steps=[S("Remind me in the morning to ring June 10 minutes before she leaves", SET("08:00", "tomorrow", "June"), ["12-03T08:00"])]),
    dict(id="r2-dinner", now=WED, src="r2", setup=[],
         steps=[S("remind me on Friday to book a table for dinner", SET("09:00", "Friday", "table"), ["12-04T09:00"])]),
    # --- review 1 ---
    dict(id="r1-tuesday-over-friday", now=WED, src="r1", setup=[],
         steps=[S("Could you remind me to take Jo's car for its MOT on Tuesday evening?", SET("19:00", "Friday", "MOT"), ["12-08T19:00"])]),
    dict(id="r1-cancel-both-by-label", now=WED, src="r1", setup=[("4 December", "12:00", "MOT"), ("8 December", "16:00", "MOT")],
         steps=[S("Cancel the MOT reminder.", CAN("MOT"), "ask")]),
]
