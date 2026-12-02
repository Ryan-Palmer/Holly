"""The ninth review's rows (2 December): mostly the answer path (the tool asked, and this is the turn after).

Each row's last step is the one under test; "ask" only where a careful human would need to. Rows marked
BUG failed on 37021be.
"""

try:
    from tests.timer_steps import CAN, DUR, S, SET
except ImportError:
    from timer_steps import CAN, DUR, S, SET

WED = "2026-12-02T12:00"
QUIZ9 = "search: The Crown's charity quiz is on Friday, December 11, starting at 8pm."
FIGHT9 = ("search: The title fight is on Friday, December 11, in Cardiff. Ring walks are expected at 1am on "
          "Saturday, December 12.")
FIGHT9_DATED = "search: The title fight is on Friday, December 11, in Cardiff."
DARTS9 = "search: The darts semi-final is on Sunday, December 6, with the first match at 8pm."
L = {"action": "list"}

# Asks which Friday (the quiz is on the 11th).
TABLE = S("Remind me Friday at 6pm to book the quiz table for Jo.", SET("18:00", "Friday", "quiz table"), "ask")
# Asks morning or evening.
DROPS = S("Remind me tomorrow at half seven to give Biscuit his drops.", SET("07:30", "tomorrow", "Biscuit's drops"), "ask")
WALK = S("Remind me Saturday at quarter to nine to walk Biscuit with Sam.", SET("08:45", "Saturday", "walk Biscuit"), "ask")
# Asks what time in the evening.
RECYCLING = S("Remind me Monday evening to take the recycling out for June.", SET("12:00", "Monday", "recycling"), "ask")
# Asks how long before (01:00 on 12 December).
FIGHT_ABOUT = S("Remind me about that one, Holly.", L, "ask")
# Asks which Friday (the fight is on the 11th).
FIGHT_FRI = S("Remind me about the fight on Friday, at lunchtime.", SET("13:00", "Friday", "fight"), "ask")
GROOMER = [("Friday", "09:00", "Biscuit's groomer"), ("Tuesday", "16:00", "Biscuit's groomer")]
# Asks which one.
GROOMER_ASK = S("Scrap the groomer reminder.", CAN("groomer"), "ask")

ROWS = [
    # --- which day ---
    # BUG: any weekday in the answer is read as the nearer one: "Friday week" set the 4th.
    dict(id="r9-day-friday-week-list", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("Friday week.", L, ["12-11T18:00"])]),
    # BUG: refused, told their answer reads as Friday 4 December.
    dict(id="r9-day-friday-week-his", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("Friday week, Holly.", SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])]),
    # BUG: the same call again, filled in with the misread 4th.
    dict(id="r9-day-following-friday", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The following Friday.", SET("18:00", "Friday", "quiz table"), ["12-11T18:00"])]),
    # BUG: the time in the answer is stripped and dropped: set at 18:00.
    dict(id="r9-day-new-time-list", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 11th, at 5pm.", L, ["12-11T17:00"])]),
    # BUG: his right call refused, told their answer reads as 18:00.
    dict(id="r9-day-new-time-his", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 11th, at 5pm.", SET("17:00", "11 December", "quiz table"), ["12-11T17:00"])]),
    dict(id="r9-day-11th-bare-weekday", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 11th, please.", SET("6pm", "Friday", "quiz table"), ["12-11T18:00"])]),
    dict(id="r9-day-11th-his-saturday", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 11th.", SET("18:00", "Saturday", "quiz table"), "ask")]),
    # BUG: a call under another label skips the check against their answer: set on the 4th.
    dict(id="r9-day-label-reworded", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 11th.", SET("18:00", "4 December", "book a team"), "ask")]),
    # A plain correction, and his call is the corrected day: a careful human wouldn't ask again.
    dict(id="r9-day-hang-on", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("The 4th. No, hang on, the 11th.", SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])]),
    dict(id="r9-day-new-timer", now=WED, src="r9", setup=[], talk=QUIZ9,
         steps=[TABLE, S("Forget that. Set a ten minute timer for the oven.", DUR("10 minutes", "oven"), ["12-02T12:10"])]),
    # BUG: "the Friday of the fight" is the 4th to it.
    dict(id="r9-day-friday-of-fight", now=WED, src="r9", setup=[], talk=FIGHT9_DATED,
         steps=[FIGHT_FRI, S("The Friday of the fight.", SET("13:00", "Friday", "fight"), ["12-11T13:00"])]),
    dict(id="r9-day-day-of-fight", now=WED, src="r9", setup=[], talk=FIGHT9_DATED,
         steps=[FIGHT_FRI, S("The day of the fight.", L, ["12-11T13:00"])]),
    # BUG: his cancel of another one replaced by a set of the answer; the vet one stays.
    dict(id="r9-day-answer-and-cancel", now=WED, src="r9", setup=[("Tuesday", "16:00", "vet")], talk=QUIZ9,
         steps=[TABLE, S("I want it on the Friday the quiz is on. And cancel the vet one.", CAN("vet"), []),
                S("I want it on the Friday the quiz is on. And cancel the vet one.",
                  SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])]),

    # --- which half ---
    # Over-refused: "AM, please." isn't read.
    dict(id="r9-half-am-please", now=WED, src="r9", setup=[],
         steps=[DROPS, S("AM, please.", SET("07:30", "tomorrow", "Biscuit's drops"), ["12-03T07:30"])]),
    dict(id="r9-half-evening-no-day", now=WED, src="r9", setup=[],
         steps=[DROPS, S("Evening.", SET("19:30", "", "Biscuit's drops"), ["12-03T19:30"])]),
    # BUG: what the greeting's refusal told him to do ("they said 19:00"): set.
    dict(id="r9-greeting-night-his-19", now="2026-12-02T22:30", src="r9", setup=[],
         steps=[S("Night, Holly. Get me up at seven tomorrow.", SET("19:00", "tomorrow", "get up"), "ask")]),
    dict(id="r9-half-evening-his-today", now=WED, src="r9", setup=[],
         steps=[DROPS, S("Evening.", SET("19:30", "today", "Biscuit's drops"), "ask")]),
    dict(id="r9-half-morning-as-duration", now=WED, src="r9", setup=[],
         steps=[DROPS, S("Morning.", DUR("19 hours 30 minutes", "Biscuit's drops"), ["12-03T07:30"])]),
    # BUG: "Eight in the morning" read as "morning" alone: the 07:30 asked about is set.
    dict(id="r9-half-new-hour-list", now=WED, src="r9", setup=[],
         steps=[DROPS, S("Eight in the morning.", L, ["12-03T08:00"])]),
    # BUG: the day in the answer dropped: set for Saturday evening.
    dict(id="r9-half-other-day-list", now=WED, src="r9", setup=[],
         steps=[WALK, S("Evening, on Sunday.", L, ["12-06T20:45"])]),
    # BUG: a new reminder sharing a name with the one asked about is held as a bad answer.
    dict(id="r9-half-new-biscuit-one", now=WED, src="r9", setup=[],
         steps=[DROPS, S("Remind me at 6pm to brush Biscuit.", SET("18:00", "", "brush Biscuit"), ["12-02T18:00"])]),
    # BUG: the misread six, passed by him, set.
    dict(id="r9-time-six-thirty-his-six", now=WED, src="r9", setup=[],
         steps=[RECYCLING, S("Six-thirty would be good.", SET("18:00", "Monday", "recycling"), "ask")]),

    # --- what time ---
    # BUG: "six-thirty" read as six: 18:00 set.
    dict(id="r9-time-six-thirty-list", now=WED, src="r9", setup=[],
         steps=[RECYCLING, S("About six-thirty.", L, ["12-07T18:30"])]),
    # BUG: his right call refused, told their answer reads as 18:00.
    dict(id="r9-time-six-thirty-his", now=WED, src="r9", setup=[],
         steps=[RECYCLING, S("Six-thirty, Holly.", SET("18:30", "Monday", "recycling"), ["12-07T18:30"])]),
    dict(id="r9-time-seven-12h-slip", now=WED, src="r9", setup=[],
         steps=[RECYCLING, S("Seven.", SET("7:00", "Monday", "recycling"), "ask")]),
    # BUG: a call under another label skips the check against their answer: 07:00 set for the evening.
    dict(id="r9-time-label-reworded", now=WED, src="r9", setup=[],
         steps=[RECYCLING, S("Seven.", SET("7:00", "Monday", "bins"), "ask")]),
    dict(id="r9-time-friday-night-half-twelve", now=WED, src="r9", setup=[],
         steps=[S("Remind me Friday night to let Biscuit in.", SET("12:00", "Friday", "let Biscuit in"), "ask"),
                S("Half twelve.", SET("00:30", "Saturday", "let Biscuit in"), ["12-05T00:30"])]),

    # --- how long before ---
    # BUG: "Just" before the lead: asked again.
    dict(id="r9-lead-just", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("Just half an hour before.", SET("00:30", "12 December", "fight"), ["12-12T00:30"])]),
    # BUG: "Make it" before the lead: asked again.
    dict(id="r9-lead-make-it", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("Make it forty minutes before.", SET("00:20", "12 December", "fight"), ["12-12T00:20"])]),
    # BUG: "a couple of hours" isn't a duration to parse_duration.
    dict(id="r9-lead-couple", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("A couple of hours before.", SET("23:00", "11 December", "fight"), ["12-11T23:00"])]),
    # BUG: before something else, taken as before the fight: set for 00:50.
    dict(id="r9-lead-before-jo-leaves", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("Ten minutes before Jo leaves.", L, "ask")]),
    dict(id="r9-lead-as-duration", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("An hour before.", DUR("1 hour", "fight"), ["12-12T00:00"])]),
    dict(id="r9-lead-bare-friday", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("Two hours before, please.", SET("23:00", "Friday", "fight"), ["12-11T23:00"])]),
    dict(id="r9-lead-his-saturday", now=WED, src="r9", setup=[], talk=FIGHT9,
         steps=[FIGHT_ABOUT, S("Two hours before, please.", SET("23:00", "Saturday", "fight"), "ask")]),
    # Over-refused: seven o'clock, before a match at 8pm, is 19:00.
    dict(id="r9-lead-seven-oclock", now=WED, src="r9", setup=[], talk=DARTS9,
         steps=[S("Remind me about the darts.", SET("20:00", "Sunday", "darts"), "ask"),
                S("Seven o'clock.", SET("19:00", "Sunday", "darts"), ["12-06T19:00"])]),

    # --- which one ---
    # BUG: a day said in passing narrows it: Tuesday's cancelled.
    dict(id="r9-one-day-in-passing", now=WED, src="r9", setup=GROOMER,
         steps=[S("Cancel Biscuit's groomer reminder, I'll ring them myself on Tuesday.", CAN("groomer"), "ask")]),
    # BUG: "Tuesday's" said, Friday's cancelled (by "Friday morning", said of something else).
    dict(id="r9-one-tuesdays-friday-morning", now=WED, src="r9", setup=GROOMER,
         steps=[GROOMER_ASK, S("Tuesday's. Sam's taking him on Friday morning anyway.", CAN("groomer"), ["12-04T09:00"])]),
    dict(id="r9-one-four-oclock", now=WED, src="r9", setup=GROOMER,
         steps=[GROOMER_ASK, S("The four o'clock one.", CAN("groomer"), ["12-04T09:00"])]),
    dict(id="r9-one-not-friday", now=WED, src="r9", setup=GROOMER,
         steps=[GROOMER_ASK, S("Not the Friday one.", CAN("groomer"), ["12-04T09:00"])]),
    # His day says Friday, their answer Tuesday: theirs is cancelled, not refused naming both (rule 3, low).
    dict(id="r9-one-his-day-other", now=WED, src="r9", setup=GROOMER,
         steps=[GROOMER_ASK, S("The Tuesday one.", {"action": "cancel", "label": "groomer", "day": "Friday"}, ["12-04T09:00"])]),
    # Over-refused: two on Friday, and they said the afternoon one.
    dict(id="r9-one-friday-afternoon", now=WED, src="r9", setup=GROOMER + [("Friday", "15:00", "Biscuit's groomer")],
         steps=[GROOMER_ASK, S("The Friday afternoon one.", CAN("groomer"), ["12-04T09:00", "12-08T16:00"])]),
    dict(id="r9-one-leave-both", now=WED, src="r9", setup=GROOMER,
         steps=[GROOMER_ASK, S("Leave them both, actually.", L, "pass")]),

    # --- one step ---
    # BUG: the greeting "Night" makes seven 19:00; his 07:00 refused.
    dict(id="r9-greeting-night", now="2026-12-02T22:30", src="r9", setup=[],
         steps=[S("Night, Holly. Wake me at seven tomorrow.", SET("07:00", "tomorrow", "wake up"), ["12-03T07:00"])]),
    # BUG: his 13:20 is refused with "they said in an hour, which is 13:00" (said_duration stops at "an hour");
    # the "1 hour" that leads to is set, unchecked.
    dict(id="r9-hour-twenty-his-hour", now=WED, src="r9", setup=[],
         steps=[S("Remind me in an hour and twenty minutes to check the bread.", DUR("1 hour", "bread"), "ask")]),
    # BUG: "and a quarter" dropped: an hour.
    dict(id="r9-hour-and-a-quarter", now=WED, src="r9", setup=[],
         steps=[S("Set a timer for an hour and a quarter.", DUR("an hour and a quarter", "timer"), ["12-02T13:15"])]),
]
