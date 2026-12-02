"""Review 9s (2 December): first-turn sets, phrasings and the day/time/duration/"before" checks.

Rows in the case format of tests/timer_cases.py. The ones marked BUG were wrong (or an extra question) on 37021be
when the review was run; the rest pin what already works. Names are Jo, Sam, June and Biscuit only.
"""
try:
    from tests.timer_steps import S, SET, DUR, CAN  # noqa: F401
except ImportError:
    from timer_steps import S, SET, DUR, CAN  # noqa: F401

WED = "2026-12-02T12:00"
FRI = "2026-12-04T10:00"
MATCH = "search: Sam's team kick off at 3pm on Saturday at the Riverside."
FILM = "search: The film starts at 8pm tonight at the Odeon."
PANTO = "search: Doors open at 6.30pm for the panto on Friday, December 11. Curtain up at 7.30pm."
GIG = "search: The gig is on Thursday, December 3. It starts at 20:00."
CONCERT = "search: The concert begins at half past seven on Saturday."

ROWS = [
    # --- am/pm said with dots or a word hour ("at 7 p.m." was asked morning-or-evening) ---
    dict(id="r9s-pm-dotted", now=WED, src="r9s", setup=[],  # BUG: asked
         steps=[S("Remind me at 7 p.m. tomorrow to feed Biscuit.", SET("19:00", "tomorrow", "feed Biscuit"), ["12-03T19:00"])]),
    dict(id="r9s-am-dotted", now=WED, src="r9s", setup=[],  # BUG: asked
         steps=[S("Remind me at 7 a.m. tomorrow to ring Sam.", SET("07:00", "tomorrow", "ring Sam"), ["12-03T07:00"])]),
    dict(id="r9s-pm-word-hour", now=WED, src="r9s", setup=[],  # BUG: asked
         steps=[S("Remind me at seven pm tomorrow to text Jo.", SET("19:00", "tomorrow", "text Jo"), ["12-03T19:00"])]),
    dict(id="r9s-thirty-five", now=WED, src="r9s", setup=[],  # BUG: refused as "they said 08:30"
         steps=[S("Remind me at eight thirty-five tomorrow morning to ring Jo.", SET("08:35", "tomorrow", "ring Jo"),
                  ["12-03T08:35"])]),
    dict(id="r9s-quarter-to-bare", now=WED, src="r9s", setup=[],
         steps=[S("Remind me at quarter to eight tomorrow to ring Sam.", SET("07:45", "tomorrow", "ring Sam"), "ask")]),
    # --- the small hours and "tonight" ---
    dict(id="r9s-twelve-tonight", now=WED, src="r9s", setup=[],  # BUG: refused as "they said 12:00"
         steps=[S("Remind me at twelve tonight to check on Biscuit.", SET("00:00", "tomorrow", "check Biscuit"),
                  ["12-03T00:00"])]),
    dict(id="r9s-half-midnight", now=WED, src="r9s", setup=[],  # BUG: refused as "they said 00:00"
         steps=[S("Remind me at half past midnight tonight to check on Biscuit.", SET("00:30", "tomorrow", "check Biscuit"),
                  ["12-03T00:30"])]),
    dict(id="r9s-tonight-wrong-half", now=WED, src="r9s", setup=[],
         steps=[S("Remind me at 7.30 tonight to ring Sam.", SET("07:30", "tomorrow", "ring Sam"), "ask")]),
    dict(id="r9s-noon-midnight", now=WED, src="r9s", setup=[],
         steps=[S("Remind me at noon tomorrow to ring Sam.", SET("12:00", "tomorrow", "ring Sam"), ["12-03T12:00"]),
                S("And at midnight to check on Biscuit.", SET("00:00", None, "check Biscuit"), ["12-03T00:00", "12-03T12:00"])]),
    # --- "this Friday" on a Friday, and the like ---
    dict(id="r9s-this-friday-on-friday", now=FRI, src="r9s", setup=[],  # BUG: refused, self-contradicting text
         steps=[S("Remind me this Friday at 4pm to ring Sam.", SET("16:00", "Friday", "ring Sam"), ["12-04T16:00"])]),
    dict(id="r9s-this-wednesday-on-wednesday", now=WED, src="r9s", setup=[],  # BUG: same
         steps=[S("Remind me this Wednesday at 4pm to ring Sam.", SET("16:00", "Wednesday", "ring Sam"), ["12-02T16:00"])]),
    dict(id="r9s-next-thursday-dated", now=WED, src="r9s", setup=[],
         steps=[S("Remind me next Thursday at 4pm to ring Sam.", SET("16:00", "10 December", "ring Sam"), ["12-10T16:00"])]),
    dict(id="r9s-next-thursday-bare", now=WED, src="r9s", setup=[],  # SUSPECTED: set tomorrow, silently
         steps=[S("Remind me next Thursday at 4pm to ring Sam.", SET("16:00", "Thursday", "ring Sam"), "ask")]),
    dict(id="r9s-wrong-weekday", now=WED, src="r9s", setup=[],
         steps=[S("Remind me on Tuesday at 4pm to ring Sam.", SET("16:00", "Thursday", "ring Sam"), "ask")]),
    dict(id="r9s-day-after-tomorrow", now=WED, src="r9s", setup=[],
         steps=[S("Remind me the day after tomorrow at 9am to ring Jo.", SET("09:00", "Friday", "ring Jo"), ["12-04T09:00"]),
                S("Remind me the day after tomorrow at 10am to ring Sam.", SET("10:00", "3 December", "ring Sam"), "ask")]),
    # --- a day of the month said without its month ---
    dict(id="r9s-the-15th-as-tuesday", now=WED, src="r9s", setup=[],  # BUG: set 8 December
         steps=[S("Remind me on the 15th at 9am to ring Sam.", SET("09:00", "Tuesday", "ring Sam"), "ask")]),
    dict(id="r9s-the-15th-dated", now=WED, src="r9s", setup=[],
         steps=[S("Remind me on the 15th at 9am to ring Sam.", SET("09:00", "15 December", "ring Sam"), ["12-15T09:00"])]),
    dict(id="r9s-sat-the-12th-bare", now=WED, src="r9s", setup=[],  # BUG: set Saturday the 5th
         steps=[S("Remind me on Saturday the 12th at 9am to take June to the match.", SET("09:00", "Saturday", "June match"),
                  "ask")]),
    dict(id="r9s-sat-the-12th-dated", now=WED, src="r9s", setup=[],
         steps=[S("Remind me on Saturday the 12th at 9am to take June to the match.", SET("09:00", "12 December", "June match"),
                  ["12-12T09:00"])]),
    dict(id="r9s-first-monday-january", now=WED, src="r9s", setup=[],  # BUG: refused ("they said Monday...7 December")
         steps=[S("Remind me on the first Monday in January at 9am to book June's class.", SET("09:00", "4 January", "June class"),
                  ["01-04T09:00"])]),
    # --- durations ---
    dict(id="r9s-hour-thirty-at", now=WED, src="r9s", setup=[],  # BUG: refused with a wrong sum (13:00)
         steps=[S("Remind me in 1 hour 30 minutes to take the roast out.", SET("13:30", None, "roast"), ["12-02T13:30"])]),
    dict(id="r9s-hour-quarter-at", now=WED, src="r9s", setup=[],  # BUG: same
         steps=[S("Remind me in an hour and a quarter to take the roast out.", SET("13:15", None, "roast"), ["12-02T13:15"])]),
    dict(id="r9s-timer-for-as-clock", now=WED, src="r9s", setup=[],  # BUG: set 20:00
         steps=[S("Set a timer for twenty minutes for the pizza.", SET("20:00", None, "pizza"), "ask")]),
    dict(id="r9s-seconds-as-minutes", now=WED, src="r9s", setup=[],  # BUG: set 13:30
         steps=[S("Timer for ninety seconds for the eggs.", DUR("90 minutes", "eggs"), "ask")]),
    dict(id="r9s-week-duration", now=WED, src="r9s", setup=[],  # BUG: refused "needs a duration"
         steps=[S("Remind me in a week to ring Sam.", DUR("1 week", "ring Sam"), ["12-09T12:00"])]),
    dict(id="r9s-in-three-days-wrong", now=WED, src="r9s", setup=[],  # BUG: set Sunday
         steps=[S("Remind me in three days at 9am to ring Sam.", SET("09:00", "Sunday", "ring Sam"), "ask")]),
    # --- "before" something looked up ---
    dict(id="r9s-before-kickoff-event-time", now=WED, src="r9s", setup=[], talk=MATCH,  # BUG: set 15:00
         steps=[S("Remind me an hour before Sam's team kick off.", SET("15:00", "Saturday", "match"), "ask")]),
    dict(id="r9s-before-kickoff-right", now=WED, src="r9s", setup=[], talk=MATCH,
         steps=[S("Remind me an hour before Sam's team kick off.", SET("14:00", "Saturday", "match"), ["12-05T14:00"])]),
    dict(id="r9s-before-they-kick-off-dur", now=WED, src="r9s", setup=[], talk=MATCH,  # BUG: set 13:00 today
         steps=[S("Remind me an hour before they kick off.", DUR("1 hour", "match"), "ask")]),
    dict(id="r9s-before-curtain-event-time", now=WED, src="r9s", setup=[], talk=PANTO,  # BUG: set 19:30
         steps=[S("Remind me an hour before curtain up.", SET("19:30", "11 December", "panto"), "ask")]),
    dict(id="r9s-before-curtain-right", now=WED, src="r9s", setup=[], talk=PANTO,
         steps=[S("Remind me an hour before curtain up.", SET("18:30", "11 December", "panto"), ["12-11T18:30"])]),
    dict(id="r9s-before-half-past-seven", now=WED, src="r9s", setup=[], talk=CONCERT,  # BUG: set 19:30
         steps=[S("Remind me an hour before the concert.", SET("19:30", "Saturday", "concert"), "ask")]),
    dict(id="r9s-before-film-dur", now=WED, src="r9s", setup=[], talk=FILM,
         steps=[S("Remind me half an hour before the film starts.", DUR("30 minutes", "film"), "ask")]),
    dict(id="r9s-seven-for-the-gig", now=WED, src="r9s", setup=[], talk=GIG,  # BUG: refused, steers to "today"
         steps=[S("Remind me at seven for the gig.", SET("19:00", "Thursday", "gig"), ["12-03T19:00"])]),
]
