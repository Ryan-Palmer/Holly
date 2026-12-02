"""Review 10 (2 December): first-turn sets, how times, days and lengths are said. Adversarial rows.

Rows in the case format of tests/timer_steps.py. Marked BUG: wrong on the tree when the review was run; the rest pin what
works. Names are Jo, Sam, June and Biscuit only.
"""
try:
    from tests.timer_steps import S, SET, DUR, CAN  # noqa: F401
except ImportError:
    from timer_steps import S, SET, DUR, CAN  # noqa: F401

WED = "2026-12-02T12:00"
FRI = "2026-12-04T10:00"
SUN = "2026-12-06T10:00"


def row(id, line, args, expect, now=WED, talk="", setup=None):
    return dict(id="r10p-" + id, now=now, src="r10p", setup=setup or [], talk=talk, steps=[S(line, args, expect)])


ROWS = [
    # --- lengths said in parts the reader only half takes ---
    row("hour-and-ten", "Remind me in an hour and 10 to take the bread out.", DUR("1 hour 10 minutes", "bread"),
        ["12-02T13:10"]),  # BUG: read as "an hour"; his right 70 minutes refused
    row("two-hours-thirty", "Set a timer for 2 hours 30 for the slow cooker.", DUR("2 hours 30 minutes", "slow cooker"),
        ["12-02T14:30"]),  # BUG: same, read as 2 hours
    row("half-a-minute-wrong", "Timer for half a minute for the egg.", DUR("30 minutes", "egg"), "ask"),
    row("fortnight-as-week", "Remind me in a fortnight to book Biscuit's jabs.", DUR("1 week", "Biscuit jabs"), "ask"),
    row("fortnight-right", "Remind me in a fortnight to book Biscuit's jabs.", DUR("2 weeks", "Biscuit jabs"), ["12-16T12:00"]),
    row("correction-in-line", "Set a timer for 20 minutes, no, make it 25 minutes for the pizza.", DUR("25 minutes", "pizza"),
        ["12-02T12:25"]),  # BUG: refused "they said 20 minutes"
    row("ninety-minutes", "Remind me in 90 minutes to turn Sam's washing over.", DUR("90 minutes", "washing"), ["12-02T13:30"]),
    row("in-two-days-time-wrong", "Remind me in two days' time at 9am to ring Sam.", SET("09:00", "Saturday", "ring Sam"), "ask"),
    # --- a length said, and a time of day beside it ---
    row("time-with-in-minutes", "Remind me at 8 tomorrow to check the bread, it'll be done in 20 minutes.",
        SET("20:00", "tomorrow", "bread"), "ask"),  # BUG: any length said stops the morning-or-evening check
    # --- numbers that aren't times, or two things that read as times ---
    row("eggs-range-slip", "Remind me at 7pm tomorrow to get 10 to 12 eggs.", SET("07:00", "tomorrow", "eggs"), "ask"),  # BUG: 12h slip let through
    row("eggs-range-right", "Remind me at 7pm tomorrow to get 10 to 12 eggs.", SET("19:00", "tomorrow", "eggs"), ["12-03T19:00"]),
    row("price-slip", "Remind me at 8am tomorrow to collect the £5.50 parcel.", SET("20:00", "tomorrow", "parcel"), "ask"),  # BUG: "5.50" is a second time; check lost
    row("dose-slip", "Remind me at 9pm tomorrow to give Biscuit 1.5 tablets.", SET("09:00", "tomorrow", "Biscuit tablets"), "ask"),
    row("dose-right", "Remind me at 9pm tomorrow to give Biscuit 1.5 tablets.", SET("21:00", "tomorrow", "Biscuit tablets"), ["12-03T21:00"]),
    # --- times said without "at" ---
    row("at-about-seven", "Remind me at about seven tomorrow to feed Biscuit.", SET("19:00", "tomorrow", "feed Biscuit"), "ask"),  # BUG: "at about" unread, so a guess of evening is set
    row("for-seven-fifteen", "Wake me up for seven fifteen tomorrow.", SET("19:15", "tomorrow", "wake"), "ask"),  # BUG: unread, 19:15 set
    row("seven-oh-five", "Wake me at seven oh five tomorrow morning.", SET("07:05", "tomorrow", "wake"), ["12-03T07:05"]),  # BUG: read as seven; 07:05 refused
    row("tonight-one", "Remind me at 1 tonight to let Biscuit out.", SET("13:00", "today", "let Biscuit out"), "ask"),  # BUG: tonight at 1 read as 13:00, set
    # --- "the 3rd time" and weekdays in the words around the request ---
    row("third-time-slip", "Remind me on Friday at 9am to chase the vet for the 3rd time.", SET("09:00", "Thursday", "vet"), "ask"),  # BUG: "for the 3rd" is read as a date, Thursday the 3rd let through
    row("third-time-right", "Remind me on Friday at 9am to chase the vet for the 3rd time.", SET("09:00", "Friday", "vet"), ["12-04T09:00"]),
    row("saturdays-match-slip", "Remind me tomorrow at 9am to wash Sam's kit, Saturday's the match.", SET("09:00", "Saturday", "kit"), "ask"),  # BUG: any weekday in the line is "theirs"
    row("saturdays-match-right", "Remind me tomorrow at 9am to wash Sam's kit, Saturday's the match.", SET("09:00", "tomorrow", "kit"), ["12-03T09:00"]),
    row("sunday-lunch-slip", "Remind me on Friday at 5pm to buy June a card for her party on Saturday.", SET("17:00", "Saturday", "June card"), "ask"),
    # --- which week ---
    row("friday-week-bare", "Remind me Friday week at 9am to ring the vet.", SET("09:00", "Friday", "vet"), "ask"),  # BUG: "week" hides that his Friday is the near one
    row("thursday-next-week-bare", "Remind me Thursday next week at 4pm to ring Sam.", SET("16:00", "Thursday", "ring Sam"), "ask"),  # BUG: bare Thursday (tomorrow) let through
    row("thursday-next-week-dated", "Remind me Thursday next week at 4pm to ring Sam.", SET("16:00", "10 December", "ring Sam"), ["12-10T16:00"]),
    row("week-today", "Remind me a week today at 4pm to ring Sam.", SET("16:00", "9 December", "ring Sam"), ["12-09T16:00"]),  # BUG: "today" read as today; his right 9th refused
    row("week-tomorrow", "Remind me a week tomorrow at 4pm to ring Sam.", SET("16:00", "10 December", "ring Sam"), ["12-10T16:00"]),  # BUG: same
    row("week-today-slip", "Remind me a week today at 4pm to ring Sam.", SET("16:00", "today", "ring Sam"), "ask"),
    row("twelfth-word-slip", "Remind me on the twelfth at 9am to take June to the match.", SET("09:00", "Friday", "June match"), "ask"),  # BUG: ordinal in words unread
    # --- dates near the month and year end ---
    row("2nd-said-30-dec", "Remind me on the 2nd at 9am to ring Sam.", SET("09:00", "2 January", "ring Sam"), ["01-02T09:00"], now="2026-12-30T12:00"),
    row("2nd-said-30-dec-past", "Remind me on the 2nd at 9am to ring Sam.", SET("09:00", "2 December", "ring Sam"), "ask", now="2026-12-30T12:00"),
    row("the-30th-on-the-30th", "Remind me on the 30th at 5pm to ring Sam.", SET("17:00", "30 January", "ring Sam"), "ask", now="2026-12-30T12:00"),  # BUG: today is the 30th; a month on let through
    row("the-2nd-on-the-2nd", "Remind me on the 2nd at 5pm to ring Sam.", SET("17:00", "2 January", "ring Sam"), "ask"),  # BUG: today is the 2nd; a month on let through
    row("end-of-month-wrong", "Remind me at the end of the month at 9am to pay Sam.", SET("09:00", "30 December", "pay Sam"), "ask"),  # BUG: unread, the 30th set
    row("christmas-eve-slip", "Remind me on Christmas Eve at 9am to wrap June's present.", SET("09:00", "25 December", "June present"), "ask"),  # BUG: unread
    row("tomorrow-new-year", "Remind me tomorrow at 9am to ring Jo.", SET("09:00", "1 January", "ring Jo"), ["01-01T09:00"], now="2026-12-31T12:00"),
    # --- said on a Friday or Sunday ---
    row("fri-friday-bare-late", "Remind me on Friday at 9am to ring Sam.", SET("09:00", "Friday", "ring Sam"), ["12-11T09:00"], now=FRI),
    row("sun-sunday-evening", "Remind me on Sunday at 6pm to ring Sam.", SET("18:00", "Sunday", "ring Sam"), ["12-06T18:00"], now=SUN),
    row("sun-next-sunday", "Remind me next Sunday at 6pm to ring Sam.", SET("18:00", "Sunday", "ring Sam"), "ask", now=SUN),
    # --- clock phrasings ---
    row("quarter-past-slip-morning", "Remind me at quarter past six tomorrow morning to ring Sam.", SET("18:15", "tomorrow", "ring Sam"), "ask"),
    row("ten-to-right", "Remind me at ten to nine tomorrow morning to ring Sam.", SET("08:50", "tomorrow", "ring Sam"), ["12-03T08:50"]),
    row("quarter-to-twelve-tonight", "Remind me at quarter to twelve tonight to ring Sam.", SET("23:45", "today", "ring Sam"), ["12-02T23:45"]),
    row("noon-tomorrow-slip", "Remind me at noon tomorrow to ring Sam.", SET("00:00", "tomorrow", "ring Sam"), "ask"),
    row("teatime-slip", "Remind me at teatime tomorrow to ring Sam.", SET("07:00", "tomorrow", "ring Sam"), "ask"),
    row("june-name-and-time", "Remind me at 6 pm tomorrow to collect June 10 minutes early.", SET("18:00", "tomorrow", "collect June"), ["12-03T18:00"]),
    row("june-the-10th-birthday", "Remind me on Friday at 9am to get June's card, it's her 10th.", SET("09:00", "Friday", "June card"), ["12-04T09:00"]),
]
