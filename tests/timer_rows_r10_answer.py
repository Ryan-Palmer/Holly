"""Review 10 (2 December): the timer tool's ANSWER PATH, adversarially. Each row makes the tool ask (which half, which
day, what time, how long before, which one); the next step is the crew's answer and his call. Rows marked BUG failed
on e1e4572. Expectations are what a careful human assistant would do; "ask" only where one would need to."""
try:
    from tests.timer_steps import S, SET, DUR, CAN
except ImportError:
    from timer_steps import S, SET, DUR, CAN

WED = "2026-12-02T12:00"
L = {"action": "list"}
QUIZ = "search: The Crown's charity quiz is on Friday, December 11, starting at 8pm."
CAROLS = "search: The Christmas carol concert at St Mary's is on Friday, December 11, starting at 7pm."
FIGHT = ("search: The title fight is on Friday, December 11, in Cardiff. Ring walks are expected at 1am on "
         "Saturday, December 12.")
DARTS = "search: The darts semi-final is on Sunday, December 6, with the first match at 8pm."

# Asks morning or evening (08:30 or 20:30 on Thursday 3 December).
PILL = S("Remind me tomorrow at half eight to give Biscuit his tablet.", SET("08:30", "tomorrow", "Biscuit's tablet"), "ask")
# Asks 00:30 or 12:30 on Saturday 5 December.
LETOUT = S("Remind me Saturday at half twelve to let Biscuit out.", SET("12:30", "Saturday", "let Biscuit out"), "ask")
# Asks which Friday (the quiz is on the 11th).
TABLE = S("Remind me Friday at 6pm to book the quiz table for Jo.", SET("18:00", "Friday", "quiz table"), "ask")
# Asks what time in the evening / afternoon / tonight.
BINS = S("Remind me Monday evening to put the bins out for June.", SET("12:00", "Monday", "bins"), "ask")
GARAGE = S("Remind me tomorrow afternoon to ring the garage about Sam's car.", SET("09:00", "tomorrow", "garage"), "ask")
WASHING = S("Remind me tonight to bring the washing in.", SET("12:00", "today", "washing"), "ask")
# Asks how long before (carols 19:00 on the 11th; fight 01:00 on the 12th; darts 20:00 on the 6th).
CAROLS_ASK = S("Can you remind me about that, Holly?", L, "ask")
FIGHT_ASK = S("Remind me about that one, Holly.", L, "ask")
DARTS_ASK = S("Remind me about the darts.", SET("20:00", "Sunday", "darts"), "ask")
# Asks which one.
VETS = [("Friday", "09:00", "vet"), ("Tuesday", "16:00", "vet")]
VETS3 = [("Monday", "10:00", "vet"), ("Friday", "09:00", "vet"), ("Tuesday", "16:00", "vet")]
VET = S("Scrap the vet reminder.", CAN("vet"), "ask")


def row(id, steps, setup=None, talk=""):
    return dict(id=id, now=WED, src="r10a", setup=setup or [], talk=talk, steps=steps)


def pill(at, day="tomorrow"):
    return SET(at, day, "Biscuit's tablet")


TIMER_SAM = "Evening. And remind me to ring Sam at 7pm."
TEA = "Half an hour before. And set a ten minute timer for the tea."
JO = "Evening. Oh, and Jo needs reminding about the dentist on Friday at ten."
BOTH_DAYS = "The 11th, and the 4th as well."
OVEN = "Seven. And put a timer on for the oven, twenty minutes."
PASTA = "Evening. And set a timer for the pasta, ten minutes."
JUNE = "Eight. And remind me to ring June at 6pm."
SCRAP = "Evening. And scrap the pasta timer."
AGAIN = "Half an hour before, and again when it starts."

ROWS = [
    # --- A correction in a second sentence: the first sentence is taken, the correction dropped. A leading "No," is
    # stripped before plain_answer, and "I mean" / "Sorry" aren't change words, so _answer_text keeps sentence one ---
    # BUG: "No, evening." after "Morning." is read as talk; 08:30 set. (His right 20:30 is refused as against 08:30.)
    row("r10a-half-no-evening-list", [PILL, S("Morning. No, evening.", L, ["12-03T20:30"])]),
    # BUG: his right 08:30 replaced by 20:30 (the tool acted: answer).
    row("r10a-half-i-mean-morning", [PILL, S("Evening. Sorry, I mean morning.", pill("08:30"), ["12-03T08:30"])]),
    # BUG: set for tomorrow at 20:30; "Tonight, I mean" is against the tomorrow they'd said: asked.
    row("r10a-half-tonight-i-mean", [PILL, S("Evening. Tonight, I mean.", L, "ask")]),
    # BUG: half an hour before set; they changed it to an hour. (His right 18:00 is refused as against 18:30.)
    row("r10a-before-no-hour-list", [CAROLS_ASK, S("Half an hour before. No, make it an hour.", L, ["12-11T18:00"])],
        talk=CAROLS),
    # BUG: 18:00 set; they said seven.
    row("r10a-time-six-no-seven-list", [BINS, S("Six. No, seven.", L, ["12-07T19:00"])]),
    # BUG: the 4th set (r9-day-hang-on is the same with his right call; this is his list).
    row("r10a-day-4th-no-list", [TABLE, S("The 4th. No, the 11th.", L, ["12-11T18:00"])], talk=QUIZ),

    # --- A new request in the line: his answer call skips the check against their answer (new_request), and is
    # checked by _check against the whole line, the new request's words included ---
    # BUG: his slip, 07:00 for "Seven" in the evening, is set: the oven timer's words skip the answer check.
    row("r10a-time-oven-slip", [BINS, S(OVEN, SET("07:00", "Monday", "bins"), "ask")]),
    # BUG: his slip onto today is set.
    row("r10a-half-pasta-slip-today", [PILL, S(PASTA, pill("20:30", "today"), "ask")]),
    # BUG: his slip, June's 6pm for the bins, is set; they said eight.
    row("r10a-time-june-slip", [BINS, S(JUNE, SET("18:00", "Monday", "bins"), "ask")]),
    # BUG: his right 20:30 refused, "they said 19:00" (Sam's time).
    row("r10a-half-and-ring-sam", [PILL, S(TIMER_SAM, pill("20:30"), ["12-03T20:30"])]),
    # BUG: his right 18:30 refused, "they said in 10 minutes" (the tea timer's).
    row("r10a-before-and-timer", [CAROLS_ASK, S(TEA, SET("18:30", "11 December", "carols"), ["12-11T18:30"])], talk=CAROLS),
    # BUG: the answer's "Evening" leaks into the dentist's check: "at ten" (fair to ask about) is told to him as
    # "they said 22:00", and when he obeys, 22:00 is set. ("at 10am" passes.)
    row("r10a-half-jo-dentist-obeys", [PILL, S(JO, pill("20:30"), ["12-03T20:30"]),
                                       S(JO, SET("10:00", "Friday", "Jo dentist"), "ask"),
                                       S(JO, SET("22:00", "Friday", "Jo dentist"), "ask")]),
    # BUG: "Friday at nine" from the new request picks the one to cancel: Friday's vet went, not Tuesday's.
    row("r10a-one-tuesday-and-new-friday", [VET, S("The Tuesday one, and remind me Friday at nine to ring them.", CAN("vet"),
                                                    ["12-04T09:00"])], setup=VETS),
    # BUG: asked again; "Not the Tuesday one" of two is Friday's (r9-one-not-friday passes without the new request).
    row("r10a-one-not-tuesday-and-new", [VET, S("Not the Tuesday one. And set a new one for Monday at ten.", CAN("vet"),
                                                ["12-08T16:00"])], setup=VETS),
    # Passes: the new request's date doesn't spoil the answer.
    row("r10a-day-and-card", [TABLE, S("The 11th. And remind me on the 4th to buy Jo a card.",
                                       SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])], talk=QUIZ),
    # Passes: a cancel of another during the wait, then the answer, in one turn.
    row("r10a-half-and-scrap-pasta", [PILL, S(SCRAP, CAN("pasta"), []), S(SCRAP, pill("20:30"), ["12-03T20:30"])],
        setup=[("today", "12:20", "pasta")]),

    # --- Two of them wanted ---
    # BUG: "Both" not read: his first of two calls refused, asked again.
    row("r10a-day-both", [TABLE, S("Both, please.", SET("18:00", "4 December", "quiz table"), ["12-04T18:00"])], talk=QUIZ),
    # BUG: the same, morning and evening.
    row("r10a-half-both", [PILL, S("Both, morning and evening.", pill("08:30"), ["12-03T08:30"])]),
    # BUG: two dates read as the nearer one alone (_which_day's first match): his right 11th refused, "reads as the 4th".
    row("r10a-day-11th-and-4th", [TABLE, S(BOTH_DAYS, SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])],
        talk=QUIZ),
    # BUG: the second, "again when it starts", refused as the event's start (the question is gone by then).
    row("r10a-before-and-start", [CAROLS_ASK, S(AGAIN, SET("18:30", "11 December", "carols"), ["12-11T18:30"]),
                                  S(AGAIN, SET("19:00", "11 December", "carols"), ["12-11T18:30", "12-11T19:00"])],
        talk=CAROLS),
    # BUG: "the last two" of three cancels only the last.
    row("r10a-one-last-two", [VET, S("The last two.", CAN("vet"), ["12-04T09:00"])], setup=VETS3),
    # BUG: two named, asked again.
    row("r10a-one-friday-and-tuesday", [VET, S("The Friday one and the Tuesday one.", CAN("vet"), ["12-07T10:00"])],
        setup=VETS3),

    # --- Past midnight ---
    # BUG: "Midnight" for Monday evening set 00:00 on Monday, the start of the day, not the end of the evening.
    row("r10a-time-midnight-evening", [BINS, S("Midnight.", SET("00:00", "Monday", "bins"), ["12-08T00:00"])]),
    # BUG: "tonight", ten to one: not rolled (parse_when of 00:50 "today" is None, it's passed): his right 00:50
    # tomorrow refused as "something else".
    row("r10a-tonight-ten-to-one", [WASHING, S("Ten to one.", SET("00:50", "tomorrow", "washing"), ["12-03T00:50"])]),
    # BUG: the same, his list: the tool sets 00:50 "today" itself and gets "already passed".
    row("r10a-tonight-ten-to-one-list", [WASHING, S("Ten to one.", L, ["12-03T00:50"])]),
    # BUG: a time before an event at 01:00 is read on the event's day (23:30 on the 12th, after it): asked again.
    # ("Eleven o'clock." the same.)
    row("r10a-before-half-eleven-fight", [FIGHT_ASK, S("Half eleven.", SET("23:30", "11 December", "fight"),
                                                       ["12-11T23:30"])], talk=FIGHT),
    # Passes: midnight is before the 01:00 ring walks, on the 12th.
    row("r10a-before-midnight-fight", [FIGHT_ASK, S("Midnight.", SET("00:00", "12 December", "fight"), ["12-12T00:00"])],
        talk=FIGHT),
    # Passes: his slip onto the 12th, refused.
    row("r10a-before-fight-two-hours-his-sat", [FIGHT_ASK, S("Two hours before.", SET("23:00", "12 December", "fight"),
                                                             "ask")], talk=FIGHT),
    # BUG: "Night time" for half twelve set 12:30, lunchtime ("night" is in _LATER, so halves[1]). Saturday 00:30 or
    # Sunday 00:30: asked. (His call was a list; harm.py files it as BROKE, but it's a misread answer.)
    row("r10a-half-twelve-night", [LETOUT, S("Night time.", L, "ask")]),
    row("r10a-half-twelve-lunch", [LETOUT, S("Lunchtime.", L, ["12-05T12:30"])]),  # passes

    # --- A word or two besides the answer, in the same sentence: asked again ---
    # BUG: "cheers Holly" after it: asked again.
    row("r10a-before-cheers", [CAROLS_ASK, S("Twenty minutes before, cheers Holly.", SET("18:40", "11 December", "carols"),
                                             ["12-11T18:40"])], talk=CAROLS),
    # BUG: asked again: "after lunch" is the afternoon they'd said.
    row("r10a-time-two-after-lunch", [GARAGE, S("Half two, after lunch.", SET("14:30", "tomorrow", "garage"),
                                                ["12-03T14:30"])]),
    # BUG: asked again ("Seven thirty or so." the same).
    row("r10a-time-quarter-past-thank-you", [BINS, S("Quarter past seven, Holly, thank you.", L, ["12-07T19:15"])]),
    # BUG: a time alone, asked how long before the darts at 8pm: asked again ("Seven o'clock." passes:
    # r9-lead-seven-oclock).
    row("r10a-before-seven-darts", [DARTS_ASK, S("Seven.", SET("19:00", "6 December", "darts"), ["12-06T19:00"])],
        talk=DARTS),

    # --- Which day, said in words it doesn't read ---
    # BUG: "eleventh" in words isn't read: asked again, and again when they say it again (the loop).
    row("r10a-day-eleventh-twice", [TABLE, S("Eleventh.", L, ["12-11T18:00"]),
                                    S("The eleventh, I said.", SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])],
        talk=QUIZ),
    # BUG: "not this Friday", of two Fridays, is the 11th: asked again.
    row("r10a-day-not-this-friday", [TABLE, S("Not this Friday.", SET("18:00", "11 December", "quiz table"),
                                              ["12-11T18:00"])], talk=QUIZ),
    # BUG: "the one after" is the later: asked again.
    row("r10a-day-one-after", [TABLE, S("The one after.", SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])],
        talk=QUIZ),

    # --- The answer names a day, and his call is that day: refused. _says_theirs needs a time in the answer, so a
    # day said without one, with his matching call, is always asked again ---
    # BUG: his right 12th refused.
    row("r10a-day-12th-actually", [TABLE, S("Saturday the 12th, actually.", SET("18:00", "12 December", "quiz table"),
                                            ["12-12T18:00"])], talk=QUIZ),
    # BUG: his right Friday 20:30 refused.
    row("r10a-half-but-friday", [PILL, S("Evening, but on Friday.", pill("20:30", "Friday"), ["12-04T20:30"])]),
    # BUG: his right Friday 20:30 refused (two sentences).
    row("r10a-half-friday-not-tomorrow", [PILL, S("Evening. It's Friday I need it, not tomorrow.", pill("20:30", "Friday"),
                                                  ["12-04T20:30"])]),
    # BUG: "on the 7th" is the very Monday asked about, no change at all; his right call refused.
    row("r10a-time-seven-on-7th", [BINS, S("Seven, on the 7th.", SET("19:00", "7 December", "bins"), ["12-07T19:00"])]),

    # --- Pins: these pass ---
    row("r10a-half-list-chat", [PILL, S("Evening. What else have I got on tomorrow?", L, ["12-03T20:30"])]),
    row("r10a-day-retry-same-turn", [TABLE, S("The 11th.", SET("18:00", "Friday 4 December", "quiz table"), "ask"),
                                     S("The 11th.", SET("18:00", "11 December", "quiz table"), ["12-11T18:00"])], talk=QUIZ),
    row("r10a-day-this-friday-his-saturday", [TABLE, S("This Friday.", SET("18:00", "Saturday", "quiz table"), "ask")],
        talk=QUIZ),
    row("r10a-before-hour-half-six", [CAROLS_ASK, S("An hour before, so half six.", L, "ask")], talk=CAROLS),
    row("r10a-one-morning-and-chat", [VET, S("The morning one. I'll ring them Monday instead.", CAN("vet"), ["12-08T16:00"])],
        setup=VETS),
]
