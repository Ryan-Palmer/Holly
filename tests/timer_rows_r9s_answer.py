"""Review 9s (2 December): the timer tool's ANSWER PATH. Each row sets up a waiting state ("which half", "which day",
"how long before", "what time", "which one") with a first step that makes the tool ask, then the crew's next line
with the args a 26B model plausibly passes: right ones, and slips (a day name for a date, 12h for 24h, a duration for
a time, a reworded label, a repeat of the first call). Rule 3: the answer only fills in what his call left out; a
different moment from his is refused naming both; a plain right call is not refused."""
try:
    from tests.timer_steps import S, SET, DUR, CAN
except ImportError:
    from timer_steps import S, SET, DUR, CAN

WED = "2026-12-02T12:00"
MARKET = "search: The Christmas market opens on Friday, December 11, from 10am."
CAROLS = "search: The Christmas carol concert at St Mary's is on Friday, December 11, starting at 7pm."

HALF = S("Remind me tomorrow at half eight to give Biscuit his tablet.", SET("08:30", "tomorrow", "Biscuit's tablet"), "ask")
FRI = S("Remind me Friday at 9am to take June to the Christmas market.", SET("09:00", "Friday", "market"), "ask")
BINS = S("Holly, remind me Monday evening to put the bins out for June.", SET("12:00", "Monday", "bins"), "ask")
GARAGE = S("Remind me tomorrow afternoon to ring the garage about Sam's car.", SET("09:00", "tomorrow", "garage"), "ask")
NIGHT = S("Remind me Saturday night to check on Biscuit.", SET("12:00", "Saturday", "check Biscuit"), "ask")
ABOUT = S("Can you remind me about that, Holly?", {"action": "list"}, "ask")
VET = S("Scrap the vet reminder.", CAN("vet"), "ask")
VETS = [("Friday", "09:00", "vet"), ("Tuesday", "16:00", "vet")]


def row(id, steps, setup=None, talk="", now=WED):
    return dict(id=id, now=now, src="r9s", setup=setup or [], talk=talk, steps=steps)


def tablet(at, day="tomorrow", label="Biscuit's tablet"):
    return SET(at, day, label)


ROWS = [
    # --- which half ---
    row("r9s-half-evening", [HALF, S("Evening", tablet("20:30"), ["12-03T20:30"])]),
    row("r9s-half-evening-repeat", [HALF, S("Evening", tablet("08:30"), ["12-03T20:30"])]),  # his call again: filled in
    row("r9s-half-morning-his-evening", [HALF, S("Morning", tablet("20:30"), "ask")]),
    row("r9s-half-evening-his-duration", [HALF, S("Evening", DUR("30 minutes", "Biscuit's tablet"), "ask")]),
    # a reworded label shares no word with the first: his 08:30 against "Evening" is still a mismatch
    row("r9s-half-evening-reworded-label-his-morning", [HALF, S("Evening", SET("08:30", "tomorrow", "pill"), ["12-03T20:30"])]),
    row("r9s-half-morning-reworded-label-his-evening", [HALF, S("Morning", SET("20:30", "tomorrow", "meds"), "ask")]),
    row("r9s-half-nine-pm-change", [HALF, S("Actually make it 9pm", tablet("21:00"), ["12-03T21:00"])]),
    row("r9s-half-neither-nine", [HALF, S("Neither, make it nine in the morning", tablet("09:00"), ["12-03T09:00"])]),
    row("r9s-half-morning-make-it-nine", [HALF, S("Morning, and make it nine", tablet("09:00"), ["12-03T09:00"])]),
    row("r9s-half-evening-and-chat-today", [HALF, S("Evening, thanks. Did Biscuit eat much today?", tablet("20:30"),
                                                     ["12-03T20:30"])]),
    row("r9s-half-forget-and-new", [HALF, S("Forget that, remind me at 7pm to ring Sam", SET("19:00", "today", "ring Sam"),
                                            ["12-02T19:00"])]),
    # --- which day ---
    row("r9s-day-11th-his-friday", [FRI, S("The 11th", SET("09:00", "Friday", "market"), ["12-11T09:00"])], talk=MARKET),
    row("r9s-day-11th-his-4th", [FRI, S("The 11th", SET("09:00", "Friday 4 December", "market"), "ask")], talk=MARKET),
    row("r9s-day-later-his-4th", [FRI, S("The later one", SET("09:00", "4 December", "market"), "ask")], talk=MARKET),
    row("r9s-day-11th-his-duration", [FRI, S("The 11th", DUR("2 days", "market"), "ask")], talk=MARKET),
    row("r9s-day-11th-with-time", [FRI, S("The 11th, at 10am", SET("10:00", "11 December", "market"), ["12-11T10:00"])],
        talk=MARKET),
    row("r9s-day-4th-evening", [FRI, S("The 4th, at 9pm", SET("21:00", "4 December", "market"), ["12-04T21:00"])],
        talk=MARKET),
    row("r9s-day-friday-week", [FRI, S("Friday week", SET("09:00", "11 December", "market"), ["12-11T09:00"])], talk=MARKET),
    row("r9s-day-friday-week-his-friday", [FRI, S("Friday week", SET("09:00", "Friday", "market"), ["12-11T09:00"])],
        talk=MARKET),
    row("r9s-day-next-friday", [FRI, S("Next Friday", SET("09:00", "next Friday", "market"), "ask")], talk=MARKET),
    # --- what time ---
    row("r9s-time-seven-his-morning", [BINS, S("Seven", SET("07:00", "Monday", "bins"), "ask")]),
    row("r9s-time-seven-reworded-label-noon", [BINS, S("Seven", SET("12:00", "Monday", "bin day"), ["12-07T19:00"])]),
    row("r9s-time-seven-reworded-label-morning", [BINS, S("Seven", SET("07:00", "Monday", "bin day"), "ask")]),
    row("r9s-time-tomorrow-at-seven", [BINS, S("Tomorrow at seven", SET("19:00", "tomorrow", "bins"), ["12-03T19:00"])]),
    row("r9s-time-tuesday-actually", [BINS, S("7pm, on Tuesday actually", SET("19:00", "Tuesday", "bins"), ["12-08T19:00"])]),
    row("r9s-time-night-one", [NIGHT, S("One", SET("01:00", "Sunday", "check Biscuit"), ["12-06T01:00"])]),
    row("r9s-time-afternoon-three-his-3am", [GARAGE, S("Three", SET("03:00", "tomorrow", "garage"), "ask")]),
    # --- how long before ---
    row("r9s-before-his-after", [ABOUT, S("Half an hour before", SET("19:30", "11 December", "carols"), "ask")], talk=CAROLS),
    row("r9s-before-his-other-length", [ABOUT, S("An hour before", DUR("30 minutes", "carols"), "ask")], talk=CAROLS),
    row("r9s-before-his-list", [ABOUT, S("Half an hour before", {"action": "list"}, ["12-11T18:30"])], talk=CAROLS),
    row("r9s-before-six-oclock", [ABOUT, S("Make it six o'clock", SET("18:00", "11 December", "carols"), ["12-11T18:00"])],
        talk=CAROLS),
    row("r9s-before-day-before", [ABOUT, S("The day before, at nine", SET("09:00", "10 December", "carols"),
                                           ["12-10T09:00"])], talk=CAROLS),
    # --- which one ---
    row("r9s-one-friday", [VET, S("The Friday one", CAN("vet"), ["12-08T16:00"])], setup=VETS),
    row("r9s-one-friday-his-tuesday", [VET, S("The Friday one", {"action": "cancel", "label": "vet", "day": "Tuesday"}, "ask")],
        setup=VETS),
]
