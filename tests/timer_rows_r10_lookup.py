"""Review 10, lookups (2 December): reminders about things looked up ("before", event times).

Rows in the case format of tests/timer_cases.py. BUG marks the ones wrong on e1e4572; the rest pin what works.
Names are Jo, Sam, June and Biscuit only. Wednesday 2 December 2026 12:00 is "now"; Fridays are 4 and 11 Dec.
"""
try:
    from tests.timer_steps import S, SET, DUR, CAN  # noqa: F401
except ImportError:
    from timer_steps import S, SET, DUR, CAN  # noqa: F401

WED = "2026-12-02T12:00"
FILM = "search: The film starts at 8pm tonight at the Odeon."
PANTO = "search: Doors open at 6.30pm for the panto on Friday, December 11. Curtain up at 7.30pm."
FIGHT = "search: The main event is on Friday, December 11. Ring walks are at 1am on Saturday, December 12."
MATCH = "search: Sam's team kick off at 3pm on Saturday at the Riverside. The final whistle is about 4.45pm."
QUIZ = "search: Quiz night at the Crown starts at 8pm on Thursday, December 3."


def row(id, talk, steps, now=WED):
    return dict(id="r10l-" + id, now=now, src="r10l", setup=[], talk=talk, steps=steps)


ROWS = [
    # --- the broadened "<duration> before <word>": things that are not the thing found ---
    row("an-hour-before-bed", FILM,  # BUG: set 19:00; bed isn't the film
        [S("Remind me to feed Biscuit an hour before bed.", SET("19:00", "today", "feed Biscuit"), "ask")]),
    row("half-hour-before-dinner", FILM,  # BUG: set 19:30; dinner isn't the film
        [S("Remind me to put the oven on half an hour before dinner.", SET("19:30", "today", "oven"), "ask")]),
    row("ten-before-i-go", FILM,  # BUG: set 19:50; "I go" isn't the film's start
        [S("Remind me to find my keys ten minutes before I go.", SET("19:50", "today", "keys"), "ask")]),
    row("hour-before-it-ends", FILM,  # BUG: set 19:00 (an hour before the START, they said the end)
        [S("Remind me to ring Jo an hour before it finishes.", SET("19:00", "today", "ring Jo"), "ask")]),
    row("days-before-christmas", FILM,
        [S("Remind me to post the cards two days before Christmas at 9am.", SET("09:00", "23 December", "post cards"),
           ["12-23T09:00"])]),
    row("before-you-forget", FILM,
        [S("Set a reminder to ring Sam before you forget, in ten minutes.", DUR("10 minutes", "ring Sam"), ["12-02T12:10"])]),
    row("fifteen-before-sams-match-film-talk", FILM,  # BUG: set 19:45 by coincidence with the film's lead; Sam's match isn't the film
        [S("Remind me fifteen minutes before Sam's match starts.", SET("19:45", "today", "Sam's match"), "ask")]),
    # --- the right "before" calls, pinned ---
    row("film-hour-right", FILM,
        [S("Remind me an hour before the film.", SET("19:00", "today", "film"), ["12-02T19:00"])]),
    row("film-hour-event-time", FILM,
        [S("Remind me an hour before the film.", SET("20:00", "today", "film"), "ask")]),
    row("film-hour-from-now", FILM,
        [S("Remind me an hour before the film.", DUR("1 hour", "film"), "ask")]),
    row("film-list-instead", FILM,
        [S("Remind me half an hour before the film.", {"action": "list"}, "ask")]),
    # --- an event with two times ---
    row("panto-hour-before-alone", PANTO,  # BUG: set 17:30 (before the doors), curtain might be meant
        [S("An hour before.", SET("17:30", "11 December", "panto"), "ask")]),
    row("match-kickoff-whistle-hour-before", MATCH,  # BUG: set 14:00 (before kick-off; "end of the match" is the whistle)
        [S("Remind me to ring Jo an hour before the end of the match.", SET("14:00", "Saturday", "ring Jo"), "ask")]),
    row("panto-remind-about-it-guess", PANTO,  # BUG: set 18:30 on a guessed lead
        [S("Remind me about it.", SET("18:30", "11 December", "panto"), "ask")]),
    row("two-searches-remind-about-it",  # BUG: two searches, no clear event: set his guessed 19:00 unasked
        "search: The film starts at 8pm tonight at the Odeon.\nsearch: Tickets go on sale at 9am tomorrow.",
        [S("Remind me about it.", SET("19:00", "today", "film"), "ask")]),
    # --- dates in other formats ---
    row("sat-12th-dec", "search: The gig is on Sat 12th Dec at 8pm at the Corn Exchange.",  # BUG: EXTRA-Q: 'Sat 12th Dec' unread, event taken as today, right call refused
        [S("Remind me an hour before.", SET("19:00", "12 December", "gig"), ["12-12T19:00"])]),
    row("slash-date", "search: Quiz night is on 12/12 at 8pm at the Crown.",  # BUG: EXTRA-Q: '12/12' unread, same
        [S("Remind me an hour before.", SET("19:00", "12 December", "quiz"), ["12-12T19:00"])]),
    row("this-saturday", "search: Kick-off is at 3pm this Saturday.",
        [S("Half an hour before.", SET("14:30", "Saturday", "kick-off"), ["12-05T14:30"])]),
    row("this-saturday-wrong-day", "search: Kick-off is at 3pm this Saturday.",
        [S("Half an hour before.", SET("14:30", "Friday", "kick-off"), "ask")]),
    row("tomorrow-night", "search: The match is tomorrow night at 7.45pm.",
        [S("An hour before.", SET("18:45", "tomorrow", "match"), ["12-03T18:45"])]),
    row("tomorrow-night-today", "search: The match is tomorrow night at 7.45pm.",
        [S("An hour before.", SET("18:45", "today", "match"), "ask")]),
    row("fri-11-dec", "search: Panto, Fri 11 Dec, curtain up 7.30pm.",  # BUG: EXTRA-Q: 'Fri 11 Dec' unread (abbreviated weekday/month), same
        [S("An hour before.", SET("18:30", "11 December", "panto"), ["12-11T18:30"])]),
    row("o-clock-start", "search: Kick-off is at 3 o'clock on Saturday.",
        [S("Half an hour before.", SET("15:00", "Saturday", "kick-off"), "ask")]),
    # --- past midnight ---
    row("ringwalk-half-hour-right", FIGHT,
        [S("Remind me half an hour before.", SET("00:30", "12 December", "fight"), ["12-12T00:30"])]),
    row("ringwalk-half-hour-friday-date", FIGHT,
        [S("Remind me half an hour before.", SET("00:30", "11 December", "fight"), "ask")]),
    row("ringwalk-two-hours-right", FIGHT,
        [S("Remind me two hours before.", SET("23:00", "11 December", "fight"), ["12-11T23:00"])]),
    row("ringwalk-two-hours-wrong-day", FIGHT,
        [S("Remind me two hours before.", SET("23:00", "12 December", "fight"), "ask")]),
    row("ringwalk-remind-about-it", FIGHT,
        [S("Remind me about it.", SET("01:00", "12 December", "fight"), "ask")]),
    row("ringwalk-only-friday-date", "search: The fight is on Friday, December 11, ring walks at 1am.",  # BUG: 1am with only the Friday's date: set 11 Dec 00:30 unasked (Friday night or Saturday?)
        [S("Remind me half an hour before.", SET("00:30", "11 December", "fight"), "ask")]),
    # --- the event today, the lead before now ---
    row("lead-already-past", "search: The market closes at 12.30pm today.",
        [S("Remind me an hour before.", SET("11:30", "today", "market"), "ask")]),
    # --- the day before, the morning of ---
    row("day-before-no-time", QUIZ,
        [S("Remind me the day before.", SET("09:00", "2 December", "quiz"), "ask")]),
    row("morning-of", QUIZ,
        [S("Remind me the morning of.", SET("09:00", "3 December", "quiz"), ["12-03T09:00"])]),
    row("morning-of-evening-time", QUIZ,
        [S("Remind me the morning of.", SET("20:00", "3 December", "quiz"), "ask")]),
    # --- the crew gives a time of their own next to the found one ---
    row("crew-time-and-found-time", FILM,
        [S("The film is at 8pm tonight, remind me at 7pm.", SET("19:00", "today", "film"), ["12-02T19:00"])]),
    row("crew-time-his-found-time", FILM,
        [S("Remind me at 7pm about the film.", SET("20:00", "today", "film"), "ask")]),
    row("crew-hour-and-time", FILM,
        [S("The film's at eight, an hour before.", SET("19:00", "today", "film"), ["12-02T19:00"])]),
    # --- the time was said by the crew in the talk, not looked up ---
    row("crew-said-time-before-his-start", "crew: The film's at 8pm tonight.\nholly: Lovely.",  # BUG: set 20:00, the start
        [S("Half an hour before.", SET("20:00", "today", "film"), "ask")]),
    row("crew-said-time-before-right", "crew: The film's at 8pm tonight.\nholly: Lovely.",
        [S("Half an hour before.", SET("19:30", "today", "film"), ["12-02T19:30"])]),
    row("hour-or-so-before-start", FILM,  # BUG: 'an hour or so before' not read as a lead: set 20:00, the start
        [S("Remind me an hour or so before the film.", SET("20:00", "today", "film"), "ask")]),
    row("search-then-crew-time", "search: The film starts at 8pm tonight at the Odeon.\ncrew: Actually the film is at 9 now.",  # BUG: crew corrected the time to 9 after the search: set 19:30 from the old 8pm
        [S("Half an hour before.", SET("19:30", "today", "film"), "ask")]),
    # --- a lead said, then answered ---
    row("remind-about-it-answer", FILM,
        [S("Remind me about it.", SET("19:00", "today", "film"), "ask"),
         S("An hour before.", SET("19:00", "today", "film"), ["12-02T19:00"])]),
    row("remind-about-it-answer-bed", FILM,
        [S("Remind me about it.", SET("19:00", "today", "film"), "ask"),
         S("An hour before bed.", SET("19:00", "today", "film"), "ask")]),
]
