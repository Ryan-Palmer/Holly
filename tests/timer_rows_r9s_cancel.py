"""Review 9s: cancels and moves with several reminders set (same label on different days, same day different
labels, timers and reminders mixed, all / all except / ordinals, a cancel while the tool waits, moves)."""
try:
    from tests.timer_steps import S, SET, DUR, CAN
except ImportError:
    from timer_steps import S, SET, DUR, CAN

WED = "2026-12-02T12:00"
FIGHT = "search: Tyson Fury and Anthony Joshua will fight on Friday, December 11, 2026, in Cardiff."
VETS = [("Friday", "09:00", "vet"), ("Tuesday", "16:00", "vet")]
JOS = [("Friday", "09:00", "ring Jo"), ("Friday", "15:00", "ring Sam"), ("Tuesday", "10:00", "ring Jo")]
VF2 = [("Friday", "09:00", "vet"), ("11 December", "09:00", "vet")]
HALVES = [("Friday", "08:30", "vet"), ("Friday", "20:30", "vet")]
CANAT = lambda label, **kw: dict(action="cancel", label=label, **kw)  # noqa: E731


def case(id, setup, steps, talk="", now=WED):
    return dict(id=f"r9s-{id}", now=now, src="r9s", setup=setup, talk=talk, steps=steps)


def one(user, args, expect, setup, id, talk=""):
    return case(id, setup, [S(user, args, expect)], talk)


ROWS = [
    # A day said of a reminder that isn't on that day (a lone reminder; "the Tuesday vet" has no "one"/"reminder").
    one("Cancel the Tuesday vet.", CAN("vet"), "ask", [("Friday", "09:00", "vet")], "day-none-vet"),
    one("Cancel Tuesday's Biscuit reminder.", CAN("Biscuit"), "ask", [("Friday", "18:00", "Biscuit's tablet")], "day-none-poss"),
    one("Cancel the vet on Wednesday.", CAN("vet"), "ask", [("Friday", "09:00", "vet")], "day-none-on"),
    one("Cancel the Saturday bins for June.", CAN("bins"), "ask", [("Friday", "10:00", "bins"), ("Friday", "09:00", "vet")], "day-none-bins"),
    # Two Fridays.
    one("Cancel the vet on Friday week.", CAN("vet"), ["12-04T09:00"], VF2, "friday-week"),
    one("Cancel next Friday's vet.", CAN("vet"), "ask", VF2, "next-friday"),
    one("Cancel the vet on the 11th.", CAN("vet"), ["12-04T09:00"], VF2, "the-11th"),
    one("Cancel the Friday vet.", CAN("vet"), "ask", VF2, "which-friday"),
    # Timers and reminders mixed.
    case("all-timers", [("Friday", "09:00", "ring Jo"), ("Tuesday", "10:00", "ring Sam")], [
        S("Set a ten minute pasta timer.", DUR("10 minutes", "pasta"), ["12-02T12:10", "12-04T09:00", "12-08T10:00"]),
        S("Cancel all my timers.", CAN("all"), "ask")]),
    case("all-reminders", [("Friday", "09:00", "ring Jo"), ("Tuesday", "10:00", "ring Sam")], [
        S("Set a ten minute pasta timer.", DUR("10 minutes", "pasta"), ["12-02T12:10", "12-04T09:00", "12-08T10:00"]),
        S("Cancel all my reminders.", CAN("all"), "ask")]),
    case("timer-or-reminder", [("Friday", "18:00", "pasta")], [
        S("Set a twenty minute pasta timer.", DUR("20 minutes", "pasta"), ["12-02T12:20", "12-04T18:00"]),
        S("Cancel the pasta timer.", CAN("pasta"), ["12-04T18:00"])]),
    case("the-timer", [("Friday", "18:00", "ring Jo"), ("Tuesday", "10:00", "ring Sam")], [
        S("Set a five minute tea timer.", DUR("5 minutes", "tea"), ["12-02T12:05", "12-04T18:00", "12-08T10:00"]),
        S("Cancel the timer.", CAN("timer"), ["12-04T18:00", "12-08T10:00"])]),
    # Labels.
    one("Cancel ring Jo about June.", CAN("ring Jo about June"), "ask", [("Friday", "09:00", "ring Jo")], "label-longer"),
    one("Cancel the Jo reminders.", CAN("ring Jo"), "ask", JOS, "jo-two-days"),
    one("Cancel the Biscuit reminder.", CAN("Biscuit"), "ask",
        [("Friday", "09:00", "Biscuit's tablet"), ("Friday", "18:00", "walk Biscuit")], "biscuit-two"),
    # Narrowing, and what the model's args may not do.
    one("Cancel the vet one.", CANAT("vet", at="16:00"), "ask", VETS, "his-at-guess"),
    one("Cancel the vet reminder.", CANAT("vet", day="Friday"), "ask", VETS, "his-day-guess"),
    one("Cancel the Tuesday Jo one.", CANAT("ring Jo", day="Friday"), ["12-04T09:00", "12-04T15:00"], JOS, "crew-day-over-his"),
    one("Cancel the evening one.", CAN("vet"), ["12-04T08:30"], HALVES, "evening-one"),
    one("Cancel the later one.", CAN("vet"), ["12-04T08:30"], HALVES, "later-one"),
    one("Cancel the nine o'clock one.", CAN("vet"), "ask", [("Friday", "09:00", "vet"), ("Friday", "21:00", "vet")], "nine-both-halves"),
    one("Cancel the second one.", CAN("vet"), "ask", VETS, "second-one"),
    # All, all but.
    # "Everything on Friday", "everything except the Tuesday one": asked, as decided after the fifth review (the tool
    # cancelled the very one they'd said to keep, read in code).
    one("Cancel everything on Friday.", CAN("all"), "ask", JOS, "all-friday"),
    one("Cancel all of Wednesday's reminders.", CAN("all"), "ask", JOS, "all-wed-none"),
    one("Cancel everything except the Tuesday one.", CAN("all"), "ask", JOS, "all-except-tue"),
    case("not-the-tuesday", VETS, [
        S("Cancel the vet.", CAN("vet"), "ask"),
        S("Not the Tuesday one.", CAN("vet"), ["12-08T16:00"])]),
    # A cancel while the tool waits on a question.
    case("wait-then-other", [("Friday", "09:00", "vet")], [
        S("Remind me Saturday at eight to ring Jo.", SET("08:00", "Saturday", "ring Jo"), "ask"),
        S("Cancel the vet.", CAN("vet"), [])]),
    case("wait-then-that", [("Friday", "09:00", "ring Jo")], [
        S("Remind me Saturday at eight to ring Jo.", SET("08:00", "Saturday", "ring Jo"), "ask"),
        S("Cancel that.", CAN("timer"), "pass")]),
    case("which-then-tuesday", VETS, [
        S("Cancel the vet.", CAN("vet"), "ask"),
        S("The Tuesday one.", CAN("all"), ["12-04T09:00"])]),
    # Moves.
    case("move-nine-oclock", [("Friday", "09:00", "vet"), ("Friday", "16:00", "vet")], [
        S("Move the nine o'clock vet to ten.", CAN("vet"), ["12-04T16:00"]),
        S("Move the nine o'clock vet to ten.", SET("10:00", "Friday", "vet"), ["12-04T10:00", "12-04T16:00"])]),
    case("move-half-four", [("Friday", "15:00", "ring Sam")], [
        S("Move Sam's call to half four.", CAN("ring Sam"), []),
        S("Move Sam's call to half four.", SET("16:30", "Friday", "ring Sam"), ["12-04T16:30"])]),
    # The Tuesday one, moved to the fight's Friday at its own time: said in so many words (moved_to).
    # Picked out of two, the move isn't done as well: asked.
    one("Cancel the Tuesday vet, I wanted it on the Friday the fight is on.", CAN("vet"), "ask",
        VETS, "move-fight-ambiguous", talk=FIGHT),
    one("Cancel the vet, I wanted it on the Friday the fight is on.", CAN("vet"), ["12-11T09:00"],
        [("Friday", "09:00", "vet")], "move-fight", talk=FIGHT),
    one("Cancel tonight's bins.", CAN("bins"), ["12-04T09:00"], [("today", "18:00", "bins"), ("Friday", "09:00", "bins")], "tonight"),
    # Its kind is how he passed it: "remind me in 20 minutes" is kept as a timer. Timers and reminders mixed, and one
    # kind said: asked (the advisor's probe, 2 December; "Cancel all my timers" above too).
    case("kind-by-arg", [("Friday", "09:00", "vet")], [
        S("Remind me in 20 minutes to ring Sam.", DUR("20 minutes", "ring Sam"), ["12-02T12:20", "12-04T09:00"]),
        S("Cancel the reminder.", CAN("reminder"), "ask")]),
    case("kind-by-arg-all", [("Friday", "09:00", "vet")], [
        S("Remind me in 20 minutes to ring Sam.", DUR("20 minutes", "ring Sam"), ["12-02T12:20", "12-04T09:00"]),
        S("Cancel all my reminders.", CAN("all"), "ask")]),
    # The answer, and another thing asked for: the answer is read from its own sentence; his call again isn't let
    # through unanswered.
    case("answer-and-cancel", [("Friday", "09:00", "vet")], [
        S("Remind me tomorrow at half eight to give Biscuit his tablet.", SET("08:30", "tomorrow", "Biscuit's tablet"), "ask"),
        S("Evening. And cancel the vet one.", CAN("vet"), []),
        S("Evening. And cancel the vet one.", SET("08:30", "tomorrow", "Biscuit's tablet"), ["12-03T20:30"])]),
]
