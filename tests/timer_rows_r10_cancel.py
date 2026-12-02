"""Review 10 (cancels and moves): his label against their words, plurals and "all the ...", a keep said of another
reminder, days and times said in passing, two cancels in one reply, moves, a cancel while the tool waits."""
try:
    from tests.timer_steps import S, SET, DUR, CAN
except ImportError:
    from timer_steps import S, SET, DUR, CAN

WED = "2026-12-02T12:00"
VETS = [("Friday", "09:00", "vet"), ("Tuesday", "16:00", "vet")]
VF2 = [("Friday", "09:00", "vet"), ("11 December", "09:00", "vet")]
JOS = [("Friday", "09:00", "ring Jo"), ("Friday", "15:00", "ring Sam"), ("Tuesday", "10:00", "ring Jo")]
CANAT = lambda label, **kw: dict(action="cancel", label=label, **kw)  # noqa: E731


def case(id, setup, steps, talk="", now=WED):
    return dict(id=f"r10c-{id}", now=now, src="r10c", setup=setup, talk=talk, steps=steps)


def one(user, args, expect, setup, id, talk=""):
    return case(id, setup, [S(user, args, expect)], talk)


ROWS = [
    # His label isn't what they named (the only one by his label goes).
    # BUG: his label (the only one by that name) is done though their words name another reminder; nothing checks his
    # label against what they said (label-not-theirs*, shorter-label*, longer-label, ten-minute-timer): wrong cancel, lost reminder.
    one("Cancel Sam's call.", CAN("vet"), "ask", [("Friday", "09:00", "vet"), ("Friday", "15:00", "ring Sam")], "label-not-theirs"),
    one("Cancel the Jo reminder.", CAN("vet"), "ask", [("Friday", "09:00", "vet"), ("Friday", "15:00", "ring Jo")], "label-not-theirs-jo"),
    one("Cancel ring Jo's mum.", CAN("ring Jo"), "ask", [("Friday", "09:00", "ring Jo"), ("Friday", "15:00", "ring Jo's mum")], "shorter-label"),
    one("Cancel the vet bill reminder.", CAN("vet"), "ask", [("Friday", "09:00", "vet"), ("Friday", "15:00", "vet bill")], "shorter-label-vet"),
    one("Cancel ring Jo.", CAN("ring Jo's mum"), "ask", [("Friday", "09:00", "ring Jo"), ("Friday", "15:00", "ring Jo's mum")], "longer-label"),
    case("ten-minute-timer", [], [
        S("Set a five minute tea timer.", DUR("5 minutes", "tea"), ["12-02T12:05"]),
        S("And a ten minute pasta timer.", DUR("10 minutes", "pasta"), ["12-02T12:05", "12-02T12:10"]),
        S("Cancel the ten minute timer.", CAN("tea"), "ask")]),
    # Their words name one by what it's for, and he passed a word they share.
    one("Cancel Biscuit's walk.", CAN("Biscuit"), ["12-04T09:00"],
        [("Friday", "09:00", "Biscuit's tablet"), ("Friday", "18:00", "Biscuit's walk")], "biscuit-walk"),
    # Plurals, "all the ..." with a word between, "the two".
    one("Cancel all the vet reminders.", CAN("vet"), [], VETS, "all-the-vet"),
    one("Cancel all the Jo reminders.", CAN("ring Jo"), ["12-04T15:00"], JOS, "all-the-jo"),
    # BUG (asked): a plural noun, "every", "the two", or "both" + other words is all of them; the tool asks which.
    one("Cancel the two vet reminders.", CAN("vet"), [], VETS, "the-two"),
    one("Cancel the vet reminders.", CAN("vet"), [], VETS, "vet-plural"),
    one("Cancel every vet reminder.", CAN("vet"), [], VETS, "every-vet"),
    one("Cancel both vets.", CAN("vet"), [], VETS, "both-vets"),
    # BUG (asked): a keep said of a different reminder blocks cancelling all of the ones named.
    one("Cancel the Jo ones, keep Sam's.", CAN("ring Jo"), ["12-04T15:00"], JOS, "jo-ones-keep-sam"),
    one("Cancel both Jo calls but leave the Sam one.", CAN("ring Jo"), ["12-04T15:00"], JOS, "both-jo-leave-sam"),
    # Keep, not, other.
    one("Cancel the vet, keep the Friday one.", CAN("vet"), "ask", VETS, "keep-friday"),
    # BUG (asked, by design?): "not the Friday one" names the one to cancel; asked. Unsure of the expectation.
    one("Cancel the vet, not the Friday one.", CAN("vet"), ["12-04T09:00"], VETS, "not-friday"),
    one("Cancel the vet reminder, not the Tuesday one.", CANAT("vet", day="Tuesday"), "ask", VETS, "not-his-day"),
    one("Cancel the other vet.", CAN("vet"), "ask", VETS, "the-other"),
    one("Cancel the next one.", CAN("vet"), ["12-08T16:00"], VETS, "the-next"),
    # A day or time said in passing, in a line with no clause break.
    # BUG: a day or time said in passing (no clause break: dash, "and") narrowed to Friday's / 16:00 and cancelled it.
    one("Cancel the vet reminder - Jo is doing the bins on Friday.", CAN("vet"), "ask", VETS, "passing-day-dash"),
    one("Cancel the vet reminder, I'm in the office on Friday.", CAN("vet"), "ask", VETS, "passing-day-comma"),
    one("Cancel the vet reminder - I'm at the dentist at four.", CAN("vet"), "ask", VETS, "passing-time"),
    one("Cancel the vet reminder and the Tuesday one for Sam.", CAN("vet"), "ask",
        VETS + [("Tuesday", "10:00", "ring Sam")], "passing-day-other-label"),
    # Two cancels in one reply, a day each.
    # BUG (asked): two cancels in one reply with a day each; both days are in both calls' words so neither is narrowed.
    case("friday-and-tuesday-vets", VETS, [
        S("Cancel the Friday vet and the Tuesday vet.", CANAT("vet", day="Friday"), ["12-08T16:00"]),
        S("Cancel the Friday vet and the Tuesday vet.", CANAT("vet", day="Tuesday"), [])]),
    # BUG: "Sam's Tuesday call" in the same line: the vet cancel is narrowed by it, and ring Sam is cancelled by label.
    case("friday-vet-and-sam", VETS + [("Tuesday", "10:00", "ring Sam")], [
        S("Cancel the Friday vet and Sam's Tuesday call.", CAN("vet"), ["12-08T10:00", "12-08T16:00"]),
        S("Cancel the Friday vet and Sam's Tuesday call.", CAN("ring Sam"), ["12-08T16:00"])]),
    # Today.
    one("Cancel the bins tonight.", CAN("bins"), ["12-04T09:00"], [("today", "18:00", "bins"), ("Friday", "09:00", "bins")], "bins-tonight"),
    one("Cancel the bins for this evening.", CAN("bins"), ["12-04T09:00"], [("today", "18:00", "bins"), ("Friday", "09:00", "bins")], "bins-evening"),
    one("Cancel today's.", CAN("bins"), ["12-04T09:00"], [("today", "18:00", "bins"), ("Friday", "09:00", "bins")], "todays"),
    one("Cancel the one tonight.", CAN("bins"), ["12-04T09:00"], [("today", "18:00", "bins"), ("Friday", "09:00", "bins")], "one-tonight"),
    # Nothing matching.
    one("Cancel the dentist.", CAN("dentist"), "ask", [("Friday", "09:00", "vet")], "no-match"),
    one("Cancel the Biscuit reminders.", CAN("Biscuit"), "ask", [("Friday", "09:00", "vet")], "no-match-biscuit"),
    one("Cancel the vet.", CAN("all"), "ask", VETS, "his-all-for-the-vet"),
    # "All" with a person or a subject: every reminder went, Sam's too.
    # BUG: "all" + "the reminders" took every one set; "for Jo", "to do with Jo", "my Jo" only say which.
    one("Cancel all the reminders for Jo.", CAN("all"), ["12-04T15:00"], JOS, "all-for-jo"),
    one("Cancel everything to do with Jo.", CAN("all"), ["12-04T15:00"], JOS, "everything-jo"),
    one("Cancel all my Jo reminders.", CAN("all"), ["12-04T15:00"], JOS, "all-my-jo"),
    # BUG: a date said of something else ("on the 8th", no clause break after ", June's") narrowed the cancel to Tuesday's.
    one("Cancel the vet reminder, June's taking Biscuit on the 8th.", CAN("vet"), "ask", VETS, "june-8th"),
    # BUG (asked, not wrong): a date in words or a week said of the reminder isn't read.
    one("Cancel the vet on the fourth.", CAN("vet"), ["12-11T09:00"], VF2, "fourth"),
    one("Cancel the 11th one.", CAN("vet"), ["12-04T09:00"], VF2, "11th-one"),
    one("Cancel next week's vet.", CAN("vet"), ["12-04T09:00"], VF2, "next-weeks"),
    # BUG (asked): a second thing in the line with its own day muddles the first one's.
    one("Cancel the Friday vet reminder for me and ring Jo on Tuesday.", CAN("vet"), ["12-08T10:00", "12-08T16:00"],
        VETS + [("Tuesday", "10:00", "ring Jo")], "and-ring-jo"),
    one("Cancel Friday's Jo reminder, not Sam's.", CAN("ring Jo"), ["12-04T15:00", "12-08T10:00"], JOS, "not-sams"),
    one("Drop the vet reminder on Tuesday, keep Friday's.", CAN("vet"), ["12-04T09:00"], VETS, "drop-tue-keep-fri"),
    # Pinned: these go right.
    one("Cancel the vet at four.", CAN("vet"), ["12-04T09:00"], VETS, "vet-at-four"),
    one("Cancel the vet reminder. Jo's call is still on Tuesday.", CAN("vet"), "ask", VETS, "other-sentence-keep"),
    one("Cancel the vet reminder, I'll be back on Friday.", CAN("vet"), "ask", VETS, "back-friday"),
    one("Cancel Jo's Tuesday reminder.", CAN("ring Jo"), ["12-04T09:00", "12-04T15:00"], JOS, "jos-tuesday"),
    one("Cancel the Friday call to Jo.", CAN("ring Jo"), ["12-04T15:00", "12-08T10:00"], JOS, "call-to-jo"),
    # Moves.
    case("move-saturday", VETS, [
        S("Make the Friday vet Saturday instead.", CAN("vet"), ["12-08T16:00"]),
        S("Make the Friday vet Saturday instead.", SET("09:00", "Saturday", "vet"), ["12-05T09:00", "12-08T16:00"])]),
    # BUG: "push back" with no cancel: a second vet is set, the old one stays (a duplicate reminder). Unsure the tool can know.
    case("push-back-hour", [("Friday", "09:00", "vet")], [
        S("Push the vet back an hour.", SET("10:00", "Friday", "vet"), "ask")]),
    case("move-it-tuesday", [("Friday", "09:00", "vet"), ("Friday", "15:00", "ring Sam")], [
        S("Move it to Tuesday.", SET("09:00", "Tuesday", "vet"), "ask")]),
    # While the tool waits on a question.
    case("wait-scrap-it", [("Friday", "09:00", "ring Jo")], [
        S("Remind me Saturday at eight to ring Jo.", SET("08:00", "Saturday", "ring Jo"), "ask"),
        S("Scrap it.", CAN("ring Jo"), ["12-04T09:00"])]),
    case("which-then-later", [("Friday", "08:30", "vet"), ("Friday", "20:30", "vet")], [
        S("Cancel the vet.", CAN("vet"), "ask"),
        S("The later one.", CAN("vet"), ["12-04T08:30"])]),
    case("which-then-both", VETS, [
        S("Cancel the vet.", CAN("vet"), "ask"),
        S("Both of them, yes.", CAN("vet"), [])]),
    case("which-then-neither", VETS, [
        S("Cancel the vet.", CAN("vet"), "ask"),
        S("Actually leave them.", CAN("vet"), "ask")]),
]
