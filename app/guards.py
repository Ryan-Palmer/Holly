"""Holly's safety nets: sentences that mustn't be said, and times he guessed.

Each net is a pattern found in a sentence as it's written. A sentence that trips one
isn't said: the reply is asked again (app/speak.py), with a tool call required when
the trouble was a tool he claimed and didn't call. Every one is here because he did it,
over and over, when told not to in his rules alone.
"""

from __future__ import annotations

import re

from .sourced import unsourced

# A reply saying he doesn't remember ("the name's gone a bit foggy", "slipped my mind"): the
# evals' scenarios check for it where he should have looked (app/scenarios.py). It was a net
# too, with "I've checked my records" said without recall, and a tool call written out as
# text: none of the three fired on Gemma, Inkling, Muse or Qwen, over ~1,300 replies in the
# evals and 144 real ones, nor with the nets counting and not acting, so they came out
# (27 November): his history no longer teaches them.
FORGOT = re.compile(r"\b(?:don't|do not|can't|cannot|couldn't) (?:quite |really |honestly )?(?:remember|recall|"
                    r"place|bring (?:it|that|them|her|him) to mind)\b|\bslipped my mind\b|\bgone (?:a bit )?"
                    r"(?:foggy|fuzzy|blurry|hazy)\b|\bnot sticking\b|\bno idea who\b|\bnever heard of\b|"
                    r"\bdoesn't ring a bell\b|"
                    # Asked about the crew's news, from his notes alone: "I don't have anything in
                    # my notes about a problem", "I've got nothing on the company". It was in his
                    # archive.
                    r"\b(?:don't|didn't|haven't) (?:got |have )?(?:anything|that|it|much) (?:in|on) "
                    r"(?:my |the )?(?:notes|files|records|archives?|memory)\b|"
                    # His own, not banter: "you've got nothing on me", asked who's cleverer.
                    r"\bnothing in my (?:notes|files|records)\b|\bI(?:'ve| have)? got nothing (?:on|about)\b",
                    re.IGNORECASE)
# Asked to research something, he promised to without calling the research tool ("I'll get
# on with that later and come back to you"), and nothing was ever researched. So when the
# crew ask for research and he promises it, the research tool must have been called.
RESEARCH_ASKED = re.compile(r"\b(?:research|look(?:ing)? into|find out (?:all )?about|report on|dig into|"
                            r"read up on|look up everything)\b", re.IGNORECASE)
# ("I'll get onto that. I'll have a report ready for you once I've finished my nap", and
# no research started: so "get onto", "have... ready" and naps too.)
PROMISED_RESEARCH = re.compile(r"\b(?:look into (?:it|that|this)|get on(?:to| with)? (?:it|that|this)|get back to "
                               r"you|come back to you|let you know|report back|while (?:things are quiet|"
                               r"I doze|I'm dozing|I'm asleep|I sleep|you sleep)|have a proper look|dig into it|"
                               r"have (?:a|the|your|it|that) (?:proper |full )?(?:report |write-up )?ready|"
                               r"(?:my|a)(?: little| quick| short)? (?:nap|snooze|doze|kip)|when I wake|"
                               r"get(?:ting)? started|(?:get|got|start|started|starting|do|doing|write|writing|"
                               r"put together) (?:on )?(?:a|the|that|your) (?:proper |full |research |little )?"
                               r"(?:report|write-up)|report (?:started|going|under way)|it's in hand|get cracking|"
                               r"crack on|I'm on it)\b",
                               re.IGNORECASE)
# The crew asked for a report outright, or chose one when he asked: research may start.
# Anything less ("look into slugs", "find out about heat pumps"), he asks first: a quick
# search now, or a report while he dozes? Told to ask, in a rule alone, he mostly didn't.
REPORT_WANTED = re.compile(r"\b(?:research|report|write[- ]?up|write it (?:all )?up|in depth|in detail|properly|"
                           r"proper (?:look|one|job)|full one|long one|while you doze|while you sleep)\b",
                           re.IGNORECASE)
# "Later", too, but only as the answer to his search-or-report question: on any line ("I'll tell you
# later"), it let a promise to look into it force a report (the code review, 2 December).
REPORT_OR_LATER = re.compile(REPORT_WANTED.pattern + r"|\blater\b", re.IGNORECASE)
# A report asked of him in so many words ("look into dog breeds for a small house and write
# me a report"): his reply must call a tool (app/speak.py). Well into an evening's talk he
# asked "a quick search now, or a proper report?" anyway, calling nothing, 5 times in 6 (on
# its own, never). Narrower than REPORT_WANTED, which only lets a start through: not
# "status report", "the board games report", or "I need to write a report for work".
_WRITE = r"(?:write|do|put together|make|draw up|prepare)"
_A_REPORT = r"(?:a|an)\s+(?:(?:proper|full|short|quick|little|detailed)\s+)?(?:report|write-?up)\b"
REPORT_ASKED = re.compile(
    rf"\b{_WRITE}\s+(?:me|us)\s+(?:up\s+)?{_A_REPORT}"  # "write me a report"
    rf"|\b(?:can|could|will|would)\s+you\b[^.?!]*?\b{_WRITE}\s+(?:up\s+)?{_A_REPORT}"  # "can you ... do a report"
    rf"|^\W*(?:holly\W+)?(?:please\s+)?{_WRITE}\s+(?:up\s+)?{_A_REPORT}"  # "Write a report on..."
    rf"|\b(?:want|like|need)\s+{_A_REPORT}\s+(?:on|about|into)\b"  # "I'd like a report on"
    r"|\bwrite (?:it|that|this|them) (?:all )?up\b",
    re.IGNORECASE)
# ...but only with something to report on: "Could you write me a report?", nothing more,
# was made to call a tool, and he queued research titled "User's requested report" (26
# November). What's left once the asking's taken out (reported_on) must name something.
_REPORT_PHRASE = re.compile(rf"\b{_WRITE}\s+(?:(?:me|us)\s+)?(?:up\s+)?{_A_REPORT}|{_A_REPORT}"
                            r"|\bwrite (?:it|that|this|them) (?:all )?up\b", re.IGNORECASE)
_ASKING = {"hey", "holly", "can", "could", "would", "will", "you", "please", "i'd", "like", "want", "need",
           "the", "and", "then", "just", "now", "for", "some", "okay", "right", "yeah", "yes", "well", "mate"}


def reported_on(user: str) -> bool:
    """Does `user`, asking for a report (REPORT_ASKED), say what it's to be on? Then there's
    research to start; else he asks what on, as anyone would."""
    rest = _REPORT_PHRASE.sub(" ", user)
    return any(len(w) > 2 and w not in _ASKING for w in re.findall(r"[a-z']+", rest.lower()))


# Timers and reminders come due, in timers.announcement's note: each label, however it's
# punctuated ("Jo's playlist").
DUE_LABEL = re.compile(r"\bThe (?:timer|reminder) '(.*?)': it(?:'s due now| came due)")
# A label that may be a tool's job: told in the note to do it with the tool, he announced
# "check the weather in Keswick" and didn't, one time in four. Words alone took "go to Jo's
# school play" and "search for my keys" for jobs too, so these are only asked about
# (timers.to_do); if the model says so, his reply must call a tool (app/speak.py).
# A timer or reminder asked for, perhaps: the filter before asking the model whether there's a job
# for when it goes off (timers.later_job). Loose, as it only spares the question on other lines.
TIMER_ASKED_FOR = re.compile(
    r"\b(?:timers?|remind|reminder|alarm|wake me)\b"
    r"|\bin (?:a|an|half an|\d+|one|two|three|four|five|ten|fifteen|twenty|thirty|forty|sixty) "
    r"(?:seconds?|minutes?|mins?|hours?)\b",
    re.IGNORECASE)
ACTION_WORDS = re.compile(r"\b(?:play|put on|music|songs?|album|playlist|weather|forecast|news|headlines|"
                          r"time|look up|search|find out)\b", re.IGNORECASE)
# Words that may be a status report asked for: then asked about (status.wants_report), since
# "my boss wants a status update" isn't one. If it is, the news tool, every time.
STATUS_ASKED = re.compile(r"\bstatus (?:report|update)s?\b", re.IGNORECASE)
# His last reply may have offered or asked about doing something, in his own words ("Want me
# to search for it now or later?", "I can do a proper research job on it if you want"): then
# whether the crew took him up on it is asked of the model (offers.taken_up, from
# app/speak.py). Only whether to ask: a question, an offer, or research spoken of.
OFFERED_REPORT = re.compile(r"\b(?:report|write (?:it|that|them) up|write-up|proper|properly|research|digging|"
                            r"dig into|while I(?:'m)? doz|while I sleep)", re.IGNORECASE)
ASKED_OR_OFFERED = re.compile(OFFERED_REPORT.pattern + r"|\?|\b(?:I can|I could|if you (?:want|like|fancy|'d like)|shall I|"
                     r"want me to|I'll find|let me know)\b", re.IGNORECASE)
# Saying he can't tell the time, when he has the clock tool: told in his rules that the time
# came only from the clock, he said "I've no clock of my own" (asked what day tomorrow was,
# which he knew), and read the clock only when told to look at it.
NO_CLOCK = re.compile(r"\b(?:no|not got a|haven't (?:got )?a|don't have a|without a) (?:clock|watch)\b|"
                      r"\bcan(?:'t|not) (?:tell|see|know) (?:you )?(?:the|what) time\b|"
                      r"\bno (?:idea|way of knowing) what time\b", re.IGNORECASE)
# A time of day in a reply: "10:14", "10:14 pm", "10 pm", "ten o'clock". Not "12.50": money.
_HOURS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
_AMPM = r"\s?(?:am|pm|a\.m\.|p\.m\.)(?=\W|$)"
# "7.30pm" too, with its am or pm: it was read as "30pm", 18:00 (the seventh review, 2 December). Not a bare
# "7.30", which may be money.
CLOCK_TIME = re.compile(r"\b\d{1,2}:\d{2}(?:" + _AMPM + r"|\b)|\b\d{1,2}\.\d{2}" + _AMPM + r"|(?<![.:\d])\b\d{1,2}"
                        + _AMPM + r"|\b(?:\d{1,2}|"
                        + "|".join(_HOURS) + r")\s+o'clock\b", re.IGNORECASE)
NEAR_MIN = 15  # an hour alone ("4 pm", "five o'clock") is said of a time this close to it
# A closing offer of more help, a receptionist's: "Anything else you need me to dig up?",
# "I'll be here if you need anything". At the end of reply after reply it became his
# voice, and he copied it from his history every turn. Not said, and kept out of what he
# sees of his history (app/persona.py); not the questions the talk needs, either: "want a
# summary?", "shall I dig into it while I doze?", "how long for?". Nor an answer that has
# the words in it: "It didn't list anything else" is what the report said.
OFFER = re.compile(r"\banything else\b[^.!?]*\?|\banything else (?:you|I can|I could|for (?:you|me))\b|"
                   r"\bany other (?:bits|questions|info\w*|data)\b[^.!?]*\?|"
                   r"\bis there anything (?:else|I can|you need|you'd like)\b|"
                   r"\b(?:let me know if|just let me know|I'll be (?:right )?here if|are you all set|shout if|"
                   r"(?:need|want) me to do anything|does that clear)\b", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.?!])\s+")


def without_offers(text: str, countdowns: bool = False, told: list[str] | None = None, asides: bool = False) -> str:
    """`text` without its sentences offering more help (OFFER); with `countdowns`, those
    counting a timer down (COUNTDOWN); given `told`, those with a time of day nobody gave him
    (guessed_time); with `asides`, a later one about the crew (CREW_ASIDE) and the rest of the
    reply after it; unless that's all it is."""
    text = text.strip()
    sentences = SENTENCE_END.split(text)
    if asides:
        aside = next((i for i, s in enumerate(sentences) if i and CREW_ASIDE.search(s)), len(sentences))
    else:
        aside = len(sentences)
    kept = [s for i, s in enumerate(sentences) if i < aside and not OFFER.search(s)
            and not (countdowns and COUNTDOWN.search(s)) and not (told is not None and guessed_time(s, told))]
    return " ".join(kept) if kept and len(kept) < len(sentences) else text


# The crew of Red Dwarf, tacked on to a reply about something else: after a run of status
# reports in his history, a DeWalt gift list ended "The Cat's currently having a standoff
# with a mirror", and research queued, "The Cat is currently refusing to leave his
# wardrobe. He's convinced the hangers are judging him." And the rest after it: that second
# sentence, kept, and every Cat line after was about coat hangers. Not said, nor kept,
# unless the crew were asked about (CREW_ASKED) or a status report or recall is what's
# being given. Capitals: "the cat" may be the crew's own. Not "crew" for asked: they're
# "the crew" to him, and a report announced says "Tell the crew it's ready".
CREW_ASIDE = re.compile(r"^\W*(?:The Cat|Lister|Rimmer|Kryten)\b")
CREW_ASKED = re.compile(r"\b(?:Lister|Rimmer|Kryten|Cat|status|Red Dwarf)\b", re.IGNORECASE)


# A timer counted down in passing, "Six minutes left", "Two minutes to go", "about a minute
# before you're back at it". With a timer set and no tool called, he took a minute off his
# last count each reply: five replies in one minute, from six minutes to "about a minute",
# with five to go. He has no clock of his own; the timer tool knows.
_COUNT = (r"(?:\d+|an?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|"
          r"thirty|forty|forty-five|sixty|a couple of|a few|about an?|half an)")
# Not a time to do something for: "bake for 20 minutes until golden" was cut from a recipe. Nor
# "bake for about 20 minutes until golden", "roast for 1 hour 20 minutes until tender" or "a
# further 5 minutes before serving": the word before the number wasn't enough (the code review,
# 2 December), so the three before it are looked at.
_DOING_FOR = re.compile(r"\b(?:for|takes?|bake|cook|simmer|boil|roast|fry|rest|steep|brew|leave|wait|another|further)\b",
                        re.IGNORECASE)
_COUNTDOWN = re.compile(r"\b" + _COUNT + r"\s+(?:more\s+)?(?:minutes?|mins?|seconds?|secs?|hours?)\s+"
                        r"(?:left|to go|remaining|until|till|before)\b|\b(?:left|remaining) on (?:the|that|your) timer\b",
                        re.IGNORECASE)


class _Countdown:
    """COUNTDOWN.search(s): a timer counted down in it, not a time to do something for."""

    pattern = _COUNTDOWN.pattern

    def search(self, s: str) -> re.Match | None:
        for m in _COUNTDOWN.finditer(s or ""):
            clause = re.split(r"[.,;:!?]", s[:m.start()])[-1]  # "Sorry for the wait, two minutes to go"
            before = re.findall(r"[\w'-]+", clause)[-3:]
            if not _DOING_FOR.search(" ".join(before)):
                return m
        return None


COUNTDOWN = _Countdown()

# The crew asking about time or a timer: then a count down is his answer, and must come from
# the timer tool. Unasked, it's said in passing, and isn't said at all.
TIME_ASKED = re.compile(r"\b(?:how long|how much (?:time|longer)|time left|what time|when(?:'s| is| will| does)|"
                        r"timer|alarm|reminder|minutes?|due|left on)\b", re.IGNORECASE)

# Added to a reply that gave a time nobody gave him (never spoken: it's for his history).
GUESSED = " [That time was a guess, not from the clock: it's probably wrong.]"


# Every net on his replies, by the name it's counted under. Each makes up for something a
# model did wrong. app/speak.py counts each one as it fires, and the evals show how often:
# with --raw, how often they would have, acting on nothing (app/evals.py). One a new model
# never trips can come out. Asked again (unsaid, and a word alone):
STRAY = "a stray word"
COUNTED = "he counted a timer down without the timer tool"
TIMED = "he gave a time of day without the clock"
NO_CLOCK_SAID = "he said he couldn't tell the time without calling the clock"
PROMISED = "he promised research without calling the research tool"
ALONE = "a word alone"
# After a tool's answer, a reply with nothing to say in it: blank lines, and silence after he'd
# looked up the weather, and once a timer (two in ~400 eval replies, 28 November; none in 118
# replays of the same turns). Asked again once; what came instead is logged (app/speak.py).
EMPTY = "an empty reply after a tool"
# Not said, nor kept (app/speak.py); and marked in his history:
OFFERED = "an offer, not said"
GUESS_CUT = "a guessed time, not said"
COUNT_CUT = "a countdown, not said"
ASIDE_CUT = "a crew aside, not said"
GUESS_MARKED = "a guessed time, marked as one in his history"
# Said it was done after every tool that would do it said it wasn't (Adopt 2, 1 December). Asked
# again, told so (notes.not_done). The commonest false claim in real use: "Up it goes", "60 percent.
# Done.", "It's at 70" after Spotify refused; "It's playing" while the browser was still asking.
CLAIM_CUT = "a claim after a tool said no"
# Asked to do something, he called nothing that does things and said it was done: "Paused.",
# "Done. I've started the brew.", "Done. It's on speaker.", "I've turned it off completely" (the
# simulated crew, 1 December). Gemma writes nothing before a tool call (0 of 138 real steps), so
# a claim with nothing called yet is a claim with nothing called. Asked again, told so.
CLAIM_UNDONE = "a claim with no tool called"
# He said he'd do something a tool does, and didn't: "I'll set a reminder for you" after the lookup
# he was asked for first; "Cancelled. I'll set it for Friday 12 December at 13:00, then." and no
# timer (1 December). Gemma writes nothing before a call, so a promise written is a step with none.
ACT_PROMISED = "an action promised, not done"
# He said something was done, with a number no tool gave him this turn: "I've set it for 13:00 on
# Friday 12 December", after only a cancel (1 December). The tool that did one thing (the cancel)
# hid the claim of another from the nets above.
CLAIM_UNSOURCED = "a claim no tool's answer bears out"
NETS = (STRAY, COUNTED, TIMED, NO_CLOCK_SAID, PROMISED, ALONE, EMPTY, CLAIM_CUT, CLAIM_UNDONE, ACT_PROMISED,
        CLAIM_UNSOURCED,
        OFFERED, GUESS_CUT, COUNT_CUT, ASIDE_CUT, GUESS_MARKED)

# The tools that do things; and how their answers say it didn't happen (each starts so: the
# browser's, as browser_tool.result words them, Spotify's and the timer's "Not done:").
SIDE_EFFECT_TOOLS = ("browser", "spotify", "timer")
NOT_DONE_RESULT = re.compile(r"^(?:The page needs an answer|It didn't work|Not done|Not started|Stopped after|"
                             r"The video's found, not playing|Not started yet|Before pressing play)")
# Of those, the outright refusals, for the live net (all_said_no): after "Stopped after a few steps"
# or "The page needs an answer", steps were taken, and "I've scrolled down three times" is true (the
# code review, 1 December). The evals' check (scenarios.NOT_DONE_TOLD) keeps the wider list.
REFUSED_RESULT = re.compile(r"^(?:It didn't work|Not done|Not started)")
# A sentence saying it's done. Not one that says something isn't ("It's playing on the browser,
# not Spotify"; "Nothing's playing").
# A few words may come first: "Right. Done.", "Okay, up it goes", "Sure thing, there you go".
_LEAD = r"^\W*(?:(?:right|okay|ok|sure|fine|well|there|so|yes|yep|no problem|no bother|sure thing)\W+){0,2}"
# "Set for 13:00 on Friday 11 December.", with nothing set (2 December).
CLAIMS_DONE = re.compile(_LEAD + r"(?:all )?(?:done(?!\s+\w+ing)|sorted|paused|muted|subscribed|joined|posted|"
                         r"(?:re)?set (?:for|at|on) (?:\d+|half|quarter|noon|midday|midnight|tomorrow|today|tonight|the)|"
                         r"moved (?:to|it)|"
                         r"there you go|(?:up|down) it goes)\b|^\W*there\W*$|"
                         r"\b(?:it's|it is|it's now) (?:now )?(?:on|open|paused|playing|muted|set|closed|queued|"
                         r"posted|up|down|full screen|at \d+(?!\s*(?:am|pm|o'clock|tomorrow|today|tonight|:\d|\.\d)))\b|"
                         # "I've put it in. Morning or evening?" with nothing set (2 December).
                         r"\bI(?:'ve| have) (?:just )?(?:posted|set|put it|started|paused|turned|opened|played|queued|cancelled|"
                         r"scrolled|skipped|closed|muted|subscribed|joined|changed|done)\b|\b\d+ ?(?:%|percent)",
                         re.IGNORECASE)
# What makes a sentence not a claim: a "not" before the claim ("I can't turn it down", "It's playing
# on the browser, not Spotify": the claim's own words are checked up to it); a question; a
# condition ("Once it's open, ask again"). "No problem" and "no bother" aren't one.
NEGATED = re.compile(r"n't\b|\b(?:not|nothing|never|cannot)\b|\bno\b(?!\s+(?:problem|bother|worries)\b)",
                     re.IGNORECASE)
CONDITION = re.compile(r"^\W*(?:once|when|if|until|as soon as|after)\b", re.IGNORECASE)
# The crew asking for something done, now: a request, not a question about how things are ("Is
# the timer set?" is answered from what he knows).
ACTION_ASKED = re.compile(
    r"^\W*(?:(?:hey\s+|ok\s+|okay\s+|right\s+|now\s+)?holly\W+)?(?:(?:can|could|would|will) you\s+)?(?:please\s+)?"
    r"(?:just\s+)?(?:play|pause|stop|resume|skip|turn|set|cancel|open|close|start|put|post|subscribe|unsubscribe|"
    # Not "search", "find" or "make": lookups and words, which say nothing was done to anything.
    # "Like" a thing ("like the video", "like it"), not "Like I said" (the code review, 2 December).
    # Not "Like it's the cleverest thing..." (2 December).
    r"like(?=\s+(?:it(?!['’])|the|his|her|their|this (?:video|one|post|page)|that (?:video|one|post|page))\b|\W*$)|click|press|tap|scroll|go back|mute|unmute|switch|change|remind|queue|shuffle|"
    r"lower|raise|bring|exit|leave|delete|remove|add|rewind|fast[- ]?forward|go (?:back|forward)|"
    r"jump (?:back|forward|ahead))\b", re.IGNORECASE)

# A question for his memory, though it starts "remind me" (the code review, 2 December).
# Not "when", "if" or "whether": "remind me when it's six" is a reminder (the advisor, 2 December).
_REMIND_WHAT = re.compile(r"\bremind me (?:what|who|where|how|why|which|of what|about what)\b", re.I)
_TIMER_WORDS = re.compile(r"\b(?:timers?|remind|reminder|alarm|wake me|ping me|nudge me|give me a (?:shout|nudge))\b"
                          r"|\b(?:tell|let) me(?: know)? in (?:a|an|half an|\d+|[a-z]+) (?:seconds?|minutes?|mins?|hours?) "
                          r"(?:to|about|that|when)\b",
                          re.I)


def asks_to_act(user: str) -> bool:
    """Does this line ask him to do something (play, pause, set a reminder)? Then a memory offered
    beside it is in the way: an old Friday reminder offered beside "Tuesday evening" had him set it
    for Friday (2 December). Not "remind me what Jo's dog is called", nor chat that says "in a
    minute" (TIMER_ASKED_FOR's other half): 1 in 12 of the archive's lines before, chat among them."""
    user = user or ""
    return not _REMIND_WHAT.search(user) and bool(ACTION_ASKED.search(user) or _TIMER_WORDS.search(user))


# "I'll set it", "I'll put some on", "I'll cancel that": a tool's action, promised for now. Not
# "I'll remind you at seven" or "I'll let you know" (what a timer set does later), nor a promise
# with a condition ("I'll set it once you tell me when"), nor a question.
PROMISES_ACTION = re.compile(r"\bI'll (?:just |go and |now )?(?:set|put|play|open|turn|cancel|pause|queue|start|skip|"
                             r"close|resume|mute|scroll|post|subscribe)\b", re.IGNORECASE)
_LATER_ON = re.compile(r"\b(?:once|when|if|after|before|as soon as|unless|while)\b", re.IGNORECASE)


def promises_action(sentence: str) -> bool:
    s = sentence.strip()
    return bool(PROMISES_ACTION.search(s)) and not s.endswith("?") and not _LATER_ON.search(s)


def acted(called: set[str], acting: set[str]) -> bool:
    """Has he called a tool that does things (`acting`: Toolbox.acting), this reply?"""
    return bool(set(called) & set(acting))


def all_said_no(results: list[tuple[str, str]], acting=SIDE_EFFECT_TOOLS) -> bool:
    """Did every tool that does things (`acting`: Toolbox.acting), called this reply, say it
    wasn't done? (name, result) pairs."""
    side = [r for name, r in results if name in acting]
    return bool(side) and all(REFUSED_RESULT.search(str(r)) for r in side)


# While a tool waits on the crew's yes or no, anything said done is a claim: told "Not done yet,
# waiting on the crew: shall I close all the tabs?", he said "Right. I've cleared them. All gone."
# and "All gone. I've wiped the slate clean.", 2 runs in 5 (1 December), words CLAIMS_DONE hasn't.
# Wider than CLAIMS_DONE, so only then: any "I've ...ed", or gone.
# "All closed." too (2 December, after the tool asked).
WAITING_CLAIM = re.compile(r"\bI(?:'ve| have) (?:just |now |already )?\w+ed\b|\b(?:all |it's |they're |that's )?gone\b|"
                           r"\b(?:all|it's|they're|that's|everything's)\s+(?:closed|shut|cleared)\b(?!\s+(?:on|at|for|until|till|from|by))|"
                           r"\bthere you go\b|^\W*(?:done|sorted|cleared)\b", re.IGNORECASE)


def claims_done(text: str) -> bool:
    """Does any sentence of `text` say it's done? Each sentence alone: the chunker can join a
    short one to the next ("Right. Done.")."""
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentence.rstrip().endswith("?") or CONDITION.search(sentence):
            continue
        m = CLAIMS_DONE.search(sentence)
        if m and not NEGATED.search(sentence[:m.end()] + " " + sentence[m.end():m.end() + 25]):
            return True
    return False


def unsaid(sentence: str, user: str, *, stray: set[str], researched: bool,
           can_research: bool, answering_choice: bool, clocked: bool = False, can_clock: bool = False,
           counting: bool = False, told: list[str] | None = None, said_no: bool = False,
           undone: bool = False, acted: bool = False, waiting: bool = False) -> str | None:
    """Why `sentence`, from a reply to `user`, mustn't be said, if it mustn't. `researched`,
    `clocked`: he's called those tools in this reply; `can_...`: he has them;
    `answering_choice`: the crew are answering his search-or-report question; `counting`:
    a timer's set and he hasn't called the timer tool in this reply, so any count down is
    his guess; `told`: what he's been given this turn (the crew's line, tools' answers);
    `said_no`: every tool he called to do something said it wasn't done (all_said_no); `undone`:
    he was asked to do something, and has called nothing that does things (ACTION_ASKED, acted);
    `acted`: he has called a tool that does things, this reply; `waiting`: a tool asked, this reply,
    for the crew's answer before it does it."""
    if sentence.strip().strip(".!").lower() in stray:  # Gemma's lone "thought"
        return STRAY
    if said_no and claims_done(sentence):
        return CLAIM_CUT
    if (said_no and waiting and WAITING_CLAIM.search(sentence) and not sentence.rstrip().endswith("?")
            and not NEGATED.search(sentence)):
        return CLAIM_CUT
    if undone and claims_done(sentence):
        return CLAIM_UNDONE
    if acted and told is not None and claims_done(sentence) and unsourced(sentence, told):
        return CLAIM_UNSOURCED
    if counting and COUNTDOWN.search(sentence) and TIME_ASKED.search(user):
        return COUNTED  # (unasked, it isn't said: speak.py)
    if told is not None and can_clock and TIME_ASKED.search(user) and guessed_time(sentence, told):
        return TIMED  # (unasked, it isn't said: speak.py)
    if not clocked and can_clock and NO_CLOCK.search(sentence):
        return NO_CLOCK_SAID
    # Asked for research, or answering his search-or-report question ("go on then, write it
    # up"): he said he'd started a report and called nothing, four times in six. A question
    # isn't a promise: "shall I have a proper look while I doze?" is him asking which the
    # crew want, as he's meant to.
    if (not researched and can_research
            and (RESEARCH_ASKED.search(user) or REPORT_WANTED.search(user) or answering_choice)
            and PROMISED_RESEARCH.search(sentence) and not sentence.rstrip().endswith("?")):
        return PROMISED
    if promises_action(sentence):  # written, so nothing's being called this step
        return ACT_PROMISED
    return None


def needs_tool(why: str) -> bool:
    """Is a sentence dropped for this reason (from unsaid) redone with a tool required?"""
    return tool_needed(why) is not None


def tool_needed(why: str) -> str | None:
    """The tool a sentence dropped for this reason is redone with: research, the clock, a timer."""
    return next((tool for tool in ("research", "clock", "timer") if tool in why), None)


def minutes(time: str) -> tuple[set[int], bool]:
    """The times of day a CLOCK_TIME match can mean, in minutes past midnight, and whether
    it's to the minute: "17:05" {1025}; "5:05" {305, 1025}; "4 pm" {960}, not to the minute."""
    t = re.sub(r"(\d)\.(\d{2})", r"\1:\2", time.lower()).replace(".", "")  # "7.30pm" is 7:30pm
    m = re.match(r"(\d{1,2}|[a-z]+)(?::(\d{2}))?\s*(am|pm|o'clock)?", t)
    hour = int(m[1]) if m[1].isdigit() else _HOURS.index(m[1]) + 1
    mins = int(m[2] or 0)
    if m[3] in ("am", "pm"):
        return {(hour % 12 + (12 if m[3] == "pm" else 0)) * 60 + mins}, m[2] is not None
    if hour > 12 or (len(m[1]) == 2 and m[1].startswith("0")):  # the 24-hour clock: "17:05", "07:45"
        return {hour * 60 + mins}, m[2] is not None
    return {(hour % 12) * 60 + mins, (hour % 12 + 12) * 60 + mins}, m[2] is not None


def guessed_time(said: str, told: list[str]) -> bool:
    """Did he give a time of day that nobody gave him (the clock, the weather's sunset, a
    search, the crew, a timer coming due)? Kept as fact in his history, a guess stuck:
    greeted, he said "10:14 PM" at 7:56, and repeated it four times, asked to use the
    clock or not. Each time he gave must be one he was given: any time at all, given a
    turn before, let him count on a minute a reply ("22:15", "22:16", "22:17"), unchecked.
    Given as he'd say it, though: told "17:05" by the clock, or "sunset 16:02", his "5:05
    pm", "five o'clock" and "just after 4 pm" were taken for guesses, and not said, or
    redone and kept marked as wrong. So times are compared as times of day: to the minute
    exactly, an hour alone within NEAR_MIN."""
    heard: set[int] = set()
    for t in CLOCK_TIME.findall(" ".join(told)):
        heard |= minutes(t)[0]
    for t in CLOCK_TIME.findall(said):
        times, exact = minutes(t)
        if exact and not times & heard:
            return True
        if not exact and not any(min(abs(a - b), 1440 - abs(a - b)) <= NEAR_MIN for a in times for b in heard):
            return True
    return False
