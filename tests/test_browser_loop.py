"""The step loop (browser_steps.Steps) on a fake browser and a scripted model: no Chrome, no
LM Studio. What it does with each answer, the three-step limit, "carry on", and that nothing
risky is ever clicked or submitted."""

from app import browser_steps as bs


class FakeBrowser:
    """Pages by URL, each a list of elements; clicking a link goes where it points."""

    HEIGHT, VIEWPORT = 3000, 900  # every page: room to scroll

    def __init__(self, pages: dict[str, list[dict]]):
        self.pages, self.at, self.log = pages, "about:blank", []
        # What the page shows, as Steps checks it after each action. Reading it isn't logged.
        self.fullscreen = self.muted = self.unsaved = False
        self.volume, self.y, self.seconds = 60, 0, 300

    def read(self):
        return [dict(e, n=i) for i, e in enumerate(self.pages.get(self.at, []))]

    def title(self):
        return self.at

    def url(self):
        return self.at

    def go(self, url):
        self.log.append(("go", url))
        self.at = url

    def click(self, el):
        self.log.append(("click", el["name"]))
        if el.get("href"):
            self.at = el["href"]
        if el["name"] == "Play" or el.get("href") == WATCH:  # a watch page starts by itself
            self.playing = True

    playing = False

    def media(self):
        return {"found": self.at in (SHOW, WATCH), "playing": self.playing, "fullscreen": self.fullscreen,
                "muted": self.muted, "volume": self.volume, "seconds": self.seconds}

    def state(self):
        return {"y": self.y, "height": self.HEIGHT, "viewport": self.VIEWPORT, "unsaved": self.unsaved}

    def show_media(self):
        self.log.append(("show media",))

    def command(self, name, url=""):
        self.log.append(("command", name, url))
        if name in ("pause", "resume"):
            self.playing = name == "resume"
        elif name in ("fullscreen", "exit_fullscreen"):
            self.fullscreen = name == "fullscreen"
        elif name in ("mute", "unmute"):
            self.muted = name == "mute"
        elif name == "seek":
            self.seconds = max(0, self.seconds + int(url))
        elif name in ("volume_up", "volume_down"):
            self.volume = max(5, min(100, self.volume + (20 if name == "volume_up" else -20)))
            self.muted = self.muted and name == "volume_down"
        elif name == "volume_set":  # as the page script sets it: 0 is muted
            self.volume, self.muted = int(url), int(url) == 0

    def type(self, el, words, enter):
        self.log.append(("type", el["name"], words, enter))
        if enter and el.get("goes"):
            self.at = el["goes"]

    def scroll(self, down, end=False):
        self.log.append(("scroll", down) + (("end",) if end else ()))
        bottom = self.HEIGHT - self.VIEWPORT
        self.y = (bottom if down else 0) if end else max(0, min(bottom, self.y + (700 if down else -700)))

    def screenshot(self, pairs):
        self.log.append(("screenshot", [label for _, label in pairs]))
        return b"\xff\xd8 a picture"


class ScriptedLm:
    """Answers in turn; keeps what it was asked."""

    def __init__(self, *answers):
        self.answers, self.asked, self.images = list(answers), [], []

    def ask_sure(self, system, user, model=None, max_tokens=60, reasoning="none", image=None):
        self.asked.append(user)
        self.images.append(image)
        return self.answers.pop(0), 0.99


HOME = "https://tv.example/"
RESULTS = "https://tv.example/search?q=quiz"
SHOW = "https://tv.example/quiz"
CLIPS = "https://tv.example/clips"
WATCH = "https://tv.example/watch?v=quiz"
PAGES = {
    HOME: [{"kind": "link", "name": "Search", "href": RESULTS + "&blank"},
           {"kind": "search box", "name": "Search TV", "goes": RESULTS}],
    RESULTS: [{"kind": "link", "name": "The Quiz", "href": SHOW}],
    SHOW: [{"kind": "button", "name": "Play"}, {"kind": "button", "name": "Buy the box set"},
           {"kind": "text box", "name": "Your message"}, {"kind": "button", "name": "Submit"},
           {"kind": "button", "name": "Full screen (f)"}],  # the player, its full screen button with it
    CLIPS: [{"kind": "link", "name": "The Quiz: the best bits", "href": WATCH}],  # no player yet
    WATCH: [{"kind": "button", "name": "Pause (k)"}, {"kind": "button", "name": "Full screen (f)"}],
}


def run(*answers, request="play the quiz", done=None):
    b, lm = FakeBrowser(PAGES), ScriptedLm(*answers)
    said = bs.Steps(b, lm, None, say=lambda *_: None).do(request, done)
    return said, b, lm


def test_three_steps_then_it_asks_to_carry_on():
    said, b, _ = run(f"OPEN {HOME}", "TYPE 2 quiz", "CLICK 1")
    assert said == "That's 3 steps in. Want me to carry on?"
    assert [e for e in b.log if e[0] != "screenshot"] == [("go", HOME), ("type", "Search TV", "quiz", True),
                                                           ("click", "The Quiz")]


def test_carrying_on_counts_afresh():
    done: list[str] = []
    run(f"OPEN {HOME}", "TYPE 2 quiz", "CLICK 1", done=done)
    b, lm = FakeBrowser(PAGES), ScriptedLm("SCROLL DOWN", "DONE")
    b.at = SHOW
    assert bs.Steps(b, lm, None, say=lambda *_: None).do("show me the quiz", done) == "Done."


def at_the_show(*answers):
    b = FakeBrowser(PAGES)
    b.at = SHOW
    return b, bs.Steps(b, ScriptedLm(*answers), None, say=lambda *_: None)


def test_before_pressing_play_he_asks_about_full_screen():
    """Asked first, so he isn't talking over the sound (the user, 30 November)."""
    b, steps = at_the_show("CLICK 1")
    assert steps.do("play the quiz") == bs.FULLSCREEN_ASK
    assert ("click", "Play") not in b.log  # not yet
    assert steps.answer(True) == "It's playing, full screen."
    assert b.log == [("screenshot", ["1", "2", "3"]), ("click", "Play"), ("command", "fullscreen", "")]


def test_from_a_list_he_finds_the_video_first_and_asks_with_it_paused():
    """No player on a list of results: asked there, it was before he'd found the video (the user,
    30 November). Opened, it starts by itself: paused while he asks, carried on after."""
    b = FakeBrowser(PAGES)
    b.at = CLIPS
    steps = bs.Steps(b, ScriptedLm("CLICK 1"), None, say=lambda *_: None)
    assert steps.do("play the best bits of the quiz") == bs.FULLSCREEN_ASK
    assert [e for e in b.log if e[0] != "screenshot"] == [("click", "The Quiz: the best bits"),
                                                           ("command", "pause", "")]
    assert steps.answer(True) == "It's playing, full screen."
    assert b.log[-2:] == [("command", "resume", ""), ("command", "fullscreen", "")]


def test_done_with_it_playing_by_itself_he_still_asks():
    b = FakeBrowser(PAGES)
    b.at, b.playing = WATCH, True
    steps = bs.Steps(b, ScriptedLm("DONE"), None, say=lambda *_: None)
    assert steps.do("play the quiz clip") == bs.FULLSCREEN_ASK and ("command", "pause", "") in b.log
    assert steps.answer(False) == "It's playing." and b.log[-2:] == [("command", "resume", ""), ("show media",)]


def test_no_to_full_screen_brings_the_video_into_view():
    b, steps = at_the_show("CLICK 1")
    steps.do("play the quiz")
    assert steps.answer(False) == "It's playing." and ("show media",) in b.log


def test_said_in_the_request_he_doesnt_ask():
    b, steps = at_the_show("CLICK 1")
    assert steps.do("play the quiz full screen") == "It's playing, full screen."
    b, steps = at_the_show("CLICK 1")
    assert steps.do("play the quiz, not full screen") == "It's playing."


def test_a_browser_command_is_carried_out():
    b, steps = at_the_show("EXIT FULLSCREEN")
    assert steps.do("come out of full screen") == "Done."
    assert ("command", "exit_fullscreen", "") in b.log


def test_a_scroll_doesnt_count():
    said, b, _ = run(f"OPEN {HOME}", "SCROLL DOWN", "SCROLL DOWN", "TYPE 2 quiz", "DONE")
    assert said == "Done."


def test_a_form_field_is_filled_not_submitted():
    b, lm = FakeBrowser(PAGES), ScriptedLm("TYPE 2 see you at six", "DONE")
    b.at = SHOW
    bs.Steps(b, lm, None, say=lambda *_: None).do("say see you at six in the message box")
    assert ("type", "Your message", "see you at six", False) in b.log


def test_buttons_that_spend_or_submit_are_never_offered():
    b, lm = FakeBrowser(PAGES), ScriptedLm("DONE")
    b.at, b.seconds = SHOW, 0  # a video not yet started: "play it" is the model's
    bs.Steps(b, lm, None, say=lambda *_: None).do("play it")
    assert "Buy the box set" not in lm.asked[0] and "Submit" not in lm.asked[0] and "Play" in lm.asked[0]


def test_a_risky_request_never_reaches_the_browser():
    said, b, lm = run(request="buy the box set")
    assert said.startswith("That's one I can't do") and b.log == [] and lm.asked == []


def test_an_answer_that_cant_be_done_is_asked_again_with_why():
    said, b, lm = run(f"OPEN {HOME}", "TYPE 1 quiz", "TYPE 2 quiz", "DONE")
    assert said == "Done."
    assert "1 is a link, not a box" in lm.asked[2]
    assert ("type", "Search TV", "quiz", True) in b.log


def test_unsure_from_the_text_it_looks_before_asking_the_crew():
    b, lm = FakeBrowser(PAGES), ScriptedLm("ASK Which quiz?", "ASK Which quiz do you mean?")
    b.at = RESULTS
    said = bs.Steps(b, lm, None, say=lambda *_: None, look="fallback").do("play the quiz")
    assert said == "Which quiz do you mean?"
    assert lm.images == [None, b"\xff\xd8 a picture"] and "yellow label" in lm.asked[1]
    assert ("screenshot", ["1"]) in b.log


def test_a_request_about_looks_shows_the_screen_from_the_start():
    b, lm = FakeBrowser(PAGES), ScriptedLm("CLICK 1", "DONE")
    b.at = SHOW
    bs.Steps(b, lm, None, say=lambda *_: None, look="fallback").do("click the green button")
    assert lm.images[0] is not None


def test_as_a_fallback_otherwise_no_screenshot():
    b, lm = FakeBrowser(PAGES), ScriptedLm(f"OPEN {HOME}", "TYPE 2 quiz", "CLICK 1")
    bs.Steps(b, lm, None, say=lambda *_: None, look="fallback").do("play the quiz")
    assert not any(lm.images) and not any(e[0] == "screenshot" for e in b.log)


def test_by_default_he_sees_the_screen_whenever_theres_a_page():
    """20 of 26 steps about looks right with the screen, 8 without (30 November)."""
    said, b, lm = run(f"OPEN {HOME}", "TYPE 2 quiz", "CLICK 1")
    assert lm.images == [None, b"\xff\xd8 a picture", b"\xff\xd8 a picture"]  # a blank page: nothing to see


def test_a_players_full_screen_button_is_done_as_the_command():
    """A script's click can't start full screen; the command lends a gesture."""
    pages = dict(PAGES, **{SHOW: PAGES[SHOW] + [{"kind": "button", "name": "Full screen (f)"}]})
    b = FakeBrowser(pages)
    b.at = SHOW
    said = bs.Steps(b, ScriptedLm("CLICK 3"), None, say=lambda *_: None).do("make it full screen")
    assert said == "Done." and ("command", "fullscreen", "") in b.log and ("click", "Full screen (f)") not in b.log


def test_a_refusal_from_the_browser_is_said_not_raised():
    """The extension refuses a listed site, or a button: Holly says so."""
    from app.browser_link import Refused

    class Refusing(FakeBrowser):
        def go(self, url):
            raise Refused("go", "that's one of the sites you've told me to leave alone")

    said = bs.Steps(Refusing(PAGES), ScriptedLm(f"OPEN {HOME}"), None, say=lambda *_: None).do("open the TV site")
    assert said == "I couldn't: that's one of the sites you've told me to leave alone."
