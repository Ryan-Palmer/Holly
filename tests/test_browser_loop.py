"""The step loop (browser_steps.Steps) on a fake browser and a scripted model: no Chrome, no
LM Studio. What it does with each answer, the three-step limit, "carry on", and that nothing
risky is ever clicked or submitted."""

from app import browser_steps as bs


class FakeBrowser:
    """Pages by URL, each a list of elements; clicking a link goes where it points."""

    def __init__(self, pages: dict[str, list[dict]]):
        self.pages, self.at, self.log = pages, "about:blank", []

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

    def type(self, el, words, enter):
        self.log.append(("type", el["name"], words, enter))
        if enter and el.get("goes"):
            self.at = el["goes"]

    def scroll(self, down):
        self.log.append(("scroll", down))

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
PAGES = {
    HOME: [{"kind": "link", "name": "Search", "href": RESULTS + "&blank"},
           {"kind": "search box", "name": "Search TV", "goes": RESULTS}],
    RESULTS: [{"kind": "link", "name": "The Quiz", "href": SHOW}],
    SHOW: [{"kind": "button", "name": "Play"}, {"kind": "button", "name": "Buy the box set"},
           {"kind": "text box", "name": "Your message"}, {"kind": "button", "name": "Submit"}],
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
    b, lm = FakeBrowser(PAGES), ScriptedLm("CLICK 1", "DONE")
    b.at = SHOW
    assert bs.Steps(b, lm, None, say=lambda *_: None).do("play the quiz", done) == "Done."
    assert ("click", "Play") in b.log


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
    b.at = SHOW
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
