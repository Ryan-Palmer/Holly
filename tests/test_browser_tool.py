"""The browser tool (app/browser_tool.py): what it tells Holly to do next, and answers coming back
to it (full screen, carry on), on a fake browser with a scripted model: no Chrome, no LM Studio."""

from app import browser_tool as bt
from tests.test_browser_loop import PAGES, SHOW, FakeBrowser, ScriptedLm


def tool(*answers, at=None):
    b = FakeBrowser(PAGES)
    if at:
        b.at = at
    t = bt.BrowserTool(b, ScriptedLm(*answers), None)
    t.steps.say = lambda *_: None
    return t, b


def test_before_play_he_asks_and_the_answer_comes_back():
    t, b = tool("CLICK 1", at=SHOW)
    first = t.handle("play the quiz")
    assert "full screen" in first and "stop there" in first and ("click", "Play") not in b.log
    second = t.handle("yes please")
    assert second.startswith("It's playing, full screen.") and ("command", "fullscreen", "") in b.log


def test_the_crews_own_yes_counts_when_he_rewords_it():
    # "Yes, full screen please." came to the tool as "make it full screen": a new request by its
    # words, and the held-back play never happened (the "full screen, answered" scenario).
    t, b = tool("CLICK 1", at=SHOW)
    t.handle("play the quiz")
    assert t.handle("make it full screen", "Yes, full screen please.").startswith("It's playing, full screen.")
    assert ("command", "fullscreen", "") in b.log


def test_not_full_screen_said_anywhere_is_the_answer():
    # Asked about full screen: "Holly, I want you to play it, I just don't want you to put it full
    # screen" was a new request by its first words, and he asked again (30 November).
    t, b = tool("CLICK 1", at=SHOW)
    t.handle("play the quiz")
    said = "Holly, I want you to play it, I just don't want you to put it full screen"
    assert t.handle("play it, not full screen", said).startswith("It's playing.")
    assert ("show media",) in b.log and ("command", "fullscreen", "") not in b.log


def test_not_yet_is_neither():
    assert bt.yes_or_no("Not yet") is None and bt.yes_or_no("Hang on") is None
    assert bt.yes_or_no("come out of full screen") is None  # a request of its own
    assert bt.yes_or_no("Hey Holly, no thanks") is False and bt.yes_or_no("Yes please Holly") is True


def test_a_scroll_alone_is_done_as_said():
    # "Scroll down a little bit more" ran three scrolls and asked to carry on; "scroll back up to
    # the top" stopped three screenfuls short (30 November). Now one scroll, or right to the end,
    # and no model.
    from app import browser_steps as bs

    t, b = tool()
    assert t.handle("scroll down a little bit more").startswith("Done")
    assert t.handle("scroll YouTube back to the top please").startswith("Done")
    assert [x for x in b.log if x[0] == "scroll"] == [("scroll", True), ("scroll", False, "end")]
    assert bs.scroll_said("scroll down to the comments") is None  # somewhere to get to: the model's
    assert bs.parse_step("SCROLL TOP", 0).text == "TOP" and bs.parse_step("SCROLL BOTTOM", 0).text == "BOTTOM"


def test_each_step_goes_in_his_event_log():
    import asyncio

    from app.tools import Turn

    class Log:
        def __init__(self):
            self.got = []

        def live(self, kind, turn=None, **data):
            self.got.append((kind, turn, data))

    t, b = tool("CLICK 1", at=SHOW)
    t.steps.say = t.step
    t.events = Log()
    asyncio.run(t.run({"request": "play the quiz"}, Turn(user="Play the quiz", number=7, times=None)))
    kinds = [k for k, _, _ in t.events.got]
    assert kinds[0] == "browser" and "browser_step" in kinds and kinds[-1] == "browser_done"
    step = next(d for k, _, d in t.events.got if k == "browser_step")
    assert "CLICK 1" in step["line"] and "after_s" in step and all(n == 7 for _, n, _ in t.events.got)


def test_no_to_full_screen():
    t, b = tool("CLICK 1", at=SHOW)
    t.handle("play the quiz")
    assert t.handle("no, just play it").startswith("It's playing.") and ("show media",) in b.log


def test_after_a_few_steps_he_asks_to_carry_on_and_does():
    t, b = tool("OPEN https://tv.example/", "TYPE 2 quiz", "CLICK 1", "DONE")
    assert "carry on" in t.handle("find the quiz on the TV site")
    assert t.handle("carry on").startswith("Done: on")


def test_something_else_is_a_new_request():
    t, b = tool("CLICK 1", "EXIT FULLSCREEN", at=SHOW)
    t.handle("play the quiz")  # he asks about full screen...
    assert t.handle("come out of full screen").startswith("Done")  # ...they ask for something else
    assert ("command", "exit_fullscreen", "") in b.log


def test_a_refusal_is_for_telling():
    from app.browser_link import NotConnected

    class Closed(FakeBrowser):
        def go(self, url):
            raise NotConnected("Chrome isn't connected: is it open, with Holly's extension?")

    t = bt.BrowserTool(Closed(PAGES), ScriptedLm("OPEN https://tv.example/"), None)
    t.steps.say = lambda *_: None
    said = t.handle("open the TV site")
    assert said.startswith("It didn't work: Chrome isn't connected") and said.endswith("in a few words.")


def test_the_canned_browser_opens_any_site():
    c = bt.CannedBrowser()
    c.go("https://www.bbc.co.uk/iplayer")
    assert c.title() == "www.bbc.co.uk" and c.read() == [] and not c.media()["found"]
