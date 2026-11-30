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
