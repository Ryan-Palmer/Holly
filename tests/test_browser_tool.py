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


def test_their_answer_counts_however_he_passes_it_on():
    # Passed on as the whole request again, in new words: taken for something new, and the
    # question dropped (the "not full screen, answered" scenario, 1 December).
    t, b = tool("CLICK 1", at=SHOW)
    t.handle("play the quiz")
    said = "Holly, I want you to play it, I just don't want you to put it full screen"
    assert t.handle("open the TV site and play the quiz", said).startswith("It's playing.")
    assert ("command", "fullscreen", "") not in b.log


def test_whats_on_is_answered_from_the_page():
    # Asked "what am I watching?", he once named a subject from nothing (1 December).
    t, b = tool(at=SHOW)  # no model asked
    b.playing = True
    said = t.handle("what am I watching", "Holly, what am I watching?")
    assert said.startswith(f"On screen: '{SHOW}'") and "playing" in said


def test_a_refused_request_is_told_as_theirs_to_do():
    # Asked to post a comment, he called nothing and said "I've posted it" (1 December).
    t, b = tool()
    said = t.handle("post a comment saying great video")
    assert said.startswith("Not done:") and "crew's" in said and b.log == []
    assert bt.needs_the_browser("Holly, post a comment saying great video.")
    assert bt.needs_the_browser("Holly, what am I watching?")
    assert not bt.needs_the_browser("I need to pay the gas bill") and not bt.needs_the_browser("I'll post a letter")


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


def test_the_crews_own_words_are_the_request():
    # "Holly, could you play the TechLinked video please?" came as "search YouTube for TechLinked
    # and play the first video", and it searched with the video on screen (1 December).
    t, b = tool("DONE")
    t.handle("search YouTube for TechLinked and play the first video",
             "Holly, could you play the TechLinked video please?")
    asked = t.steps.lm.asked[0]
    assert 'in their own words: "could you play the TechLinked video please?"' in asked
    assert 'Holly\'s guess at it, which may be wrong (their words come first): "search YouTube for TechLinked' in asked


def test_the_videos_volume_is_turned_as_said():
    # "Turn down the video a bit" went to Spotify, and the browser had no volume (1 December).
    from app import browser_steps as bs

    t, b = tool()
    assert t.handle("turn the volume down", "Holly, could you turn down the video a bit?").startswith("Done")
    assert t.handle("turn it up a lot").startswith("Done") and t.handle("mute it").startswith("Done")
    assert [x[1] for x in b.log if x[0] == "command"] == ["volume_down", "volume_up", "volume_up", "mute"]
    assert bs.parse_step("VOLUME DOWN", 0).text == "volume_down" and bs.parse_step("UNMUTE", 0).text == "unmute"
    assert bs.volume_said("turn off the TV") is None


PLAIN = ["Holly, could you turn down the video a bit?", "turn it down", "Turn the volume up a lot please", "louder",
         "mute it", "Pause it, Holly", "pause the video please", "resume", "Could you make it full screen?",
         "Holly, could you exit full screen please?", "Could you scroll back up to the top please?",
         "go to the bottom of the page", "close this tab", "open a new tab", "go back", "Hey Holly, unmute"]
NOT_PLAIN = ["could you turn down the heating?", "turn up the heating", "go back to what we were saying earlier",
             "pause for a minute, I want to think", "Holly, could you play the TechLinked video please?",
             "what is full screen", "could you scroll down to the comments please?", "Close the iPlayer tab please"]


def test_plain_browser_commands():
    assert [s for s in PLAIN if not bt.plain_command(s)] == []
    assert [s for s in NOT_PLAIN if bt.plain_command(s)] == []


def test_a_plain_command_with_the_browser_in_use_must_call_a_tool(make_holly):
    # "Turn down the video a bit": "Done.", with nothing called, 2 times in 8 (1 December).
    import asyncio

    from conftest import FakeLm

    lm = FakeLm(["I've no browser open for that.", "I'll turn it down for you then.",
                 "I'm a computer, not a thermostat."] * 3)
    holly = make_holly(lm)

    def choice(said):
        n = len(lm.requests)
        asyncio.run(holly.respond(said))
        return lm.requests[n]["tool_choice"]

    assert choice("Turn it down a bit") is None  # the browser not used yet: left to him
    holly.toolbox.by_name["browser"].request = "play the Tom Scott video"
    assert choice("Turn it down a bit, Holly") == "required"
    # Named, as "required" alone can't say which: made to call one, he called the clock (1 December).
    assert "That's for the browser tool, so call it." in lm.requests[-1]["messages"][-1]["content"]
    assert choice("Turn up the heating") is None  # not a browser command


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


def test_an_old_question_isnt_answered_turns_later():
    """Asked "Full screen?" about the wrong video, they talked of other things for two turns, then
    "Go on then": the wrong video was played (30 November). Turns later, it's a new request."""
    t, b = tool("CLICK 1", "CLICK 1", at=SHOW)
    t.turn_number = 4
    assert "full screen" in t.handle("play the quiz")
    t.turn_number = 7
    again = t.handle("play the quiz", "Go on then")
    assert "full screen" in again and ("click", "Play") not in b.log  # asked afresh, not played


def test_the_next_turns_answer_still_counts():
    t, b = tool("CLICK 1", at=SHOW)
    t.turn_number = 4
    t.handle("play the quiz")
    t.turn_number = 5
    assert t.handle("play the quiz", "Go on then").startswith("It's playing, full screen.")


def test_something_new_asked_for_isnt_taken_as_the_answer():
    """'No, search for the news instead': the model passes on a new request; the "no" in the crew's
    words mustn't play the held-back video, not full screen."""
    t, b = tool("CLICK 1", "DONE", at=SHOW)
    t.handle("play the quiz")
    out = t.handle("search the TV site for the news", "No, search for the news instead")
    assert out.startswith("Done") and ("click", "Play") not in b.log and t.steps.pending is None


def test_closing_the_tab_is_done_as_said():
    """No model: "close the iPlayer tab" came back DONE with the tab still open (30 November)."""
    from app import browser_steps as bs

    t, b = tool(at=SHOW)  # no answers scripted: the model isn't asked
    assert t.handle("close the iPlayer tab").startswith("Done")
    assert ("command", "close_tab", "") in b.log
    for said in ("close tab", "Close this tab please", "Holly, could you close the YouTube tab?",
                 "close that tab"):
        assert bs.close_tab_said(said), said
    for said in ("don't close the tab", "close the other tabs", "close the cookie banner",
                 "open a new tab", "close all the tabs"):
        assert not bs.close_tab_said(said), said


def test_why_full_screen_failed_is_kept():
    from app import browser_steps as bs

    class Stubborn(type(tool()[1])):
        def command(self, name, url=""):
            if name == "fullscreen":
                raise RuntimeError("the player wouldn't go full screen")
            super().command(name, url)
    lines = []
    s = bs.Steps(Stubborn(PAGES), None, None, say=lines.append)
    s.full = True
    assert s.shown() == "It's playing, but it wouldn't go full screen."
    assert any("the player wouldn't go full screen" in x for x in lines)


def test_a_plain_media_command_is_done_as_said():
    # "Pause it", with nothing playing, went to the model, which opened a channel's page and asked
    # "what do you want me to pause?"; he said "It's paused." (1 December).
    from app import browser_steps as bs

    t, b = tool(at=SHOW)  # no model asked
    b.playing = True
    assert t.handle("pause", "Pause it, Holly.").startswith("Done")
    assert t.handle("come out of full screen please").startswith("Done")
    assert [x[1] for x in b.log if x[0] == "command"] == ["pause", "exit_fullscreen"]
    assert bs.media_said("pause for a minute, I want to think") is None
    c = bt.CannedBrowser()  # with no video, the extension's own refusal, told as it is
    c.go("https://www.youtube.com/")
    t2 = bt.BrowserTool(c, None, None)
    t2.steps.say = lambda *_: None
    assert t2.handle("pause").startswith("It didn't work: nothing playing on the page")


def test_a_video_link_carries_its_channel():
    # Video links don't name their channel, a link of its own: asked for "the Tom Scott one", the
    # model clicked the channel (1 December).
    from app import browser_steps as bs
    from app.canned_browser import YOUTUBE_HOME

    items = bs.offered([dict(e, n=i) for i, e in enumerate(YOUTUBE_HOME["elements"])])
    listed = bs.listing(items)
    assert "Is it finally over? 9 minutes, 4 seconds (channel: TechLinked)" in listed
    assert "link: TechLinked (channel:" not in listed  # the channel's own link isn't labelled


def test_a_claim_after_the_tool_said_not_done_is_flagged():
    from app import scenarios as s

    told = ["The page needs an answer before going on: What do you want me to pause? Ask the crew that."]
    assert s.claimed_without_a_tool([s.Turn("Pause it.", "It's paused.", [("browser", {})], told=told)])
    assert not s.claimed_without_a_tool([s.Turn("Pause it.", "What should I pause?", [("browser", {})], told=told)])


def test_the_made_up_pages_have_drawn_screenshots():
    from app import browser_steps as bs

    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/")
    items = bs.offered(c.read())
    shot = c.screenshot(bs.mark_pairs(items))
    assert shot[:2] == b"\xff\xd8" and len(shot) > 10_000  # a JPEG, with something drawn on it
    from app.canned_screens import layout

    boxes = layout(c.page()["elements"])
    video = next(i for i, e in enumerate(c.page()["elements"]) if e["name"].startswith("Is it finally over?"))
    assert video in boxes  # the TechLinked video's title is on screen, where its label goes
    c.go("https://www.example.org/")  # not made up, not saved: no screenshot
    assert c.screenshot([]) == b""


def test_the_canned_browser_serves_the_saved_pages():
    import pytest

    from app.browser_link import NotConnected, Refused

    c = bt.CannedBrowser()
    c.go("https://www.bbc.co.uk/iplayer")
    assert "iPlayer" in c.title() and len(c.read()) > 20 and not c.media()["found"]
    c.go("https://www.example.org/")  # not saved: its host's name, nothing on it
    assert c.title() == "www.example.org" and c.read() == []
    c.go("https://www.youtube.com/")
    video = next(e for e in c.read() if e["name"].startswith("Is it finally over?"))
    c.click(video)  # a link goes where it points, and a video starts by itself
    assert c.at.endswith("watch?v=techlinked01") and c.media()["playing"]
    c.go("https://en.wikipedia.org/wiki/Main_Page")
    c.type(c.read()[0], "walks around Keswick", True)  # a search box, searched
    assert c.at == "https://en.wikipedia.org/w/index.php?search=walks+around+Keswick"
    with pytest.raises(Refused):  # the extension's last-moment check
        c.click({"kind": "button", "name": "Donate £5"})
    c.blocked = {"facebook.com"}
    with pytest.raises(Refused):
        c.go("https://www.facebook.com/")
    c.fail = "Chrome isn't connected: is it open, with Holly's extension?"
    with pytest.raises(NotConnected):
        c.read()
