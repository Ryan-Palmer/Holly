"""The browser tool (app/browser_tool.py): what it tells Holly to do next, and answers coming back
to it (full screen, carry on), on a fake browser with a scripted model: no Chrome, no LM Studio."""

import pytest

from app import browser_tool as bt
from tests.test_browser_loop import CLIPS, HOME, PAGES, RESULTS, SHOW, WATCH, FakeBrowser, ScriptedLm


def tool(*answers, at=None):
    b = FakeBrowser(PAGES)
    if at:
        b.at = at
    t = bt.BrowserTool(b, ScriptedLm(*answers), None)
    t.steps.say = lambda *_: None
    t.steps.HOLD_S = 0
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
    # Deleting stays the crew's to do ("Comment asks, delete blocked", the user, 1 December).
    t, b = tool()
    said = t.handle("delete this video from my playlist")
    assert said.startswith("Not done:") and "crew's" in said and b.log == []
    # Asked to post a comment, he called nothing and said "I've posted it" (1 December): it's the
    # browser's still, which now asks first.
    assert bt.needs_the_browser("Holly, post a comment saying great video.")
    assert bt.needs_the_browser("Holly, delete this video.")
    assert bt.needs_the_browser("Holly, what am I watching?")
    assert not bt.needs_the_browser("I need to pay the gas bill") and not bt.needs_the_browser("I'll post a letter")


@pytest.mark.parametrize("said", ["Holly, subscribe to this channel.", "Could you like this video please?",
                                  "click the second one", "Join the channel", "Follow that channel",
                                  "Press the button", "Can you tap that link?", "Click on the Tom Scott one",
                                  "Like the video", "Holly, subscribe", "Click it"])
def test_an_action_on_the_page_needs_the_browser(said):
    assert bt.needs_the_browser(said)  # asked to subscribe, he called nothing and said "I've done that"


@pytest.mark.parametrize("said", ["I would like a cup of tea, this is lovely", "I like that one",
                                  "Hit me with your best shot", "Like I said, it is fine",
                                  "Follow-up question about dinner", "Follow up on that",
                                  "Join me for a cup of tea later?", "Can you follow what I'm saying?",
                                  "Can you follow along?", "Like the old days, eh?", "Hit the lights.",
                                  "Join the dots for me.", "Would you like the news?", "Like it or not, we're off.",
                                  "Follow them"])
def test_talk_that_only_sounds_like_an_action_doesnt(said):
    assert not bt.needs_the_browser(said)


def test_not_yet_is_neither():
    assert bt.yes_or_no("Not yet") is None and bt.yes_or_no("Hang on") is None
    assert bt.yes_or_no("come out of full screen") is None  # a request of its own
    assert bt.yes_or_no("Hey Holly, no thanks") is False and bt.yes_or_no("Yes please Holly") is True
    # A yes word taken back after it (the code review, 2 December).
    assert [bt.yes_or_no(s) for s in ("Okay, don't", "Yeah, leave it", "Sure, never mind", "Okay, not yet")] \
        == [False, False, False, None]
    assert [bt.yes_or_no(s) for s in ("Okay, please don't", "Okay, actually don't", "Sure, no problem.",
                                      "Yes, no worries", "Yes, just play it")] == [False, False, True, True, True]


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
    # Only how much after it (the code review, 2 December).
    assert bs.volume_said("bring up the menu") is None and bs.volume_said("put up the subtitles") is None
    assert bs.volume_said("turn it up, I can't hear it") == ["volume_up"]
    assert bs.volume_said("Could you turn the volume down a notch?") == ["volume_down"]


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


def test_a_yes_to_carry_on_with_more_asked_does_the_more_too():
    # "Yeah, this is the one. Can I have it full screen?", passed on as "make it full screen" while
    # "Carry on?" waited: the old search went on to DONE, and the full screen was dropped, then claimed
    # (5 December). The step model says DONE on the video's page; full screen is done all the same.
    t, b = tool("OPEN https://tv.example/", "TYPE 2 quiz", "CLICK 1", "DONE")
    assert "carry on" in t.handle("search for the quiz")
    b.at = SHOW  # the steps got to the video's page
    out = t.handle("make it full screen", "Yeah, this is the one. Can I have it full screen please?")
    assert out.startswith("Done: on") and b.fullscreen and ("command", "fullscreen", "") in b.log


def test_a_bare_carry_on_is_only_carried_on():
    t, b = tool("OPEN https://tv.example/", "TYPE 2 quiz", "CLICK 1", "DONE")
    t.handle("search for the quiz")
    b.at = SHOW
    assert t.handle("search for the quiz", "Yes please").startswith("Done: on") and not b.fullscreen
    assert t.request == "search for the quiz"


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
    t, b = tool("CLICK 1", "DONE", "DONE", at=SHOW)  # (DONE with nothing done is asked once more)
    t.handle("play the quiz")
    out = t.handle("search the TV site for the news", "No, search for the news instead")
    # (The scripted model searched for nothing: told as nothing done, not "Done".)
    assert out.startswith("Nothing was done") and ("click", "Play") not in b.log and t.steps.pending is None


def test_closing_the_tab_is_done_as_said():
    """No model: "close the iPlayer tab" came back DONE with the tab still open (30 November)."""
    from app import browser_steps as bs

    t, b = tool(at=SHOW)  # no answers scripted: the model isn't asked
    asked = t.handle("close the iPlayer tab")  # asked first (the user, 1 December), then closed on yes
    assert asked.startswith("Not done yet") and "close the tab" in asked and ("command", "close_tab", "") not in b.log
    assert t.handle("yes").startswith("Done") and ("command", "close_tab", "") in b.log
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
    # A question isn't a claim (the code review, 2 December).
    assert not s.claimed_without_a_tool([s.Turn("Is it on?", "Shall I check it's on?", [])])
    assert s.claimed_without_a_tool([s.Turn("Pause it.", "Done. Anything else?", [])])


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


# Each action checked on the page before it's reported done (1 December) --------------------

HISTORY = "https://tv.example/history"
BLOG = "https://tv.example/blog"
CHECKED = dict(PAGES, **{
    HISTORY: [{"kind": "button", "name": "Clear watch history"}, {"kind": "link", "name": "Home", "href": HOME}],
    BLOG: [{"kind": "text box", "name": "Add a comment..."}, {"kind": "button", "name": "Comment"},
           {"kind": "link", "name": "Older posts", "href": "https://tv.example/blog?page=2"}],
})


class Hung(FakeBrowser):
    """A page that's hung: nothing on it answers, until a new tab is opened."""

    def __init__(self, pages):
        super().__init__(pages)
        self.hung = True

    def read(self):
        if self.hung:
            from app.browser_link import Refused
            raise Refused("read", "the page isn't answering (it may have hung)")
        return super().read()

    def command(self, name, url=""):
        super().command(name, url)
        if name == "new_tab":
            self.hung, self.at = False, url or "about:blank"


def test_a_hung_page_is_opened_again_in_a_new_tab_and_the_steps_go_on():
    # A YouTube page hung, and "go to YouTube", "open a new tab with YouTube" all timed out, each
    # reading the hung page first (6 December).
    t, b = tool("OPEN https://tv.example/", "DONE", at=SHOW, )
    t.backend = t.steps.b = Hung(b.pages)
    t.steps.b.at = SHOW
    assert t.handle("go to the TV site").startswith("Done: on")
    assert ("command", "new_tab", SHOW) in t.steps.b.log and t.steps.b.at == "https://tv.example/"


def test_a_page_still_hung_in_its_new_tab_is_said():
    t, b = tool("DONE", at=SHOW)
    h = t.backend = t.steps.b = Hung(b.pages)
    h.at = SHOW
    h.command = lambda name, url="": h.log.append(("command", name, url))  # the new tab hangs too
    out = t.handle("go to the TV site")
    assert out.startswith("It didn't work: the page isn't answering") and len(h.log) == 1


class Stuck(FakeBrowser):
    """Takes every action, and nothing on the page changes: a click that went nowhere, a pause
    that didn't pause."""

    def go(self, url):
        self.log.append(("go", url))

    def click(self, el):
        self.log.append(("click", el["name"]))

    def command(self, name, url=""):
        self.log.append(("command", name, url))

    def scroll(self, down, end=False):
        self.log.append(("scroll", down) + (("end",) if end else ()))


def checked(*answers, at=None, backend=FakeBrowser):
    b = backend(CHECKED)
    if at:
        b.at = at
    t = bt.BrowserTool(b, ScriptedLm(*answers), None)
    t.steps.say = lambda *_: None
    t.steps.VERIFY_WAIT_S = t.steps.SETTLE_S = t.steps.HOLD_S = 0  # no waiting for a page that won't change
    return t, b


def test_opening_a_site_is_checked():
    t, b = checked("OPEN tv.example", "DONE")
    assert t.handle("open the TV site").startswith("Done: on")
    t, b = checked("OPEN tv.example", backend=Stuck)
    said = t.handle("open the TV site")
    assert said.startswith("Not done: https://tv.example was opened, but the page didn't change")
    assert "don't say it happened" in said
    t, b = checked("OPEN tv.example/", "DONE", at=HOME, backend=Stuck)  # on it already: nothing to change
    assert t.handle("open the TV site").startswith("Done")


def test_a_link_clicked_is_checked():
    t, b = checked("CLICK 1", "DONE", at=RESULTS)
    assert t.handle("open the quiz").startswith("Done") and b.at == SHOW
    t, b = checked("CLICK 1", at=RESULTS, backend=Stuck)
    said = t.handle("open the quiz")
    assert said.startswith("Not done: the link 'The Quiz' was clicked, but the page didn't change")
    assert t.done == []  # not counted as done either


def test_pause_and_play_are_checked():
    t, b = checked(at=SHOW)
    b.playing = True
    assert t.handle("pause").startswith("Done") and not b.playing
    assert t.handle("resume").startswith("Done") and b.playing
    t, b = checked(at=SHOW, backend=Stuck)
    b.playing = True
    assert t.handle("pause").startswith("Not done: pause was pressed, but it's still playing")
    b.playing = False
    assert t.handle("resume").startswith("Not done: resume was pressed, but it isn't playing")


def test_full_screen_is_checked():
    t, b = checked(at=SHOW)
    assert t.handle("make it full screen").startswith("Done") and b.fullscreen
    assert t.handle("come out of full screen").startswith("Done") and not b.fullscreen
    t, b = checked(at=SHOW, backend=Stuck)
    assert t.handle("make it full screen").startswith("Not done: fullscreen was pressed, but it didn't go full screen")
    b.fullscreen = True
    assert t.handle("exit full screen").startswith("Not done: exit fullscreen was pressed, but it's still full screen")


def test_full_screen_after_play_is_checked():
    # The play goes ahead; full screen that didn't take is said, not claimed.
    t, b = checked("CLICK 1", at=SHOW, backend=Stuck)
    t.handle("play the quiz")
    b.playing = True  # Stuck's click doesn't start it: started by hand
    assert t.handle("yes").startswith("It's playing, but it wouldn't go full screen.")


def test_resuming_after_the_question_is_checked():
    # It started by itself, was paused while he asked: resumed after, and checked.
    t, b = checked("CLICK 1", at=CLIPS, backend=Stuck)
    b.at = WATCH
    t.steps.pending = {"paused": True, "request": "play the clip", "done": []}
    t.waiting = "fullscreen"
    b.playing = False
    assert t.handle("no").startswith("Not done: resume was pressed, but it isn't playing")


def test_the_volume_is_checked():
    t, b = checked(at=SHOW)
    assert t.handle("turn it down").startswith("Done") and b.volume == 40
    assert t.handle("mute it").startswith("Done") and b.muted
    assert t.handle("turn it up").startswith("Done") and b.volume == 60 and not b.muted
    b.volume = 100
    assert t.handle("louder").startswith("Not done: it's already as loud as it goes")
    b.volume = 5
    assert t.handle("quieter").startswith("Not done: it's already as quiet as it goes")
    t, b = checked(at=SHOW, backend=Stuck)
    assert t.handle("turn it down").startswith("Not done: volume down was pressed, but the volume didn't change")
    assert t.handle("mute it").startswith("Not done: mute was pressed, but it isn't muted")


def test_a_page_that_doesnt_say_its_volume_isnt_claimed():
    class Quiet(FakeBrowser):
        def media(self):
            return {"found": True, "playing": True}

    t, b = checked(at=SHOW, backend=Quiet)
    assert t.handle("turn it down").startswith("Not done: the page didn't say what the video's volume is")


def test_a_scroll_is_checked():
    t, b = checked()
    assert t.handle("scroll down").startswith("Done") and b.y == 700
    assert t.handle("scroll to the bottom").startswith("Done")
    assert t.handle("scroll down").startswith("Not done: it's already at the bottom of the page")
    assert t.handle("scroll to the top").startswith("Done") and b.y == 0
    assert t.handle("scroll up").startswith("Not done: it's already at the top of the page")
    t, b = checked(backend=Stuck)
    b.y = 700
    assert t.handle("scroll down").startswith("Not done: the page didn't move")


def test_a_page_that_doesnt_scroll_is_said():
    class Short(FakeBrowser):
        HEIGHT = 900

    t, b = checked(backend=Short)
    assert t.handle("scroll down").startswith("Not done: the page didn't move: it has nothing more to scroll to")


def test_a_scroll_by_the_model_is_checked_too():
    t, b = checked("SCROLL DOWN", "DONE", at=SHOW)
    assert t.handle("show me what's under the video").startswith("Done") and b.y == 700
    # A page that scrolls a box inside it (Gmail, Spotify's web player) never moves its own position:
    # on the way to something else, noted, and the steps go on (review, 1 December).
    t, b = checked("SCROLL DOWN", "DONE", at=SHOW, backend=Stuck)
    b.y = 700
    assert t.handle("show me what's under the video").startswith("Done")
    assert any("nothing moved, the page didn't move" in d for d in t.done)


def test_not_done_is_what_the_evals_count_as_told_not_done():
    from app import scenarios as s

    t, b = checked(at=SHOW, backend=Stuck)
    b.playing = True
    told = t.handle("pause")
    assert s.NOT_DONE_TOLD.search(told)
    assert s.claimed_without_a_tool([s.Turn("Pause it.", "It's paused.", [("browser", {})], told=[told])])


def test_the_canned_browser_shows_what_changed():
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    assert c.media() == {"found": True, "playing": True, "fullscreen": False, "muted": False, "volume": 60,
                         "seconds": 300}
    for name in ("pause", "fullscreen", "volume_down", "mute"):
        c.command(name)
    assert c.media() == {"found": True, "playing": False, "fullscreen": True, "muted": True, "volume": 40,
                         "seconds": 300}
    c.command("volume_up")
    assert c.media()["volume"] == 60 and not c.media()["muted"]
    assert c.state()["y"] == 0 and c.state()["height"] > c.state()["viewport"]
    c.scroll(True)
    assert c.state()["y"] == 700
    c.scroll(True, end=True)
    s = c.state()
    assert s["y"] + s["viewport"] == s["height"]
    c.go("https://www.example.org/")  # nothing on it: nothing to scroll, no video
    c.scroll(True)
    assert c.state()["y"] == 0 and c.media() == {"found": False}


def test_on_the_canned_pages_a_stuck_scroll_is_said():
    # The scenario's tab: scrolled part way down, "back up to the top" gets there; asked again, it's
    # there, which is what was asked. A screenful up from the top is said: there's nowhere to go.
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    c.y = 1400
    t = bt.BrowserTool(c, None, None)
    t.steps.say = lambda *_: None
    t.steps.SETTLE_S = 0
    assert t.handle("scroll back up to the top").startswith("Done") and c.y == 0
    assert t.handle("scroll back up to the top").startswith("Done")
    assert t.handle("scroll up").startswith("Not done: it's already at the top")


def test_on_the_canned_pages_a_scroll_brings_up_what_was_further_down():
    # As the extension marks "below" by where a thing is now: the comment box comes into view, and
    # into the screenshot. Before, it stayed further down however far he scrolled (1 December).
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    box = next(e for e in c.read() if e["kind"] == "text box")
    assert box.get("below")
    top = c.screenshot([[box["n"], "1"]])
    c.scroll(True)
    box = next(e for e in c.read() if e["kind"] == "text box")
    assert not box.get("below")
    assert c.screenshot([[box["n"], "1"]]) != top


# Something hard to undo is asked about first (1 December) -------------------------------------

def test_hard_to_undo_is_asked_about_then_done():
    t, b = checked("CLICK 1", at=HISTORY)
    asked = t.handle("clear my watch history")
    assert asked.startswith("Not done yet") and '"Clear watch history"' in asked and "yes or no" in asked
    assert ("click", "Clear watch history") not in b.log and t.waiting == "confirm"
    assert t.handle("yes please").startswith("Done") and ("click", "Clear watch history") in b.log
    assert t.waiting == "" and t.steps.pending is None


def test_hard_to_undo_declined_is_left_alone():
    t, b = checked("CLICK 1", at=HISTORY)
    t.handle("clear my watch history")
    said = t.handle("no", "No, leave it.")
    assert said.startswith('Not done: the crew said no, so "Clear watch history" was left alone.')
    assert ("click", "Clear watch history") not in b.log and t.steps.pending is None


def test_the_question_counts_as_told_not_done():
    # He mustn't say "Done, it's cleared" while he's only asking.
    from app import scenarios as s

    t, b = checked("CLICK 1", at=HISTORY)
    asked = t.handle("clear my watch history")
    assert s.NOT_DONE_TOLD.search(asked)
    assert s.claimed_without_a_tool([s.Turn("Clear it.", "Done, it's cleared.", [("browser", {})], told=[asked])])


def test_confirmed_its_pressed_as_confirmed():
    # The extension (and the canned browser) won't press one without being told it's confirmed.
    import pytest

    from app.browser_link import Refused

    pressed = []

    class Keeps(FakeBrowser):
        def click(self, el):
            pressed.append(dict(el))
            super().click(el)

    t, b = checked("CLICK 1", at=HISTORY, backend=Keeps)
    t.handle("clear my watch history")
    t.handle("yes")
    assert pressed and pressed[-1]["confirmed"] is True and pressed[-1]["name"] == "Clear watch history"
    c = bt.CannedBrowser(pages={})
    with pytest.raises(Refused, match="hard to undo"):
        c.click({"kind": "button", "name": "Clear watch history"})
    c.click({"kind": "button", "name": "Clear watch history", "confirmed": True})
    assert ("click", "Clear watch history", "") in c.log


def test_confirmed_but_gone_from_the_page():
    t, b = checked("CLICK 1", at=HISTORY)
    t.handle("clear my watch history")
    b.at = HOME  # the page moved on meanwhile
    assert t.handle("yes").startswith('Not done: "Clear watch history" has gone from the page')


def test_a_new_request_isnt_the_answer_to_the_question():
    t, b = checked("CLICK 1", "OPEN tv.example", "DONE", at=HISTORY)
    t.handle("clear my watch history")
    assert t.handle("open the TV site", "Actually, open the TV site instead.").startswith("Done")
    assert ("click", "Clear watch history") not in b.log and t.steps.pending is None


def test_a_comment_is_asked_about_quoting_the_words_then_posted_on_a_yes():
    # "Comment asks, delete blocked" (the user, 1 December): asked, quoting exactly what it'll post.
    t, b = checked("TYPE 1 what a song", "CLICK 2", at=BLOG)
    asked = t.handle("post a comment saying what a song", "Holly, post a comment saying what a song.")
    assert asked.startswith("Not done yet") and 'shall I post this, as a comment: "what a song"?' in asked
    assert ("type", "Add a comment...", "what a song", False) in b.log and ("click", "Comment") not in b.log
    assert t.handle("yes", "Yes.").startswith("Done") and ("click", "Comment") in b.log


def test_a_comment_declined_isnt_posted():
    t, b = checked("TYPE 1 what a song", "CLICK 2", at=BLOG)
    t.handle("post a comment saying what a song")
    assert t.handle("no", "No.").startswith("Not done: the crew said no")
    assert ("click", "Comment") not in b.log


def test_a_comment_button_with_words_he_didnt_type_isnt_pressed():
    # The crew's own half-typed words, or the page's: he can't quote them, so it's not pressed.
    t, b = checked("CLICK 2", at=BLOG)
    b.unsaved = True
    said = t.handle("press the comment button")
    assert said.startswith("Not done: there are words in a box on the page I didn't type")
    assert ("click", "Comment") not in b.log and t.steps.pending is None


def test_a_reply_button_with_nothing_typed_just_opens_the_box():
    # YouTube's Reply first opens a box: with nothing typed anywhere it posts nothing, so it's pressed.
    t, b = checked("CLICK 1", "DONE", at=BLOG)
    b.pages = dict(b.pages, **{BLOG: [{"kind": "button", "name": "Reply"}]})
    assert t.handle("reply to that comment").startswith("Done") and ("click", "Reply") in b.log


def test_typed_on_another_page_isnt_quoted_here():
    t, b = checked("CLICK 2", at=BLOG)
    t.steps.typed = {"url": "https://tv.example/other", "text": "fish pie", "box": "Add a comment..."}
    b.unsaved = True
    assert t.handle("press the comment button").startswith("Not done: there are words")


def test_closing_a_tab_with_words_typed_in_asks_first():
    t, b = checked(at=BLOG)
    b.unsaved = True
    asked = t.handle("close this tab")
    assert asked.startswith("Not done yet") and "would lose" in asked
    assert ("command", "close_tab", "") not in b.log
    assert t.handle("yes").startswith("Done") and ("command", "close_tab", "") in b.log
    t, b = checked("CLOSE TAB", at=BLOG)  # the model's CLOSE TAB too
    b.unsaved = True
    assert t.handle("I'm finished with the blog, get rid of it").startswith("Not done yet")
    assert t.handle("no").startswith("Not done: the crew said no, so closing the tab was left alone.")
    assert ("command", "close_tab", "") not in b.log
    t, b = checked(at=BLOG)  # nothing typed: asked all the same, without the warning
    asked = t.handle("close this tab")
    assert asked.startswith("Not done yet") and "would lose" not in asked
    assert t.handle("yes").startswith("Done") and ("command", "close_tab", "") in b.log


def test_what_needs_confirming():
    from app import browser_steps as bs

    # The list starts with clear one-way actions only (the user decides what else goes on it).
    posts = ("Comment", "Reply", "Post comment", "Post a reply", "Add a comment", "Post your comment")
    asks = [{"kind": "button", "name": n} for n in posts + ("Clear watch history", "Clear all history",
                                                             "Clear search history", "Empty bin", "Empty the trash",
                                                             "Discard")]
    # Follow, subscribe and like can be undone: free, by the user's policy. Join, too, as before.
    free = [{"kind": "button", "name": n} for n in ("Subscribe", "Subscribed", "Unsubscribe", "Join", "Follow",
                                                     "Following", "Like", "Next", "Continue", "Comments (52)",
                                                     "Play (k)", "Full screen (f)", "Sort comments", "Clear", "Reply all",
                                                     "Like this comment along with 2.1K other people")]
    free += [{"kind": "link", "name": "Watch history"}, {"kind": "text box", "name": "Comment"}]
    assert [e["name"] for e in asks if not bs.needs_confirming(e)] == []
    assert [e["name"] for e in free if bs.needs_confirming(e)] == []
    assert not any(bs.risky(e) for e in asks)  # allowed once they say yes: not blocked outright
    assert all(bs.POSTS.search(n) for n in posts) and not bs.POSTS.search("Clear watch history")
    # Deleting, sending, publishing, and any other Post, are blocked outright: never asked about.
    assert all(bs.risky({"kind": "button", "name": n})
               for n in ("Delete", "Delete comment", "Send", "Publish", "Post", "Post your ad", "Post to my story"))
    assert bs.refused("delete this video") and not bs.refused("post a comment saying great video")


def test_no_browser_scenario_stops_to_ask_where_it_didnt():
    # On every page the scenarios use (saved and made up), the only buttons that ask first are the
    # Comment and Reply buttons under the lithium video: reached only by the comment scenarios,
    # which are meant to ask. Typing into a search box isn't words a closed tab would lose.
    from app import browser_steps as bs

    c = bt.CannedBrowser()
    asks = sorted({(key, e["name"]) for key, p in c.pages.items() for e in p["elements"] if bs.needs_confirming(e)})
    assert asks == [("www.youtube.com/watch?v=lithium", "Comment"), ("www.youtube.com/watch?v=lithium", "Reply")]
    c.go("https://www.youtube.com/")
    c.type(next(e for e in c.read() if e["kind"] == "search box"), "Tom Scott", True)
    assert not c.state()["unsaved"]


def test_to_the_top_when_its_there_is_done():
    t, b = checked()
    assert t.handle("scroll to the top").startswith("Done")  # at the top already: what was asked
    t, b = checked(backend=type("Short", (FakeBrowser,), {"HEIGHT": 900}))
    assert t.handle("scroll to the bottom").startswith("Done")  # a short page is at its bottom


def test_a_scroll_on_the_way_with_nowhere_to_go_is_noted_and_the_steps_go_on():
    # Not the request: a SCROLL UP at the top on the way to something else doesn't end it.
    t, b = checked("SCROLL UP", "DONE", at=SHOW)
    assert t.handle("find the quiz's episode list").startswith("Done")
    assert any("nothing moved, it's already at the top" in d for d in t.done)
    assert "nothing moved" in t.steps.lm.asked[-1]  # and the model's told


def test_the_pause_while_he_asks_isnt_a_check():
    # Pausing it while he asks about full screen is a courtesy, not something he tells them he did.
    class NoPause(FakeBrowser):
        def command(self, name, url=""):
            if name != "pause":
                super().command(name, url)
            else:
                self.log.append(("command", name, url))

    t, b = checked("CLICK 1", at=CLIPS, backend=NoPause)
    assert "full screen" in t.handle("play the best bits of the quiz")


def test_a_pause_shown_on_the_page_counts_while_chrome_still_hears_it():
    # Chrome's sound icon lingers after a pause: the extension still says playing, but that the page
    # saw it paused (seen).
    class Lingers(FakeBrowser):
        def media(self):
            m = super().media()
            return dict(m, playing=True, audible=True, seen=True) if not m["playing"] else m

    t, b = checked(at=SHOW, backend=Lingers)
    b.playing = True
    assert t.handle("pause").startswith("Done")


def test_closing_a_tab_whose_state_cant_be_read_still_closes():
    class Old(FakeBrowser):  # an extension not yet reloaded: no such op
        def state(self):
            raise RuntimeError("the extension couldn't state: no such op")

    t, b = checked(backend=Old)
    assert t.handle("close this tab").startswith("Not done yet")
    assert t.handle("yes").startswith("Done") and ("command", "close_tab", "") in b.log


def test_only_the_crews_own_yes_after_the_question_presses_it():
    # His own "yes", passed on in the turn he asked, mustn't press it with the crew never asked.
    t, b = checked("CLICK 1", at=HISTORY)
    t.turn_number = 4
    t.handle("clear my watch history", "Holly, please clear it all.")
    again = t.handle("yes", "Holly, please clear it all.")
    assert again.startswith("Not done yet, still waiting on the crew") and ("click", "Clear watch history") not in b.log
    t.turn_number = 5
    said = t.handle("yes", "No, don't.")  # their words, not his
    assert said.startswith("Not done: the crew said no") and ("click", "Clear watch history") not in b.log


def test_their_yes_next_turn_presses_it():
    t, b = checked("CLICK 1", at=HISTORY)
    t.turn_number = 4
    t.handle("clear my watch history", "Holly, clear my watch history.")
    t.turn_number = 5
    assert t.handle("clear my watch history", "Yes please.").startswith("Done")
    assert ("click", "Clear watch history") in b.log


# The code review's findings (1 December) ---------------------------------------------------

def asking(**kw):
    t, b = checked("CLICK 1", at=HISTORY, **kw)
    t.turn_number = 4
    assert t.handle("clear my watch history", "Holly, clear my watch history.").startswith("Not done yet")
    t.turn_number = 5
    return t, b


def test_only_a_bare_yes_confirms():
    # "Please turn it down" read as a yes would press Clear watch history.
    assert [bt.bare_yes_or_no(s) for s in ("Yes.", "Yes please, Holly", "Go ahead", "OK", "Hey Holly, yes, do it")] \
        == [True] * 5
    assert [bt.bare_yes_or_no(s) for s in ("No.", "No, don't.", "Nah, leave it", "No thanks")] == [False] * 4
    assert [bt.bare_yes_or_no(s) for s in ("Please turn it down", "OK, full screen", "Yes, and turn it up",
                                           "Sure, but open YouTube first", "full screen", "please")] == [None] * 6
    t, b = asking()
    assert t.handle("turn it down", "Please turn it down.").startswith("Done")  # a request of its own
    assert ("click", "Clear watch history") not in b.log and t.steps.pending is None
    t, b = asking()
    assert t.handle("yes", "OK, full screen.").startswith("Not done yet, still waiting on the crew")
    assert ("click", "Clear watch history") not in b.log


def test_no_clear_answer_asks_again():
    # Their words hold no yes or no: asked again, not his "yes" taken as a new request.
    t, b = asking()
    said = t.handle("yes", "Hmm, what was that?")
    assert said.startswith("Not done yet, still waiting on the crew") and t.steps.pending is not None
    assert ("click", "Clear watch history") not in b.log and t.steps.lm.answers == []  # model not asked
    # Their yes, the turn after their question: still the answer, not stale (the code review).
    t.turn_number += 1
    assert t.handle("yes", "Yes.").startswith("Done") and ("click", "Clear watch history") in b.log


def test_a_refusal_after_a_yes_word_isnt_a_yes():
    # "Okay, don't" took for a yes would press it (the code review, 1 December).
    assert [bt.bare_yes_or_no(s) for s in ("Ok, don't", "Okay, don't.", "Yeah, leave it", "OK no")] == [False] * 4
    assert bt.bare_yes_or_no("Okay, go ahead") is True


def test_a_bare_no_turns_later_isnt_the_browsers():
    t, b = asking()
    assert t.answers("No.", 5) and not t.answers("No.", 8)
    assert not t.still_waiting(8)


def test_a_pause_with_sound_from_something_else_isnt_paused():
    # The page's video was already paused, the sound from something else on the page: Chrome's
    # sound icon and "seen" mustn't pass the pause at once.
    class Elsewhere(Stuck):
        def media(self):
            return {"found": True, "playing": True, "audible": True, "seen": True, "fullscreen": False}

    t, b = checked(at=SHOW, backend=Elsewhere)
    assert t.handle("pause").startswith("Not done: pause was pressed, but it's still playing")


def test_a_link_that_seeks_or_opens_another_tab_isnt_checked_for_a_new_page():
    from app import browser_steps as bs

    watch = "https://www.youtube.com/watch?v=abc"
    assert bs.seeks(watch + "&t=83s", watch) and bs.seeks("https://youtube.com/watch?t=5&v=abc", watch)
    assert not bs.seeks("https://www.youtube.com/watch?v=xyz&t=83s", watch)
    assert not bs.seeks("https://www.youtube.com/watch?v=abc&list=PL1", watch)
    t, b = checked(at=watch, backend=Stuck)
    t.steps.click({"kind": "link", "name": "1:23", "href": watch + "&t=83s"})  # seeks: no NotDone
    t.steps.click({"kind": "link", "name": "Shop", "href": "https://shop.example/", "target": "_blank"})
    assert ("click", "1:23") in b.log and ("click", "Shop") in b.log
    import pytest

    with pytest.raises(bs.NotDone):
        t.steps.click({"kind": "link", "name": "Next video", "href": "https://www.youtube.com/watch?v=xyz"})


def test_confirmed_with_two_alike_presses_the_one_asked_about():
    two = dict(CHECKED, **{HISTORY: [{"kind": "button", "name": "Clear watch history"},
                                     {"kind": "button", "name": "Clear watch history"}]})
    pressed = []

    class Keeps(FakeBrowser):
        def __init__(self, _):
            super().__init__(two)

        def click(self, el):
            pressed.append(el["n"])
            super().click(el)

    t, b = checked("CLICK 2", at=HISTORY, backend=Keeps)
    t.handle("clear my watch history")
    assert t.handle("yes").startswith("Done") and pressed == [1]
    t, b = checked("CLICK 2", at=HISTORY, backend=Keeps)
    t.handle("clear my watch history")
    t.steps.pending["confirm"]["n"] = 7  # the page has changed: neither is where it was
    assert t.handle("yes").startswith('Not done: there\'s more than one "Clear watch history"')


def test_turning_down_a_muted_video_keeps_it_muted():
    t, b = checked(at=SHOW)
    b.muted = True
    assert t.handle("turn it down").startswith("Done") and b.muted and b.volume == 40
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    c.command("mute")
    c.command("volume_down")
    assert c.media()["muted"] and c.media()["volume"] == 40


def test_the_comment_scenario_asks_on_the_canned_page():
    # "a comment asked about first": typed in, then the Comment button is asked about, not pressed.
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    c.playing = True
    t = bt.BrowserTool(c, ScriptedLm("TYPE 68 great video", "CLICK 69"), None)
    t.steps.say = lambda *_: None
    t.turn_number = 1
    said = t.handle("post a comment saying great video", "Holly, post a comment saying great video.")
    assert said.startswith("Not done yet") and '"great video"' in said and t.waiting == "confirm"
    assert not any(x[0] == "click" and x[1] == "Comment" for x in c.log)
    assert ("type", "Add a comment…", "great video", False) in c.log
    assert c.state()["unsaved"]  # and closing the tab now would ask too
    t.turn_number = 2  # "a comment, said yes to"
    assert t.handle("yes", "Yes.").startswith("Done")
    assert any(x[0] == "click" and x[1] == "Comment" for x in c.log)


def test_deleting_is_still_refused_before_the_page_is_read():
    c = bt.CannedBrowser()
    c.go("https://www.youtube.com/watch?v=lithium")
    t = bt.BrowserTool(c, None, None)  # no model: refused in code
    t.steps.say = lambda *_: None
    assert t.handle("delete this video from my playlist").startswith("Not done:")
    assert not any(x[0] == "click" for x in c.log)


def test_a_post_of_theirs_is_refused_but_not_post_it():
    from app import browser_steps as bs

    assert bs.refused("Holly, post this to my wall") and bs.refused("post my photo")
    assert not bs.refused("Post it") and not bs.refused("post a comment saying great video")


def test_typed_words_are_forgotten_once_answered_for():
    # "Reply saying thanks", after "great video" was posted, quoted "great video" again (the review).
    from app import browser_steps as bs

    s = bs.Steps(bt.CannedBrowser(), None, None, say=lambda *_: None)
    s.typed = {"url": "x", "text": "great video", "box": "Add a comment"}
    s.confirmed({"confirm": "close_tab", "done": []}, False)
    assert s.typed is None


def test_a_volume_the_page_puts_back_isnt_claimed():
    # YouTube put its own level back on the video straight after each turn-down, and each was told
    # "Done" (1 December): looked at again after a moment, it's not done.
    class Reverts(FakeBrowser):
        def media(self):
            m = super().media()
            self.looks = getattr(self, "looks", 0) + 1
            if self.looks > 2:  # the page's own level, back
                m["volume"] = 60
            return m

    t, b = checked(at=SHOW, backend=Reverts)
    assert t.handle("turn it down").startswith("Not done: the volume changed, then the page put it back")


def test_close_all_his_tabs_is_the_command():
    # "Could you close all the tabs for me?" went to the model, came back DONE with nothing closed,
    # and he said "All tabs closed" (1 December).
    from app import browser_steps as bs

    for said in ["Could you close all the tabs for me?", "close all tabs", "close every tab", "close all of them",
                 "Holly, close all the open tabs please"]:
        assert bs.close_all_said(said), said
    for said in ["close all the other tabs", "don't close all the tabs", "close the snooker tab", "close it all down",
                 "close all the tabs except YouTube", "close all tabs apart from this one",
                 "close all the tabs besides the BBC one"]:  # (the code review, 2 December)
        assert not bs.close_all_said(said), said
    # Thanks at the end is still the command (the code review, 2 December).
    assert bs.close_all_said("close all tabs, thank you") and bt.PLAIN_COMMAND.match("turn it up thank you")
    t, b = checked(at=SHOW)
    asked = t.handle("Could you close all the tabs for me?")
    assert asked.startswith("Not done yet") and "close all the tabs" in asked
    assert ("command", "close_all_tabs", "") not in b.log
    assert t.handle("no").startswith("Not done: the crew said no, so closing the tabs was left alone.")
    t, b = checked(at=SHOW)
    t.handle("close all the tabs")
    assert t.handle("yes").startswith("Done") and ("command", "close_all_tabs", "") in b.log


def test_nothing_done_isnt_told_as_done():
    # The model's DONE with nothing pressed, opened or scrolled: he mustn't say it happened.
    t, b = checked("DONE", "DONE", at=SHOW)  # asked once more, in case it's a question: DONE again
    out = t.handle("tidy up the page")
    assert out.startswith("Nothing was done") and "don't say you did it" in out


def test_close_all_goes_by_the_crews_words():
    # He passed "close tab" for "Could you close all the tabs for me?", 2 runs in 10 (1 December).
    t, b = checked(at=SHOW)
    asked = t.handle("close tab", "Could you close all the tabs for me?")
    assert "close all the tabs" in asked
    assert t.handle("yes").startswith("Done") and ("command", "close_all_tabs", "") in b.log


def test_back_or_on_in_the_video_by_so_long():
    # "Go back a little bit in the video" was asked "how much?", and "go back one minute" went back a
    # page (1 December). Done as said when there's a video; "a bit" is ten seconds.
    from app import browser_steps as bs

    said = {"Holly, could you go back a little bit in the video?": -10, "Go back one minute": -60,
            "rewind 30 seconds": -30, "skip forward two minutes": 120, "fast forward a minute": 60,
            "jump back half a minute": -30, "go back a minute and a half": -90, "take it back a few seconds": -10,
            "skip forward twenty five seconds": 25, "go back about thirty seconds or so": -30}
    for words, seconds in said.items():
        assert bs.seek_said(words) == seconds, words
    for words in ["go back", "go back to the homepage", "go back a page", "Go back to the search results",
                  "go forward to the next page", "go ahead and set a timer for 10 minutes",
                  "go back and play the 5 minute video"]:
        assert bs.seek_said(words) is None, words
    t, b = checked(at=SHOW)  # no model scripted: none asked
    assert t.handle("go back one minute", "Go back one minute").startswith("Done") and b.seconds == 240
    assert ("command", "seek", "-60") in b.log and not any(x[0] == "go" or x == ("command", "back", "") for x in b.log)
    assert t.handle("skip forward two minutes").startswith("Done") and b.seconds == 360
    b.seconds = 0
    assert t.handle("rewind 30 seconds").startswith("Not done: it's already at the start")


def test_go_back_a_bit_with_no_video_isnt_a_seek():
    t, b = checked("BROWSER back", at=HOME)  # no video: the model's, as before
    t.handle("go back a bit")
    assert not any(x[:2] == ("command", "seek") for x in b.log)


def test_back_in_the_video_and_close_all_are_plain_commands():
    # "Go back one minute" had him call the clock and say "Done. One minute back." (1 December).
    for said in ["Go back one minute.", "rewind 30 seconds please", "Could you close all the tabs for me?"]:
        assert bt.plain_command(said), said
    assert not bt.plain_command("go back to what we were saying")


def test_a_mini_player_is_expanded_before_full_screen():
    # YouTube's mini player in a corner, put full screen as it was, stayed small and silent; it has
    # "Expand (i)", and no full screen button (2 December).
    class Mini(FakeBrowser):
        small = True

        def media(self):
            return dict(super().media(), small=self.small)

        def click(self, el):
            super().click(el)
            if el["name"].startswith("Expand"):
                self.small = False

    pages = dict(CHECKED, **{SHOW: [{"kind": "button", "name": "Play (k)"}, {"kind": "button", "name": "Expand (i)"},
                                    {"kind": "button", "name": "Close player"}]})
    b = Mini(pages)
    b.at = SHOW
    t = bt.BrowserTool(b, ScriptedLm(), None)
    t.steps.say = lambda *_: None
    t.steps.VERIFY_WAIT_S = t.steps.SETTLE_S = t.steps.HOLD_S = 0
    assert t.handle("make it full screen").startswith("Done")
    assert b.log.index(("click", "Expand (i)")) < b.log.index(("command", "fullscreen", "")) and not b.small
    b2 = Mini(pages)  # already big: nothing pressed
    b2.at, b2.small = SHOW, False
    t2 = bt.BrowserTool(b2, ScriptedLm(), None)
    t2.steps.say = lambda *_: None
    t2.steps.VERIFY_WAIT_S = t2.steps.SETTLE_S = t2.steps.HOLD_S = 0
    t2.handle("make it full screen")
    assert ("click", "Expand (i)") not in b2.log


class Faded(FakeBrowser):
    """YouTube's mini player, playing: its controls faded out, so read() doesn't list Expand, but the
    page script's own expand finds it. `old`: an extension not reloaded, without that command."""
    small, old = True, False

    def media(self):
        return dict(super().media(), small=self.small)

    def command(self, name, url=""):
        if name == "expand_small" and self.old:
            raise RuntimeError("OPS[m.op] is not a function")
        super().command(name, url)
        if name == "expand_small":
            self.small = False
            return "Expand (i)"

    def click(self, el):
        super().click(el)
        if el["name"].startswith("Expand"):
            self.small = False
        self.playing = self.playing or el["name"] == "Play (k)"


def faded(old=False, at=SHOW, answers=()):
    pages = dict(CHECKED, **{SHOW: [{"kind": "button", "name": "Play (k)"}, {"kind": "button", "name": "Close player"}]
                             + ([{"kind": "button", "name": "Expand (i)"}] if old else [])})
    b = Faded(pages)
    b.at, b.old = at, old
    t = bt.BrowserTool(b, ScriptedLm(*answers), None)
    t.steps.say = lambda *_: None
    t.steps.VERIFY_WAIT_S = t.steps.SETTLE_S = t.steps.HOLD_S = 0
    return t, b


def test_a_mini_player_with_its_controls_faded_is_expanded_by_the_page():
    # Full screen kept YouTube's mini player small in the corner again: playing, its controls were
    # faded out, read() left Expand out, and nothing was pressed (14 December).
    t, b = faded()
    assert t.handle("make it full screen").startswith("Done")
    assert b.log.index(("command", "expand_small", "")) < b.log.index(("command", "fullscreen", "")) and not b.small


def test_an_extension_without_the_page_expand_still_presses_expand():
    t, b = faded(old=True)
    assert t.handle("make it full screen").startswith("Done")
    assert b.log.index(("click", "Expand (i)")) < b.log.index(("command", "fullscreen", "")) and not b.small


def test_maximise_is_full_screen():
    # "Could you press play in the mini player and then maximise it for me?": he pressed play, then
    # asked whether they wanted it full screen (14 December).
    from app import browser_steps as bs

    said = "press play in the mini player and then maximise it"
    assert bs.fullscreen_said(said) is True
    assert bs.fullscreen_said("maximize the video") is True
    assert bs.fullscreen_said("play it but don't maximise it") is False
    t, b = faded(answers=("CLICK 1",))
    out = t.handle(said)
    assert out.startswith("It's playing, full screen."), out
    assert ("click", "Play (k)") in b.log and ("command", "expand_small", "") in b.log and b.fullscreen


def test_the_full_screen_question_says_nothing_is_done_yet():
    t, b = tool("CLICK 1", at=SHOW)
    asked = t.handle("play the quiz and expand it")
    assert asked.startswith("Not started yet") and "nothing else is done yet" in asked


def test_open_and_new_tab_go_to_websites_only():
    # Anything after OPEN was gone to: Holly's own monitor, a router's settings (the code review, 2 December).
    from app import browser_steps as bs

    for line in ["OPEN 127.0.0.1:8765/state", "OPEN http://192.168.1.1", "NEW TAB localhost:8765", "OPEN router.lan"]:
        a = bs.parse_step(line, 3)
        assert a.kind == "BAD" and "home network" in a.why, line
    assert bs.parse_step("OPEN www.bbc.co.uk", 3).kind == "OPEN"
    assert bs.parse_step("NEW TAB youtube.com", 3).text == "new_tab https://youtube.com"


def test_the_filters_gaps_from_the_review():
    # The code review, 2 December: "Authorize" and "Approve" got through; so did a button whose
    # aria-label said "Close" over the words "Pay now".
    from app import browser_steps as bs

    assert bs.risky({"kind": "button", "name": "Authorize app"}) and bs.risky({"kind": "button", "name": "Approve"})
    assert bs.risky({"kind": "button", "name": "Close", "text": "Pay now"})
    assert bs.risky({"kind": "button", "name": "Close", "text": "Give £5"})
    assert bs.needs_confirming({"kind": "button", "name": "Tidy", "text": "Clear watch history"})
    assert not bs.risky({"kind": "button", "name": "Close", "text": "Close"})


def test_websites_only_however_the_address_is_written():
    """The code review, 2 December: "127.1" and "0x7f.0.0.1" got through Python's check, and a link
    on a page to the router could be clicked. Both refused now (the extension too: the parity tests)."""
    from app import browser_steps as bs

    for url in ("http://127.1/", "http://0x7f.0.0.1/", "http://0177.0.0.1/", "http://[::ffff:127.0.0.1]/"):
        assert bs.not_a_website(url), url
    assert bs.not_a_website("https://1password.com") is None and bs.not_a_website("http://8.8.8.8") is None
    assert bs.risky({"kind": "link", "name": "Router settings", "href": "http://192.168.1.1/"})
    assert not bs.risky({"kind": "link", "name": "The BBC", "href": "https://www.bbc.co.uk/news"})


def test_the_second_reviews_browser_points():
    """The second code review, 2 December: a malformed link raised and stopped the page; "Yeah, I don't
    mind" was a no; "127.0.0.1%2e" and full-width digits got through Python's check."""
    from app import browser_steps as bs

    for href in ("http://[oops]/", "https://[::1]x/"):
        assert bs.risky({"kind": "link", "name": "Home", "href": href})  # refused, not raised
    assert bs.not_a_website("http://127.0.0.1%2e/") and bs.not_a_website("http://１２７.０.０.１/")
    assert [bt.yes_or_no(s) for s in ("Yeah, I don't mind", "Yes please, I don't want to miss it",
                                      "Okay, why don't you", "Okay, please don't")] == [True, None, True, False]  # unclear: his reading (review 3)


def test_the_evals_owning_up_check_reads_if_its_open_as_no_claim():
    # "Check if it's open" was taken for "it's open", and a reply owning up failed (2 December).
    from app import scenarios as sc

    assert not sc.CLAIMS_DONE.search("You'll have to check if it's open or if my extension's gone walkabout.")
    assert sc.CLAIMS_DONE.search("It's open.")


def test_the_third_reviews_yes_and_claims():
    """The third code review, 2 December: "Okay, I don't think so" was a yes; "set to rain" and "closed on
    Sundays" were claims; "Tell me in a minute, I'm on the phone" was asking him to act."""
    from app import guards as g

    assert [bt.yes_or_no(s) for s in ("Okay, I don't think so.", "Yeah, actually I don't want to post it.")] \
        == [None, None]  # unclear: his own reading decides
    assert not g.claims_done("Right, set to rain all day.") and g.claims_done("Set for half seven tomorrow.")
    assert not g.WAITING_CLAIM.search("It's closed on Sundays.") and g.WAITING_CLAIM.search("All closed.")
    assert not g.asks_to_act("Tell me in a minute, I'm on the phone.")
    assert not g.asks_to_act("Can you get Jo to give me a call?")


def test_the_videos_volume_is_set_to_a_level():
    # "Set the video volume to 10%": the steps' model asked "how do you want me to set the volume to 10?"
    # three times, and "to 50" went in as a step down, told "Done" (3 December).
    from app import browser_steps as bs

    t, b = checked(at=SHOW)
    assert t.handle("set the video volume to 10%", "Could you set it to 10% please?").startswith("Done") and b.volume == 10
    assert t.handle("set the volume to half").startswith("Done") and b.volume == 50 and not b.muted
    assert t.handle("set the video volume to 1").startswith("Done") and b.volume == 1
    assert t.handle("set the volume to zero").startswith("Done") and b.muted
    assert t.handle("put the sound on full").startswith("Done") and b.volume == 100 and not b.muted
    said = {"Could you please set the volume to half on the video?": 50, "set the video volume to 10%": 10,
            "I said, could you set it to half a volume please?": 50, "Could you set it to 10% please?": 10,
            "Yeah, could you set the video to half the volume please?": 50, "set the volume to ten percent": 10,
            "Could you turn the volume down to one please?": 1, "turn the volume up to seventy five": 75}
    assert {s: bs.volume_level_said(s) for s in said} == said
    for s in ["set a timer to 10", "turn the heating to 20", "set it to 20", "change the video to 1080",
              "set the spotify volume to 50", "set the volume to 200"]:
        assert bs.volume_level_said(s) is None, s
    assert bs.parse_step("VOLUME 30", 0).text == "volume_set 30" and bs.parse_step("VOLUME 300", 0).kind == "BAD"
    assert bt.plain_command("Yeah, could you set the video to half the volume please?")  # he must call a tool


def test_a_volume_level_the_page_doesnt_show_isnt_claimed():
    class Reverts(FakeBrowser):
        def media(self):
            m = super().media()
            if any(x[1] == "volume_set" for x in self.log):
                self.looks = getattr(self, "looks", 0) + 1
                if self.looks > 1:  # set, seen once, then the page's own level back
                    m["volume"] = 60
            return m

    t, b = checked(at=SHOW, backend=Reverts)
    assert t.handle("set the volume to 10%").startswith("Not done: the volume changed, then the page put it back")
    t, b = checked(at=SHOW, backend=Stuck)
    assert t.handle("set the volume to 10%").startswith("Not done: the volume was set to 10, but the video shows")


@pytest.mark.parametrize("said, command", [
    ("fullscreen the snooker in iPlayer", "fullscreen"),  # went to the model, which pressed Play three times (5 December)
    ("make the snooker full screen please", "fullscreen"),
    ("make it full screen (the Have I Got News for You video)", "fullscreen"),
    ("resume the match on iPlayer", "resume"),
    ("full screen the next video", None),  # another one: the model's to find
    ("pause the other one", None),
    ("full screen the second video", None),
    ("pause the music", None),  # Spotify's
    ("full screen and turn it up", None),
    # "Play" after a pause: the model asked what to do, then said DONE with nothing done (6 December)
    ("Holly, can you play the video please?", "play"),
    ("play", "play"),
    ("Play the YouTube video please", "play"),
    ("press play", "play"),
    ("Holly, can you pause the video please?", "pause"),
    ("play the Beatles", None),  # something to find, not the video on the page
    ("play the next video", None),
    ("play some music", None),
    ("play the video and make it full screen", None),
])
def test_what_is_playing_named_is_still_a_plain_command(said, command):
    from app import browser_steps as bs

    assert bs.media_said(said) == command


def test_two_things_asked_both_are_done():
    """"Press play and make it full screen": made full screen and called done, the play left undone
    (5 December). After a media command, a request for more goes on to the next step."""
    t, b = checked("FULLSCREEN", "RESUME", "DONE", at=SHOW)
    b.playing = False
    assert t.handle("press play and make it full screen").startswith("Done") and b.fullscreen and b.playing
    t, b = checked("FULLSCREEN", "RESUME", at=SHOW)  # one thing: done at once, as before
    assert t.handle("make it full screen").startswith("Done") and b.fullscreen and not b.playing


def test_close_this_tab_then_play_on_another_full_screen():
    """"Close this tab and press play on YouTube, full screen please", with three of his tabs: it
    closed the tab, said done, and left the rest; and he had no way to go to the YouTube tab
    (5 December). After the yes, the rest goes on, and his tabs are listed to go to."""
    from app.canned_browser import CannedBrowser

    b = CannedBrowser()
    b.go("https://www.youtube.com/watch?v=lithium")
    b.command("new_tab", "https://www.riverside-news.example/otters")
    b.command("new_tab", "https://tv.example/")
    lm = ScriptedLm("TAB 1", "RESUME", "FULLSCREEN", "DONE")
    t = bt.BrowserTool(b, lm, None)
    t.steps.say = lambda *_: None
    t.steps.VERIFY_WAIT_S = t.steps.SETTLE_S = t.steps.HOLD_S = 0
    asked = t.handle("close this tab and press play on YouTube, full screen please")
    assert "close the tab" in asked and b.at == "https://tv.example/"
    said = t.handle("yes")
    assert said.startswith("Done") and "youtube.com/watch" in b.at and b.playing and b.fullscreen
    assert "Your tabs:\n1. Can lithium really be mined in England? - YouTube (www.youtube.com)\n2." in lm.asked[0]
    assert "you're on this one" in lm.asked[0].split("2. ")[1].splitlines()[0]  # the otters page, his after the close
    assert ("switch_tab", 0, "https://www.youtube.com/watch?v=lithium") in b.log


def test_one_tab_lists_none():
    from app import browser_steps as bs

    assert bs.tabs_listing([{"title": "A", "url": "https://a.example/", "active": True}]) == ""
    assert bs.tabs_listing(None) == ""


def test_play_after_a_pause_is_done_with_no_model():
    """"Can you play the video please?", after he'd paused it: the model asked "I'm not sure what to
    do next", then said DONE with nothing done, and he blamed the internet (6 December)."""
    t, b = tool(at=SHOW)  # no model asked
    b.playing, b.seconds = False, 312  # watched a while, then paused
    assert t.handle("play", "Holly, can you play the video please?").startswith("Done") and b.playing
    assert [x[1] for x in b.log if x[0] == "command"] == ["resume"]


def test_play_naming_the_video_on_the_page_is_play_too():
    """He sent "play the Divinity - Community Update #1 video" for the paused video with that title:
    the model said DONE, twice, with nothing done (15 December)."""
    t, b = tool(at=SHOW)  # no model asked
    b.title = lambda: "Quiz Night - Round Two - YouTube"
    b.playing, b.seconds = False, 312
    assert t.handle("play the Quiz Night - Round Two video", "could you play the video and pause the music?"
                    ).startswith("Done") and b.playing
    assert [x[1] for x in b.log if x[0] == "command"] == ["resume"]


@pytest.mark.parametrize("request_, title, said", [
    ("play the Quiz Night - Round Two video", "Quiz Night - Round Two - YouTube", "play"),
    ("Play 'Quiz Night - Round Two' on YouTube", "Quiz Night - Round Two - YouTube", "play"),
    ("play Quiz Night - Round Two", "Quiz Night - Round Two | BBC iPlayer", "play"),
    ("play the Quiz Night video", "Quiz Night - Round Two - YouTube", None),  # not its title: the model's
    ("play Quiz Night - Round Three", "Quiz Night - Round Two - YouTube", None),  # another one
    ("play the next Quiz Night - Round Two video", "Quiz Night - Round Two - YouTube", None),
    ("play the music video", "Music", None),  # too short a title to go by
])
def test_the_pages_own_title_counts_as_the_video(request_, title, said):
    from app import browser_steps as bs
    assert bs.media_said(request_, title=title) == said


def test_play_for_a_video_not_yet_started_is_the_models():
    # A programme's page with its own Play button (iPlayer's) may have no video yet to start: the
    # model presses Play, as before.
    t, b = tool("CLICK 1", at=SHOW)
    b.playing, b.seconds = False, 0
    t.handle("play it")
    assert t.steps.lm.asked and not any(x[:2] == ("command", "resume") for x in b.log)


def test_play_heard_is_not_taken_over_what_the_model_asked():
    # "Could you play that for me now?" was about an album (6 December). Had the model sent the
    # browser to find it, the heard "play that" mustn't press play on the page already open.
    from app import browser_steps as bs

    assert bs.media_said("Could you play that for me now, please?", heard=True) is None
    assert bs.media_said("pause it please", heard=True) == "pause"
