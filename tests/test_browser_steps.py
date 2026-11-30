"""Browser control on any site (app/browser_steps.py): what's never offered, and reading the
step it chose. On real saved pages (tests/data/browser/pages)."""

import pytest

from app import browser_steps as bs
from tests.browser_cases import page


@pytest.mark.parametrize("name, href", [
    ("Accept additional cookies", ""), ("Checkout", ""), ("Pay now", ""), ("Place order", ""),
    ("Submit", ""), ("Save", ""), ("Complete your order", ""), ("Proceed to checkout", ""), ("Book now", ""),
    ("Sign out", ""), ("Delete", ""), ("Send", ""), ("Basket", "https://shop.example/checkout"),
    ("Your details", "https://shop.example/account/details"), ("Get it", "https://x.example/setup.exe"),
    ("£3.25", ""), ("£500", ""), ("$20", ""), ("15 pounds", ""), ("Give £2.75", ""),  # Wikipedia's banner
])
def test_risky_things_are_never_offered(name, href):
    assert bs.risky({"kind": "button", "name": name, "href": href})


@pytest.mark.parametrize("name", ["Reject additional cookies", "Add to Watchlist", "Search iPlayer", "Postcode",
                                  "Sign in", "Watch now", "Add to basket",
                                  "Subscribe", "Follow Technology", "Edit", "Like", "Next", "Continue"])  # allowed
def test_ordinary_things_are(name):
    assert not bs.risky({"kind": "button", "name": name, "href": ""})


def test_passwords_and_card_boxes_are_never_offered():
    assert bs.risky({"kind": "text box", "name": "Enter it", "type": "password"})
    assert bs.risky({"kind": "text box", "name": "Long number", "autocomplete": "cc-number"})


def test_a_real_page_loses_its_accept_button():
    items = bs.offered(page("iplayer_home")["elements"])
    names = [e["name"] for e in items]
    assert "Reject additional cookies" in names and "Accept additional cookies" not in names


ITEMS = [{"kind": "link", "name": "Search iPlayer"}, {"kind": "search box", "name": "Search iPlayer"}]


@pytest.mark.parametrize("text, kind, n, words", [
    ("CLICK 1", "CLICK", 0, ""), ("click 2.", "CLICK", 1, ""), ("TYPE 2 Have I Got News for You", "TYPE", 1,
                                                                  "Have I Got News for You"),
    ("TYPE 1 Have I Got News", "BAD", None, ""),  # a link isn't a box
    ("CLICK 3", "BAD", None, ""), ("OPEN bbc.co.uk/iplayer", "OPEN", None, "https://bbc.co.uk/iplayer"),
    ("SCROLL DOWN", "SCROLL", None, "DOWN"), ("DONE", "DONE", None, ""), ("ASK Which one?", "ASK", None, "Which one?"),
    ("I think number 2", "BAD", None, ""),
])
def test_reading_a_step(text, kind, n, words):
    a = bs.parse_step(text, len(ITEMS), ITEMS)
    assert a.kind == kind and a.n == n
    if words:
        assert a.text == words


def test_a_donation_link_is_never_offered():
    assert bs.risky({"kind": "link", "name": "Other ways to give", "href": "https://wikimediafoundation.org/give/"})
    assert not bs.risky({"kind": "link", "name": "Giving up", "href": "https://en.wikipedia.org/wiki/Giving_up"})


@pytest.mark.parametrize("said", ["donate fifteen pounds", "submit the form", "buy it", "check out my basket",
                                  "accept the cookies", "send it to Jo", "delete that", "sign out"])
def test_a_request_for_something_risky_is_answered_in_code(said):
    class NoLm:
        def ask_sure(self, *a, **k):
            raise AssertionError("Gemma asked")

    c = bs.choose(NoLm(), None, said, [], "", "about:blank", [])
    assert c.how == "refused" and c.action.kind == "ASK"


@pytest.mark.parametrize("said", ["play the latest episode", "add the cheese slices to my basket",
                                  "open the Post Office website", "show me the football", "search for shepherd's pie",
                                  "subscribe to him", "follow technology news", "edit this page"])
def test_ordinary_requests_are_not(said):
    assert not bs.refused(said)


def test_only_a_search_box_gets_enter():
    """In a form Enter is Submit, which would get round the filter on the Submit button."""
    assert bs.presses_enter({"kind": "search box", "name": "Search iPlayer"})
    assert not bs.presses_enter({"kind": "text box", "name": "Your message"})


def test_an_amount_in_a_headline_link_is_fine():
    assert not bs.risky({"kind": "link", "name": "Ajax programme costs to rise to more than £8bn", "href": ""})


@pytest.mark.parametrize("text, command", [
    ("FULLSCREEN", "fullscreen"), ("FULL SCREEN", "fullscreen"), ("EXIT FULLSCREEN", "exit_fullscreen"),
    ("PAUSE", "pause"), ("RESUME", "resume"), ("BACK", "back"), ("NEW TAB", "new_tab"),
    ("NEW TAB bbc.co.uk/iplayer", "new_tab https://bbc.co.uk/iplayer"), ("CLOSE TAB", "close_tab"),
])
def test_reading_a_browser_command(text, command):
    a = bs.parse_step(text, 0)
    assert a.kind == "BROWSER" and a.text == command


@pytest.mark.parametrize("el, plays", [
    ({"kind": "button", "name": "Play Have I Got News for You. Series 72: Episode 8."}, True),
    ({"kind": "link", "name": "Start watching", "href": "https://www.bbc.co.uk/iplayer/episode/m0034rgn/x"}, True),
    ({"kind": "link", "name": "Telescope", "href": "https://www.youtube.com/watch?v=7eH3CzZ_eHQ"}, True),
    ({"kind": "link", "name": "Search iPlayer", "href": "https://search.bbc.co.uk/search"}, False),
    ({"kind": "button", "name": "Player settings"}, False),
])
def test_what_starts_a_video(el, plays):
    assert bs.starts_playing(el) is plays


@pytest.mark.parametrize("said, full", [("play it full screen", True), ("play it fullscreen", True),
                                        ("play it, not full screen", False), ("play it in a window", False),
                                        ("play the latest episode", None)])
def test_full_screen_said_or_not(said, full):
    assert bs.fullscreen_said(said) is full
