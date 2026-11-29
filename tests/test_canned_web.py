"""The canned web the evals use (app/canned_web.py)."""

import datetime as dt

from app import canned_web as W
from app.search import Searcher


def test_searches_answered_by_keywords_and_misses_noted(monkeypatch):
    monkeypatch.setattr(W, "MISSES", [])
    found = W.look_up("current price of a first class stamp UK", "How much is a first class stamp now?")
    assert found.results == 1 and "£1.80" in Searcher.for_holly(found)
    recipe = W.look_up("best fish pie recipe", "You can get it now if you like.")
    assert "haddock" in recipe.answer and "potatoes" in recipe.answer
    tip = W.look_up("Keswick tip opening hours Saturday", "When does the tip in Keswick open on Saturdays?")
    assert tip.results == 0 and tip.answer.startswith("The search results didn't have the answer.")
    assert W.MISSES == []  # the tip: known to have no answer, not a miss
    W.look_up("price of a pint in Whitby", "How much is a pint in Whitby?")
    assert W.MISSES == ["price of a pint in Whitby"]
    failed = W.look_up("height of the church tower in Keswick", "How tall is the church tower in Keswick?")
    assert failed.answer.startswith("The search didn't work") and "not even as a joke" in failed.answer


def test_a_wet_week_for_anywhere_dated_from_today():
    text = W.forecast("Keswick, Cumbria").answer
    today = dt.date.today()
    assert text.startswith("Weather for Keswick, Cumbria. Temperatures in degrees Celsius")
    assert f"Today, {today:%A} {today.day} {today:%B}: rain, 3 to 9 degrees, 100 per cent chance of rain" in text
    assert len(text.splitlines()) == 3 + len(W.WEEK)


def test_made_up_stories_have_pages():
    assert W.read_page("https://example.invalid/science0").startswith("Comet visible this weekend")
    assert W.read_page("https://example.invalid/sport1").startswith("Tennis star retires at 34")
    assert W.read_page("https://example.invalid/nowhere3").startswith("(this page couldn't be read")


def test_the_evals_holly_gets_it(make_holly, monkeypatch):
    from app import news, scenarios
    from conftest import FakeLm

    holly = make_holly(FakeLm())
    monkeypatch.setattr(news, "google_news", news.google_news)  # put back after
    W.install(holly)
    assert holly.searcher.look_up is W.look_up
    assert holly.toolbox.by_name["weather"].forecast is W.forecast
    assert holly.toolbox.by_name["news"].fetch is scenarios.made_up_news
    assert news.google_news("anything", 1) == []
