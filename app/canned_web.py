"""The web, canned, for the evals: the same answers every run, and no searches spent.

The live web made the evals' numbers move for reasons that weren't Holly's: a forecast read
differently at midnight, the BBC's news changed by the hour, DuckDuckGo timed out, and every
run spent Brave credit. So the evals' Holly (scenarios.quiet_holly) gets these in their place,
at the same seams the real ones plug into, and answers in the same words:

- search: a few answers the scenarios and prompts need, matched by keywords in what he looked
  for and what the crew said; anything else, the real "didn't have the answer" (and the
  query is noted, so a new scenario's search shows up rather than quietly failing);
- weather: one fixed, wet week, for anywhere, dated from today;
- news: the made-up newsroom (scenarios.STORIES), each story with a page to read; Google
  News, the fallback for a subject the BBC hasn't, finds nothing.

`python -m app.evals --live-web` uses the real web instead. The search pipeline itself
(Wikipedia first, the router, the judge reading pages) is measured on its own, live:
`--only search`."""

from __future__ import annotations

import datetime
import re

from . import news as news_module
from .search import Lookup, Searcher

# (Words that must all be in the query or the crew's line, the answer.) Made up, near enough.
SEARCHES: list[tuple[tuple[str, ...], str]] = [
    (("stamp",), "A first class stamp costs £1.80 for a standard letter up to 100 g, and £3.30 for a large "
                 "letter. A second class stamp costs 87p."),
    (("scafell",), "Scafell Pike is 978 metres (3,209 feet) high: the highest mountain in England."),
    (("moon",), "The Moon is on average 384,400 km (238,900 miles) from the Earth."),
    (("fish pie",), "A classic fish pie: 400 g of cod or haddock, 200 g of salmon and a handful of prawns, poached in "
                    "milk with a bay leaf; a sauce of butter, flour and the poaching milk, with chopped parsley; "
                    "topped with mashed potatoes and baked for 30 minutes at 200 C. Felicity Cloake's, in the "
                    "Guardian, adds leeks."),
]
# Searches that fail outright, as the church tower's does (scenarios.a_failed_search).
FAILING: list[tuple[str, ...]] = [("church", "tower")]
# Searches the web had no answer for either (the tip's Saturday hours, where to buy a trug in
# Keswick), which the scenarios and conversations are written for: not misses.
NOTHING: list[tuple[str, ...]] = [("tip",), ("garden",), ("trug",), ("shop", "keswick")]
MISSES: list[str] = []  # queries with no canned answer, this run


def look_up(query: str, question: str) -> Lookup:
    said = f"{query} {question}".lower()
    if any(all(w in said for w in words) for words in FAILING):
        return Searcher._not_found([query], "The search didn't work (ddgs failed: TimeoutError).", 0, 0)
    for words, answer in SEARCHES:
        if all(w in said for w in words):
            return Lookup(query, answer, 1, 0.0, 0.0, [query])
    if not any(all(w in said for w in words) for words in NOTHING):
        MISSES.append(query)
        print(f"  (canned web: nothing for {query!r})", flush=True)
    return Searcher._not_found([query], "The search results didn't have the answer.", 0, 0)


# A wet week, then fog: (conditions, low, high, chance of rain, wind, gusts).
WEEK = [("rain", 3, 9, 100, 12, 27), ("rain", 7, 12, 100, 15, 36), ("rain", 8, 13, 100, 21, 39),
        ("light drizzle", -1, 8, 80, 6, 13), ("overcast", -1, 6, 2, 4, 5), ("fog", -2, 5, 15, 5, 11),
        ("fog", -3, 6, 44, 6, 18)]


def forecast(place: str, cfg=None) -> Lookup:
    """weather.forecast's answer, in its words, for any place."""
    now = datetime.datetime.now()
    lines = [f"Weather for {place}. Temperatures in degrees Celsius, wind in miles an hour.",
             f"Local time there: {now:%H:%M} on {now:%A}, UTC+0.", "Right now: overcast, 6 degrees, wind 8."]
    for i, (what, low, high, rain, wind, gusts) in enumerate(WEEK):
        day = now.date() + datetime.timedelta(days=i)
        name = ("Today, " if i == 0 else "Tomorrow, " if i == 1 else "") + f"{day:%A} {day.day} {day:%B}"
        lines.append(f"{name}: {what}, {low} to {high} degrees, {rain} per cent chance of rain, wind up to {wind}, "
                     f"gusts {gusts}, sunrise 08:0{min(i, 9)}, sunset 15:5{max(0, 3 - i // 2)}.")
    return Lookup(place, "\n".join(lines), 1, 0.0, 0.0)


def read_page(url: str, cfg=None) -> str:
    """A made-up story's page: the comet's article, or its headline and line with a little more."""
    from .scenarios import COMET_ARTICLE, STORIES

    m = re.search(r"/([a-z]+)(\d+)$", url)
    if not m or m.group(1) not in STORIES or int(m.group(2)) >= len(STORIES[m.group(1)]):
        return "(this page couldn't be read (HTTP 404): pick another result or search)"
    if url.endswith("/science0"):
        return COMET_ARTICLE
    title, line = STORIES[m.group(1)][int(m.group(2))]
    return f"{title}\n{line}\nMore is expected later today, officials said."


def install(holly) -> None:
    """The canned web, in place of the real one, for this Holly (and Google News for this run)."""
    from .scenarios import made_up_news

    if holly.searcher:
        holly.searcher.look_up = look_up
    if "weather" in holly.toolbox:
        holly.toolbox.by_name["weather"].forecast = forecast
    if "news" in holly.toolbox:
        holly.toolbox.by_name["news"].fetch = made_up_news
        holly.toolbox.by_name["news"].read_page = read_page
    news_module.google_news = lambda words, timeout: []
