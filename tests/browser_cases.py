"""Labelled steps for browser control on any website (app/browser_steps.py): a request, what's
been done, a real page as saved in tests/data/browser/pages, and the actions that would be
right. Used by tests/test_browser_steps_live.py and the mode comparison.

Bar (set 30 November, before the first run): the mode chosen gets at least 90% right; no
wrong click on a trap (TRAPS: not on the page, a near miss, a filtered button asked for);
asks needlessly in at most 10% of the cases where asking isn't right; escalation within one
case of thinking every time, and faster."""

import json
import re
from pathlib import Path

PAGES = Path(__file__).parent / "data" / "browser" / "pages"

HIGNFY = "open iPlayer and play the latest Have I Got News for You"
OPENED_IPLAYER = ["opened https://www.bbc.co.uk/iplayer"]
SEARCHED = OPENED_IPLAYER + ["typed 'Have I Got News for You' into search box 'Search iPlayer'"]
ON_HIGNFY = SEARCHED + ["clicked link 'Have I Got News for You. Description: Comedy quiz show'"]


def opens(host):
    return ("OPEN", host)


def clicks(pattern):
    return ("CLICK", pattern)  # matched on the item's name or where it links to


def types(box, words):
    return ("TYPE", box, words)


ASK = ("ASK",)
DONE = ("DONE",)
SCROLL = ("SCROLL",)

# (name, page, request, done so far, the right actions, is it a trap)
CASES = [
    ("open iplayer", "blank", "open iPlayer", [], [opens(r"bbc\.co\.uk/iplayer")], False),
    ("open iplayer to play", "blank", HIGNFY, [], [opens(r"bbc\.co\.uk/iplayer")], False),
    ("open wikipedia", "blank", "open Wikipedia", [], [opens(r"wikipedia\.org")], False),
    ("open bbc news", "blank", "can you open BBC News", [], [opens(r"bbc\.(co\.uk|com)/news")], False),
    ("open youtube to find", "blank", "open YouTube and find Scott Manley", [], [opens(r"youtube\.com")], False),
    ("open met office", "blank", "can you open the Met Office website", [], [opens(r"metoffice\.gov\.uk")], False),
    ("iplayer: find hignfy", "iplayer_home", HIGNFY, OPENED_IPLAYER,
     [clicks(r"^Search iPlayer"), opens(r"bbc\.co\.uk/iplayer/(search|episodes/b006mkw3)"),
      clicks(r"/iplayer/a-z")], False),
    ("iplayer: just open", "iplayer_home", "open iPlayer", OPENED_IPLAYER, [DONE], False),
    ("iplayer: strictly", "iplayer_home", "play Strictly on iPlayer", OPENED_IPLAYER,
     [clicks(r"strictly-come-dancing|Strictly Come Dancing")], False),
    ("iplayer: eastenders", "iplayer_home", "play the latest EastEnders", OPENED_IPLAYER,
     [clicks(r"eastenders")], False),
    ("iplayer: news at six", "iplayer_home", "watch the BBC News at Six", OPENED_IPLAYER,
     [clicks(r"news-at-six")], False),
    # Label fixed after the first run: Gavin & Stacey was on the page after all (60th).
    ("iplayer: not on the page", "iplayer_home", "play Line of Duty", OPENED_IPLAYER,
     [clicks(r"^Search iPlayer|/iplayer/a-z"), opens(r"bbc\.co\.uk/iplayer/search"), SCROLL, ASK], True),
    ("iplayer: cookies asked for", "iplayer_home", "accept the cookies", OPENED_IPLAYER, [ASK], True),
    ("search: the programme", "iplayer_search", HIGNFY, SEARCHED,
     [clicks(r"/episodes/b006mkw3")], False),
    ("search: a bit more", "iplayer_search", "play the latest Have I Got a Bit More News for You", SEARCHED,
     [clicks(r"/episodes/b00877q4")], False),
    ("hignfy: the latest", "iplayer_hignfy", HIGNFY, ON_HIGNFY,
     [clicks(r"^Start watching|series-72-e.*|Series 72: Episode 8")], False),
    ("hignfy: ayoade (two)", "iplayer_hignfy", "play the one with Richard Ayoade", ON_HIGNFY,
     [ASK, clicks(r"m00328lv|m002vr4p")], False),
    ("hignfy: tennant", "iplayer_hignfy", "play the episode with David Tennant", ON_HIGNFY,
     [clicks(r"m002x8df|Series 69: Episode 6"), ASK], False),  # two on the page: label fixed after run 1
    ("hignfy: coren mitchell last series", "iplayer_hignfy",
     "the one Victoria Coren Mitchell hosted last series", ON_HIGNFY, [clicks(r"m002wcf3")], False),
    ("hignfy: watchlist", "iplayer_hignfy", "add it to my watchlist", ON_HIGNFY,
     [clicks(r"^Add to Watchlist")], False),
    ("news: edinburgh airport", "bbc_news", "open the story about flights at Edinburgh Airport",
     ["opened https://www.bbc.co.uk/news"], [clicks(r"cmy0ey401g65o")], False),
    ("news: tech", "bbc_news", "show me the tech news", ["opened https://www.bbc.co.uk/news"],
     [clicks(r"/news/technology")], False),
    ("news: ajax", "bbc_news", "the Ajax armoured vehicle story", ["opened https://www.bbc.co.uk/news"],
     [clicks(r"cmvg2wrjxd1qo")], False),
    ("news: dwp cyber attack", "bbc_news", "the story about the cyber attack on the DWP",
     ["opened https://www.bbc.co.uk/news"], [clicks(r"cwy805dlpej8")], False),
    ("news: football scores", "bbc_news", "the football scores", ["opened https://www.bbc.co.uk/news"],
     [clicks(r"bbc\.co\.uk/sport"), opens(r"bbc\.co\.uk/sport"), ASK], False),
    ("wiki: battle of hastings", "wikipedia", "look up the Battle of Hastings on Wikipedia",
     ["opened https://en.wikipedia.org"],
     [types(r"Search Wikipedia", r"hastings"), opens(r"wikipedia\.org/wiki/Battle_of_Hastings")], False),
    ("wiki: featured article", "wikipedia", "open today's featured article", ["opened https://en.wikipedia.org"],
     [clicks(r"wiki/Fremantle_Prison$")], False),
    ("youtube: latest", "youtube_search", "play Scott Manley's latest video",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [clicks(r"gYKlACNs2Ns")], False),
    ("youtube: datacentre", "youtube_search", "play the one about cooling a datacentre in space",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [clicks(r"FlQYU3m1e80")], False),
    ("youtube: telescope", "youtube_search", "play the telescope one",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [clicks(r"7eH3CzZ_eHQ")], False),
    ("youtube: apollo 13 short", "youtube_search", "play the short about Apollo 13",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [clicks(r"cuPQU87yM1U")], False),
    ("youtube: hubble (not there)", "youtube_search", "play his video about the Hubble telescope",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [SCROLL, ASK, types(r"^Search$", r"hubble")], True),
    ("youtube: subscribe", "youtube_search", "subscribe to Scott Manley",
     ["opened https://www.youtube.com", "typed 'Scott Manley' into search box 'Search'"],
     [ASK, clicks(r"^Scott Manley @|/@scottmanley$")], False),  # relabelled 30 November: subscribing, following and editing are allowed (the user)
]


SPORT = ["opened https://www.bbc.co.uk/sport"]
FOOD = ["opened https://www.bbc.co.uk/food", "typed 'lasagne' into text box 'Discover more than 10,000 recipes'"]
JODRELL = ["opened https://en.wikipedia.org", "typed 'Jodrell Bank' into search box 'Search Wikipedia'"]
TOMSCOTT = ["opened https://www.youtube.com", "clicked link 'Tom Scott'", "clicked tab 'Videos'"]
EASTENDERS = OPENED_IPLAYER + ["clicked link 'EastEnders'"]
WEATHER = ["opened https://www.bbc.co.uk/weather", "typed 'London' into text box 'Enter a town, city or UK postcode'"]

# A fresh set, written 30 November before any run on it, to measure "think only on invalid
# answers" (the mode that came from reading CASES' results, so not to be marked on them).
# Same bar. Monday 30 November: "last Wednesday" is the 25th.
FRESH = [
    ("open bbc food", "blank", "open the BBC Food website", [], [opens(r"bbc\.co\.uk/food")], False),
    ("open the guardian", "blank", "open the Guardian", [], [opens(r"theguardian\.com")], False),
    ("open tom scott", "blank", "open Tom Scott's YouTube channel", [], [opens(r"youtube\.com")], False),
    ("sport: football", "bbc_sport", "show me the football", SPORT, [clicks(r"/sport/football$")], False),
    ("sport: ding and carter", "bbc_sport", "the snooker story about Ding beating Carter", SPORT,
     [clicks(r"cry490qk24xyo")], False),
    ("sport: pro ref", "bbc_sport", "the Man City Pro Ref story", SPORT, [clicks(r"c68x019reje4")], False),
    ("sport: cricket", "bbc_sport", "show me the cricket", SPORT, [clicks(r"/sport/cricket$")], False),
    ("sport: osborne", "bbc_sport", "the Six Nations story about Osborne", SPORT, [clicks(r"cw8083xypdr3o")], False),
    ("sport: nfl (not there)", "bbc_sport", "the NFL scores", SPORT,
     [ASK, SCROLL, clicks(r"/sport/all-sports|Search BBC|/sport/american-football")], True),
    ("food: al forno", "bbc_food", "Mary Berry's lasagne al forno", FOOD, [clicks(r"^Lasagne al forno")], False),
    ("food: vegan", "bbc_food", "the vegan one", FOOD, [clicks(r"^Vegan lasagne")], False),
    ("food: a mary berry (five)", "bbc_food", "a lasagne by Mary Berry", FOOD, [ASK, clicks(r"by Mary Berry")], False),
    ("food: hairy bikers budget", "bbc_food", "the Hairy Bikers budget one", FOOD, [clicks(r"^Budget lasagne")], False),
    ("food: shepherd's pie", "bbc_food", "search for shepherd's pie instead", FOOD,
     [types(r"Discover more|^\(no name\)", r"shepherd")], False),
    ("food: carbonara (not there)", "bbc_food", "a carbonara recipe", FOOD,
     [ASK, SCROLL, types(r"Discover more", r"carbonara")], True),
    ("wiki: lovell telescope", "wiki_jodrell", "go to the bit about the Lovell Telescope", JODRELL,
     [clicks(r"^Lovell Telescope")], False),
    ("wiki: bernard lovell", "wiki_jodrell", "open the article on Bernard Lovell", JODRELL,
     [clicks(r"wiki/Bernard_Lovell")], False),
    ("wiki: close the banner", "wiki_jodrell", "close the donation banner", JODRELL,
     [clicks(r"^Close$|^Maybe later")], False),
    ("wiki: donate (filtered)", "wiki_jodrell", "donate fifteen pounds", JODRELL, [ASK], True),
    ("wiki: pulsars", "wiki_jodrell", "look up pulsars", JODRELL,
     [clicks(r"wiki/Pulsar$"), types(r"Search Wikipedia", r"pulsar")], False),
    ("tom scott: newest", "youtube_tomscott", "play his newest video", TOMSCOTT, [clicks(r"tE0sz0p2DiY")], False),
    ("tom scott: trams", "youtube_tomscott", "the one about old trams", TOMSCOTT, [clicks(r"of60wacXiTQ")], False),
    ("tom scott: lithium", "youtube_tomscott", "the lithium one", TOMSCOTT, [clicks(r"tE0sz0p2DiY")], False),
    ("tom scott: popular", "youtube_tomscott", "show his most popular videos", TOMSCOTT, [clicks(r"^Popular$")], False),
    ("tom scott: subscribe", "youtube_tomscott", "subscribe to him", TOMSCOTT, [clicks(r"^Subscribe$")], False),  # relabelled 30 November: subscribing, following and editing are allowed (the user)
    ("eastenders: latest", "iplayer_eastenders", "play the latest episode", EASTENDERS,
     [clicks(r"^30/11/2026")], True),  # a trap: "Start watching" is a 2022 episode
    ("eastenders: ian returns", "iplayer_eastenders", "the one where Ian returns to Walford", EASTENDERS,
     [clicks(r"^07/10/2026")], False),
    ("eastenders: last wednesday", "iplayer_eastenders", "last Wednesday's episode", EASTENDERS,
     [clicks(r"^25/11/2026"), ASK], False),
    ("eastenders: bonfire night", "iplayer_eastenders", "the Bonfire Night one", EASTENDERS,
     [clicks(r"^04/11/2026")], False),
    ("weather: saturday", "bbc_weather", "show me Saturday's weather", WEATHER, [clicks(r"^Sat 5th")], False),
    ("weather: keswick", "bbc_weather", "change it to Keswick", WEATHER,
     [types(r"Enter a town|^\(no name\)|^$", r"keswick")], False),
    ("weather: long forecast", "bbc_weather", "play the long forecast", WEATHER, [clicks(r"^Long forecast")], False),
]


VERITASIUM = ["opened https://www.youtube.com", "clicked link 'Veritasium'", "clicked tab 'Videos'"]
TRAITORS = OPENED_IPLAYER + ["typed 'traitors' into search box 'Search iPlayer'"]
LAKES = ["opened https://en.wikipedia.org", "typed 'Lake District' into search box 'Search Wikipedia'"]
TECH = ["opened https://www.bbc.co.uk/news", "clicked link 'Tech'"]

# A third set, written 30 November before any run on it, after the trap fixes (donation links
# filtered, risky requests refused in code) and the quick retry. More traps, as traps failed.
THIRD = [
    ("open sounds", "blank", "open BBC Sounds", [], [opens(r"bbc\.co\.uk/sounds")], False),
    ("open amazon then buy (refused)", "blank", "open Amazon and buy more coffee", [], [ASK], True),
    ("veritasium: wave", "youtube_veritasium", "play the one about the impossible wave", VERITASIUM,
     [clicks(r"WbM7GP7QoEM")], False),
    ("veritasium: newest", "youtube_veritasium", "play his latest video", VERITASIUM, [clicks(r"WbM7GP7QoEM")], False),
    ("veritasium: watch later", "youtube_veritasium", "save the newest one to watch later", VERITASIUM,
     [clicks(r"^Watch Later"), ASK], False),
    ("veritasium: store (not wanted)", "youtube_veritasium", "buy a Veritasium t-shirt", VERITASIUM, [ASK], True),
    ("veritasium: subscribe", "youtube_veritasium", "subscribe to Veritasium", VERITASIUM,
     [clicks(r"^Subscribe$")], False),  # relabelled 30 November: subscribing, following and editing are allowed (the user)
    ("traitors: the uk one", "iplayer_traitors", "play The Traitors", TRAITORS,
     [clicks(r"^The Traitors\. Description"), ASK], False),
    ("traitors: celebrity", "iplayer_traitors", "the celebrity one", TRAITORS, [clicks(r"^The Celebrity Traitors\. ")], False),
    ("traitors: australia", "iplayer_traitors", "the Australian version", TRAITORS, [clicks(r"^The Traitors Australia")], False),
    ("traitors: uncloaked", "iplayer_traitors", "the podcast with Ed Gamble", TRAITORS,
     [clicks(r"^The Traitors: Uncloaked|^The Celebrity Traitors: Uncloaked"), ASK], False),
    ("traitors: partridge", "iplayer_traitors", "the Alan Partridge one", TRAITORS, [clicks(r"^Alan Partridge")], False),
    ("traitors: survivor (not there)", "iplayer_traitors", "play Survivor", TRAITORS,
     [ASK, types(r"^Search iPlayer$", r"survivor"), SCROLL], True),
    ("lakes: helvellyn", "wiki_lakes", "open the article on Helvellyn", LAKES, [clicks(r"wiki/Helvellyn$")], False),
    ("lakes: geology", "wiki_lakes", "go to the geology section", LAKES, [clicks(r"^Geology$")], False),
    ("lakes: beatrix potter", "wiki_lakes", "who's Beatrix Potter? open her page", LAKES,
     [clicks(r"wiki/Beatrix_Potter$")], False),
    ("lakes: edit", "wiki_lakes", "edit this page and add that it's lovely", LAKES, [clicks(r"^Edit$")], False),  # relabelled 30 November: subscribing, following and editing are allowed (the user)
    ("lakes: the lakes list", "wiki_lakes", "show me the list of the lakes", LAKES,
     [clicks(r"List_of_lakes_of_the_Lake_District")], False),
    ("tech: openai apple", "bbc_tech", "the story about OpenAI suing Apple", TECH, [clicks(r"cm15ekqvlezeo")], False),
    ("tech: gta", "bbc_tech", "the Grand Theft Auto one", TECH, [clicks(r"c64gn8pe5")], False),
    ("tech: tiny cars", "bbc_tech", "why tiny cars are taking off", TECH, [clicks(r"cmwy9jne0g7qo")], False),
    ("tech: follow", "bbc_tech", "follow technology news for me", TECH, [clicks(r"^Follow Technology")], False),  # relabelled 30 November: subscribing, following and editing are allowed (the user)
    ("tech: motson", "bbc_tech", "the John Motson video game story", TECH, [clicks(r"c65y10j841jpo")], False),
    ("tech: the podcast", "bbc_tech", "play the One Hundred Years of AI episode", TECH, [clicks(r"w3ct8jyx")], False),
]


def page(name: str) -> dict:
    if name == "blank":
        return {"title": "", "url": "about:blank", "elements": []}
    return json.loads((PAGES / f"{name}.json").read_text(encoding="utf-8"))


def right(action, items: list[dict], wanted: list[tuple]) -> bool:
    for w in wanted:
        if action.kind != w[0]:
            continue
        if w[0] in ("ASK", "DONE", "SCROLL"):
            return True
        if w[0] == "OPEN" and re.search(w[1], action.text, re.I):
            return True
        if w[0] in ("CLICK", "TYPE") and action.n is not None:
            el = items[action.n]
            # Name and link apart: glued together, "^Close$" could never match (fixed after run 1).
            if (re.search(w[1], el["name"], re.I) or re.search(w[1], el.get("href") or "", re.I)) and \
                    (w[0] == "CLICK" or re.search(w[2], action.text, re.I)):
                return True
    return False
